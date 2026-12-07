import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import RadarVitalDataset
from src.models import (
    CNN_Config1,
    CNN_Config2,
    CNN_Config3,
    CNN_Config4,
    CNN_Config5,
    RadarJEPA,
)

# Ép hệ thống dùng chuẩn UTF-8 để in ra terminal không bị lỗi font tiếng Việt trên Windows
if os.name == "nt" and hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", write_through=True)


def create_block_mask(batch_size, seq_len, mask_ratio=0.2, device="cpu"):
    mask_len = int(seq_len * mask_ratio)
    masks = torch.ones((batch_size, seq_len), device=device)

    for i in range(batch_size):
        start_idx = torch.randint(0, seq_len - mask_len, (1,)).item()
        masks[i, start_idx : start_idx + mask_len] = 0.0

    return masks


def evaluate_metrics(preds, targets):
    """Tính các chỉ số: RMSE, MAE, Std, Percentage Error."""
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()
    preds = np.asarray(preds, dtype=np.float32).flatten()
    targets = np.asarray(targets, dtype=np.float32).flatten()

    errors = np.abs(preds - targets)
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(errors))
    std = float(np.std(errors))

    safe_targets = np.where(targets == 0, 1e-8, targets)
    percentage = float(np.mean(errors / safe_targets) * 100.0)
    return rmse, mae, std, percentage


def apply_causal_median_smoothing(preds: np.ndarray, rec_ids: np.ndarray, window: int = 7) -> np.ndarray:
    """Làm trơn nhân quả bằng trung vị trượt trên các cửa sổ liên tiếp cùng bản ghi."""
    smoothed = np.copy(preds).astype(np.float32)
    for rec in np.unique(rec_ids):
        idx = np.where(rec_ids == rec)[0]
        rec_preds = preds[idx]
        for j in range(len(idx)):
            smoothed[idx[j]] = float(np.median(rec_preds[max(0, j - window + 1) : j + 1]))
    return smoothed


def train_and_eval_cnn(
    model,
    train_loader,
    val_loader,
    epochs=30,
    lr=2e-3,
    device="cpu",
    save_path=None,
    val_rec_ids=None,
    smooth_window=7,
):
    # Khởi tạo bias lớp cuối bằng nhịp tim trung bình tập train để hội tụ nhanh và ổn định
    if hasattr(train_loader.dataset, "y") and hasattr(model, "fc"):
        y_mean = float(np.mean(train_loader.dataset.y))
        nn.init.constant_(model.fc[0].bias, y_mean)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    criterion = nn.SmoothL1Loss(beta=2.0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_mae = float("inf")
    best_metrics = {}
    epoch_pbar = tqdm(range(epochs), desc="Training Progress", unit="epoch")

    for _ in epoch_pbar:
        model.train()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()

        scheduler.step()

        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                all_preds.append(model(x).cpu().numpy())
                all_targets.append(y.numpy())

        preds_np = np.concatenate(all_preds, axis=0).flatten()
        targets_np = np.concatenate(all_targets, axis=0).flatten()

        raw_rmse, raw_mae, _, _ = evaluate_metrics(preds_np, targets_np)
        if val_rec_ids is not None and smooth_window > 1:
            eval_preds = apply_causal_median_smoothing(preds_np, val_rec_ids, window=smooth_window)
        else:
            eval_preds = preds_np

        rmse, mae, std, percentage = evaluate_metrics(eval_preds, targets_np)

        if mae < best_mae:
            best_mae = mae
            best_metrics = {
                "RMSE": round(rmse, 2),
                "MAE": round(mae, 2),
                "Std": round(std, 2),
                "Percentage": round(percentage, 2),
                "Raw_MAE": round(raw_mae, 2),
            }
            if save_path:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), save_path)

        epoch_pbar.set_postfix({"Best_MAE": f"{best_mae:.2f}", "Raw_MAE": f"{raw_mae:.2f}"})

    return best_metrics


def compare_cnn_configs(
    data_dir,
    epochs=30,
    batch_size=128,
    val_noise_prob=1.0,
    feature_mode="spectral50",
    label_mode="czt",
    smooth_window=7,
    device="cpu",
):
    print(f"--- Bắt đầu So sánh 5 Cấu hình CNN trên {device} (feature={feature_mode}, val_noise={val_noise_prob}) ---")

    # Train dùng dữ liệu sạch; chỉ bơm nhiễu khi Valid/Test ("Test only - No train")
    train_dataset = RadarVitalDataset(
        data_dir=os.path.join(data_dir, "train"),
        is_train=True,
        augment_prob=0.0,
        feature_mode=feature_mode,
        label_mode=label_mode,
    )
    val_dataset = RadarVitalDataset(
        data_dir=os.path.join(data_dir, "valid"),
        is_train=False,
        augment_prob=val_noise_prob,
        feature_mode=feature_mode,
        label_mode=label_mode,
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=max(batch_size, 256), shuffle=False, pin_memory=pin)

    configs = [
        {"name": "Config 1: 3 blocks, 1 conv layer each, 16 filters start", "model": CNN_Config1()},
        {"name": "Config 2: 4 blocks, 1 conv layer each, 16 filters start", "model": CNN_Config2()},
        {"name": "Config 3: 3 blocks, 2 conv layers each, 16 filters start", "model": CNN_Config3()},
        {"name": "Config 4: 3 blocks, 1 conv layer each, 32 filters start", "model": CNN_Config4()},
        {"name": "Config 5: 4 blocks, 2 conv layers each, 16 filters start", "model": CNN_Config5()},
    ]

    results = []
    for idx, conf in enumerate(configs):
        print(f"\n==========================================================")
        print(f"Đang train cấu hình: {conf['name']}")
        print(f"==========================================================")
        torch.manual_seed(42)
        model = conf["model"].to(device)
        save_path = f"results/best_cnn_config{idx+1}.pth"
        metrics = train_and_eval_cnn(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            lr=2e-3,
            device=device,
            save_path=save_path,
            val_rec_ids=val_dataset.rec_ids,
            smooth_window=smooth_window,
        )
        print(
            f"Kết quả tốt nhất: RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f} "
            f"(Raw_MAE={metrics['Raw_MAE']:.2f}), Std={metrics['Std']:.2f}, Percentage={metrics['Percentage']:.2f}%"
        )
        metrics["Cấu hình mô hình"] = conf["name"]
        results.append(metrics)

    print("\n================ TỔNG KẾT BẢNG SO SÁNH 5 CẤU HÌNH CNN ================")
    df = pd.DataFrame(results)[["Cấu hình mô hình", "RMSE", "MAE", "Std", "Percentage"]]
    print(df.to_string(index=False))
    print("======================================================================\n")

    out_csv = Path("results/bang_so_sanh_cnn.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Đã lưu bảng kết quả ra file: {out_csv}")


def apply_causal_prob_fusion(probs: np.ndarray, bpm_grid: np.ndarray, rec_ids: np.ndarray, window: int = 7) -> np.ndarray:
    """Làm trơn nhân quả phân bố xác suất trên các cửa sổ liên tiếp cùng bản ghi."""
    fused_preds = np.sum(probs * bpm_grid[None, :], axis=-1)
    for rec in np.unique(rec_ids):
        idx = np.where(rec_ids == rec)[0]
        rec_probs = probs[idx]
        for j in range(len(idx)):
            w_probs = np.mean(rec_probs[max(0, j - window + 1) : j + 1], axis=0)
            fused_preds[idx[j]] = float(np.sum(w_probs * bpm_grid))
    return fused_preds.astype(np.float32)


def train_jepa(
    data_dir,
    epochs=20,
    batch_size=256,
    lr=1e-3,
    val_noise_prob=1.0,
    feature_mode="spectral50",
    label_mode="czt",
    smooth_window=7,
    device="cpu",
):
    """
    Huấn luyện đầy đủ 2 giai đoạn cho Radar-JEPA:
    - Giai đoạn 1 (Self-Supervised Pretraining): che khối 25% + cập nhật Target Encoder bằng EMA
      kết hợp điều chuẩn phương sai (chống sụp đổ biểu diễn).
    - Giai đoạn 2 (Downstream Readout & Fine-Tuning): Linear Probe -> Low-LR Fine-tune,
      đánh giá trên tập valid (val_noise_prob) và lưu results/radar_jepa.pth + radar_jepa_results.csv.
    """
    print(f"--- Bắt đầu Huấn luyện Radar-JEPA 2 giai đoạn trên {device} (feature={feature_mode}, val_noise={val_noise_prob}) ---")
    train_dataset = RadarVitalDataset(
        data_dir=os.path.join(data_dir, "train"),
        is_train=True,
        augment_prob=0.0,
        feature_mode=feature_mode,
        label_mode=label_mode,
    )
    val_dataset = RadarVitalDataset(
        data_dir=os.path.join(data_dir, "valid"),
        is_train=False,
        augment_prob=val_noise_prob,
        feature_mode=feature_mode,
        label_mode=label_mode,
    )

    pin = device.type == "cuda"
    effective_bs = max(batch_size, 256)
    train_loader = DataLoader(train_dataset, batch_size=effective_bs, shuffle=True, drop_last=False, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=effective_bs, shuffle=False, pin_memory=pin)

    model = RadarJEPA(in_channels=50, embed_dim=64).to(device)

    # Giai đoạn 1: Self-Supervised Pretraining
    ssl_epochs = max(4, epochs // 3)
    opt_ssl = optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()) + [model.mask_token],
        lr=lr,
        weight_decay=1e-2,
    )
    print(f"\n[Giai đoạn 1] Self-Supervised Pretraining ({ssl_epochs} epochs)...")
    for epoch in range(ssl_epochs):
        model.train()
        total_loss = 0.0
        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            b, t, _ = x.size()
            mask_context = create_block_mask(b, t, mask_ratio=0.25, device=device)

            opt_ssl.zero_grad()
            pred_repr, target_repr = model(x_context=x, mask_context=mask_context, x_target=x)
            mask_target = (1.0 - mask_context).unsqueeze(-1)

            rec_loss = F.smooth_l1_loss(pred_repr * mask_target, target_repr * mask_target)
            std_repr = torch.sqrt(pred_repr.var(dim=0) + 1e-4)
            var_loss = torch.mean(F.relu(1.0 - std_repr))
            loss = rec_loss + 0.1 * var_loss
            loss.backward()
            opt_ssl.step()
            model.update_target_encoder()
            total_loss += float(rec_loss.item())

        print(f"  SSL Epoch [{epoch+1}/{ssl_epochs}] | Masked Latent Loss: {total_loss/len(train_loader):.4f}", flush=True)

    # Giai đoạn 2: Downstream HR Probe -> Low-LR Fine-Tuning
    ft_epochs = max(6, epochs - ssl_epochs)
    probe_epochs = max(2, min(4, ft_epochs // 3))
    print(f"\n[Giai đoạn 2] Downstream HR Readout ({probe_epochs} Probe + {ft_epochs - probe_epochs} Fine-tune epochs)...")

    if hasattr(train_dataset, "y") and feature_mode == "time":
        nn.init.constant_(model.hr_head[-1].bias, float(np.mean(train_dataset.y)))

    opt_ft = optim.AdamW(
        list(model.token_head.parameters()) + list(model.attn_pool.parameters()) + list(model.hr_head.parameters()),
        lr=3e-3,
        weight_decay=2e-2,
    )
    bpm_grid_np = model.bpm_grid.detach().cpu().numpy()
    best_mae = float("inf")
    best_metrics = {}

    for epoch in range(ft_epochs):
        if epoch == probe_epochs:
            opt_ft = optim.AdamW(
                [
                    {"params": model.context_encoder.parameters(), "lr": 5e-4},
                    {
                        "params": list(model.token_head.parameters())
                        + list(model.attn_pool.parameters())
                        + list(model.hr_head.parameters()),
                        "lr": 1.5e-3,
                    },
                ],
                weight_decay=2e-2,
            )

        model.train()
        if epoch < probe_epochs:
            model.context_encoder.eval()

        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt_ft.zero_grad()
            if epoch < probe_epochs:
                with torch.no_grad():
                    repr_seq = model.context_encoder(x)
                if repr_seq.size(1) == model.bpm_grid.numel():
                    logits = model.token_head(repr_seq).squeeze(-1)
                    probs = F.softmax(logits, dim=-1)
                    hr_pred = torch.sum(probs * model.bpm_grid.unsqueeze(0), dim=-1, keepdim=True)
                else:
                    w = F.softmax(model.attn_pool(repr_seq), dim=1)
                    hr_pred = model.hr_head(torch.sum(w * repr_seq, dim=1))
                    logits = None
            else:
                hr_pred, _, logits = model.predict_hr(x, return_dist=True)

            if logits is not None:
                diff = y - model.bpm_grid.unsqueeze(0)
                soft_y = torch.exp(-0.5 * (diff / 3.0) ** 2)
                soft_y = soft_y / (soft_y.sum(dim=-1, keepdim=True) + 1e-8)
                loss = 2.0 * F.kl_div(F.log_softmax(logits, dim=-1), soft_y, reduction="batchmean") + 0.5 * F.smooth_l1_loss(
                    hr_pred, y, beta=2.0
                )
            else:
                loss = F.smooth_l1_loss(hr_pred, y, beta=2.0)

            loss.backward()
            opt_ft.step()

        model.eval()
        all_preds, all_probs, all_targets = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=True)
                hp, pr, _ = model.predict_hr(x, return_dist=True)
                all_preds.append(hp.cpu().numpy())
                if pr is not None:
                    all_probs.append(pr.cpu().numpy())
                all_targets.append(y.numpy())

        preds_np = np.concatenate(all_preds, axis=0).flatten()
        targets_np = np.concatenate(all_targets, axis=0).flatten()
        _, raw_mae, _, _ = evaluate_metrics(preds_np, targets_np)

        if smooth_window > 1:
            eval_preds = apply_causal_median_smoothing(preds_np, val_dataset.rec_ids, window=smooth_window)
        else:
            eval_preds = preds_np

        rmse, mae, std, percentage = evaluate_metrics(eval_preds, targets_np)
        if mae < best_mae:
            best_mae = mae
            best_metrics = {
                "Mô hình": "Radar-JEPA (SSL + Fine-tune)",
                "RMSE": round(rmse, 2),
                "MAE": round(mae, 2),
                "Std": round(std, 2),
                "Percentage": round(percentage, 2),
                "Raw_MAE": round(raw_mae, 2),
            }
            Path("results").mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), "results/radar_jepa.pth")

        phase = "Probe" if epoch < probe_epochs else "FineT"
        print(f"  {phase} [{epoch+1:2d}/{ft_epochs}] | Raw MAE={raw_mae:.2f} | Smoothed MAE={mae:.2f} (Best={best_mae:.2f})", flush=True)

    out_csv = Path("results/radar_jepa_results.csv")
    pd.DataFrame([best_metrics]).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n[+] Hoàn tất Radar-JEPA! Best: RMSE={best_metrics['RMSE']:.2f}, MAE={best_metrics['MAE']:.2f}, Std={best_metrics['Std']:.2f}, Percentage={best_metrics['Percentage']:.2f}%")
    print(f"[+] Đã lưu checkpoint: results/radar_jepa.pth và bảng kết quả: {out_csv}")
    return best_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Radar Models")
    parser.add_argument(
        "--model",
        type=str,
        default="compare",
        choices=["cnn", "jepa", "compare"],
        help="Model to train: cnn, jepa, or compare",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--val_noise", type=float, default=1.0, help="Noise probability on validation set (Test only - No train)")
    parser.add_argument("--feature", type=str, default="spectral50", choices=["spectral50", "time"], help="Input representation for CNNs")
    parser.add_argument("--label_mode", type=str, default="czt", choices=["czt", "col1"], help="Ground truth label source")
    parser.add_argument("--smooth", type=int, default=7, help="Causal median smoothing window across consecutive frames")
    parser.add_argument("--data_dir", type=str, default="data/raw", help="Path to raw data directory")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "compare":
        compare_cnn_configs(
            args.data_dir,
            args.epochs,
            args.batch_size,
            val_noise_prob=args.val_noise,
            feature_mode=args.feature,
            label_mode=args.label_mode,
            smooth_window=args.smooth,
            device=device,
        )
    elif args.model == "cnn":
        print("Đang huấn luyện mô hình CNN_Config5...")
        torch.manual_seed(42)
        model = CNN_Config5().to(device)
        train_dataset = RadarVitalDataset(
            data_dir=os.path.join(args.data_dir, "train"),
            is_train=True,
            augment_prob=0.0,
            feature_mode=args.feature,
            label_mode=args.label_mode,
        )
        val_dataset = RadarVitalDataset(
            data_dir=os.path.join(args.data_dir, "valid"),
            is_train=False,
            augment_prob=args.val_noise,
            feature_mode=args.feature,
            label_mode=args.label_mode,
        )
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_dataset, batch_size=max(args.batch_size, 256), shuffle=False)
        train_and_eval_cnn(
            model,
            train_loader,
            val_loader,
            epochs=args.epochs,
            device=device,
            save_path="results/best_cnn_config5.pth",
            val_rec_ids=val_dataset.rec_ids,
            smooth_window=args.smooth,
        )
    else:
        train_jepa(
            args.data_dir,
            epochs=args.epochs,
            batch_size=max(args.batch_size, 256),
            lr=1e-3,
            val_noise_prob=args.val_noise,
            feature_mode=args.feature,
            label_mode=args.label_mode,
            smooth_window=args.smooth,
            device=device,
        )
