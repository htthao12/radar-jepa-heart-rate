import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.fft import rfftfreq
import copy

def get_default_bpm_grid(fs=44.9, n_fft=2048, f_min=0.70, f_max=2.20):
    """Lưới 69 điểm tần số (42.09 - 131.54 BPM) cho readout của RadarJEPA."""
    freqs = rfftfreq(n_fft, 1.0 / fs)
    mask = (freqs >= f_min) & (freqs <= f_max)
    return (freqs[mask] * 60.0).astype(np.float32)

# ==========================================
# 1. Baseline 1D-CNN for HR Estimation
# ==========================================
class CNN_Config1(nn.Module):
    """Config 1: 3 blocks, 1 conv layer each, 16 filters start"""
    def __init__(self, in_channels=50, out_dim=1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(64, out_dim))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class CNN_Config2(nn.Module):
    """Config 2: 4 blocks, 1 conv layer each, 16 filters start"""
    def __init__(self, in_channels=50, out_dim=1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 4
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(128, out_dim))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class CNN_Config3(nn.Module):
    """Config 3: 3 blocks, 2 conv layers each, 16 filters start"""
    def __init__(self, in_channels=50, out_dim=1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(64, out_dim))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class CNN_Config4(nn.Module):
    """Config 4: 3 blocks, 1 conv layer each, 32 filters start"""
    def __init__(self, in_channels=50, out_dim=1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(128, out_dim))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

class CNN_Config5(nn.Module):
    """Config 5: 4 blocks, 2 conv layers each, 16 filters start"""
    def __init__(self, in_channels=50, out_dim=1):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(16, 16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 2
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 3
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            
            # Block 4
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Linear(128, out_dim))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.features(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)







# ==========================================
# 2. Self-Supervised Radar-JEPA Architecture
# ==========================================
class DilatedResBlock(nn.Module):
    """Khối tích chập giãn nở có kết nối tắt giúp mở rộng trường tiếp nhận."""
    def __init__(self, channels, dilation=1, dropout=0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.block(x)


class SequenceEncoder(nn.Module):
    """Bộ mã hóa đa tỷ lệ (Context / Target Encoder) ánh xạ (B, T, C) -> (B, T, D)."""
    def __init__(self, in_channels=50, embed_dim=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedResBlock(embed_dim, dilation=1, dropout=0.15),
            DilatedResBlock(embed_dim, dilation=2, dropout=0.15),
            DilatedResBlock(embed_dim, dilation=4, dropout=0.15),
        )

    def forward(self, x):
        return self.blocks(self.stem(x.permute(0, 2, 1))).permute(0, 2, 1)


class RadarJEPA(nn.Module):
    """
    Kiến trúc tự giám sát Joint-Embedding Predictive Architecture cho tín hiệu Radar UWB:
    - Context Encoder mã hóa phần không bị che.
    - Target Encoder cập nhật trọng số chậm bằng EMA để tránh sụp đổ biểu diễn.
    - Predictor dự đoán biểu diễn tiềm ẩn tại các vị trí bị che khối.
    - Đầu đọc HR hỗ trợ cả token-level Softmax (spectral50) lẫn attention pooling (time).
    """
    def __init__(self, in_channels=50, embed_dim=64, ema_decay=0.99, bpm_grid=None):
        super().__init__()
        self.ema_decay = ema_decay
        self.embed_dim = embed_dim
        if bpm_grid is None:
            bpm_grid = get_default_bpm_grid()

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)

        self.context_encoder = SequenceEncoder(in_channels=in_channels, embed_dim=embed_dim)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.predictor = nn.Sequential(
            nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(embed_dim),
            nn.GELU(),
            nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1),
        )

        self.token_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(embed_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.attn_pool = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1),
        )
        self.hr_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(embed_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.register_buffer("bpm_grid", torch.tensor(bpm_grid, dtype=torch.float32))

    @torch.no_grad()
    def update_target_encoder(self):
        """Cập nhật Target Encoder bằng Exponential Moving Average từ Context Encoder."""
        for pc, pt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(self.ema_decay).add_(pc.data, alpha=1.0 - self.ema_decay)

    def forward(self, x_context, mask_context, x_target):
        ctx_in = x_context * mask_context.unsqueeze(-1)
        ctx_repr = self.context_encoder(ctx_in)

        m = mask_context.unsqueeze(-1)
        pred_in = (ctx_repr * m + self.mask_token * (1.0 - m)).permute(0, 2, 1)
        pred_repr = self.predictor(pred_in).permute(0, 2, 1)

        with torch.no_grad():
            target_repr = self.target_encoder(x_target)

        return pred_repr, target_repr

    def predict_hr(self, x, return_dist=False):
        repr_seq = self.context_encoder(x)
        if repr_seq.size(1) == self.bpm_grid.numel():
            logits = self.token_head(repr_seq).squeeze(-1)
            probs = F.softmax(logits, dim=-1)
            hr = torch.sum(probs * self.bpm_grid.unsqueeze(0), dim=-1, keepdim=True)
            if return_dist:
                return hr, probs, logits
            return hr

        w = F.softmax(self.attn_pool(repr_seq), dim=1)
        pooled = torch.sum(w * repr_seq, dim=1)
        hr = self.hr_head(pooled)
        if return_dist:
            return hr, None, None
        return hr


if __name__ == "__main__":
    print("Testing 5 CNN Configs & RadarJEPA...")
    dummy_input = torch.randn(8, 69, 50)
    for idx, cls in enumerate([CNN_Config1, CNN_Config2, CNN_Config3, CNN_Config4, CNN_Config5], 1):
        m = cls()
        out = m(dummy_input)
        print(f"CNN_Config{idx} Output shape:", out.shape)

    jepa = RadarJEPA(in_channels=50, embed_dim=64)
    mask = torch.ones(8, 69)
    mask[:, 10:25] = 0.0
    pr, tg = jepa(dummy_input, mask, dummy_input)
    hr_p = jepa.predict_hr(dummy_input)
    print("RadarJEPA pred/target shape:", pr.shape, tg.shape, "| HR:", hr_p.shape)

