"""
Vital Radar Clinical Monitor - Standalone Real-Time AI Inference Desktop App
=============================================================================
Ứng dụng desktop chạy suy luận thời gian thực từ các mô hình AI đã huấn luyện thực tế
trong `results/` (`Radar-JEPA` và `CNN_Config1..5`) trên dữ liệu IR-UWB Radar (44.9 Hz).

Không sử dụng mô phỏng giả lập hay fallback FFT thay thế kết quả AI:
- Bắt buộc nạp trọng số PyTorch thật từ `results/*.pth`.
- Tái sử dụng đúng pipeline tiền xử lý (`apply_exponential_average`,
  `person_detect_crop_bounds`, `sosfiltfilt`, `extract_spectral50_batch`,
  `compute_clean_hr_bpm`) đồng nhất 100% với quá trình đánh giá.
- Hỗ trợ chọn bất kỳ file `*_Radar.csv` nào từ giao diện (`[O] Open CSV`),
  chuyển bệnh nhân tập validation (`[N] Next File`), chuyển mô hình AI trực tiếp
  (`[M] Switch Model`), và chạy stress-test nhiễu trên cùng một cửa sổ 450 khung hình.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from scipy.fft import fft, fftfreq
from scipy.signal import sosfiltfilt, butter

# Thiết lập đường dẫn tới thư mục gốc
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from src.add_noise import add_multipath_noise, add_thermal_noise
from src.hardware_streams import CameraStreamReader, OximeterStreamReader, RadarStreamReader
from src.dataset import (
    ALPHA,
    FS,
    WINDOW_SIZE as MODEL_WINDOW,
    apply_exponential_average,
    compute_clean_hr_bpm,
    extract_spectral50_batch,
    pair_radar_results,
    person_detect_crop_bounds,
    read_csv_array,
)
from src.models import (
    CNN_Config1,
    CNN_Config2,
    CNN_Config3,
    CNN_Config4,
    CNN_Config5,
    RadarJEPA,
)

# Hằng số hiển thị
DISPLAY_WINDOW = 150   # ~3.3 giây hiển thị trên heatmap & dạng sóng
DISPLAY_BINS = 160     # Số lượng range bins hiển thị trên heatmap
TREND_HISTORY = 60     # Số điểm lịch sử HR hiển thị trên biểu đồ xu hướng

MODEL_SPECS = {
    "jepa": {
        "name": "Radar-JEPA",
        "cls": RadarJEPA,
        "kwargs": {"in_channels": 50, "embed_dim": 64},
        "ckpt": "radar_jepa.pth",
        "is_jepa": True,
    },
    "cnn2": {
        "name": "CNN_Config2",
        "cls": CNN_Config2,
        "kwargs": {"in_channels": 50, "out_dim": 1},
        "ckpt": "best_cnn_config2.pth",
        "is_jepa": False,
    },
    "cnn4": {
        "name": "CNN_Config4",
        "cls": CNN_Config4,
        "kwargs": {"in_channels": 50, "out_dim": 1},
        "ckpt": "best_cnn_config4.pth",
        "is_jepa": False,
    },
    "cnn1": {
        "name": "CNN_Config1",
        "cls": CNN_Config1,
        "kwargs": {"in_channels": 50, "out_dim": 1},
        "ckpt": "best_cnn_config1.pth",
        "is_jepa": False,
    },
    "cnn3": {
        "name": "CNN_Config3",
        "cls": CNN_Config3,
        "kwargs": {"in_channels": 50, "out_dim": 1},
        "ckpt": "best_cnn_config3.pth",
        "is_jepa": False,
    },
    "cnn5": {
        "name": "CNN_Config5",
        "cls": CNN_Config5,
        "kwargs": {"in_channels": 50, "out_dim": 1},
        "ckpt": "best_cnn_config5.pth",
        "is_jepa": False,
    },
}


def torch_load_state(ckpt_path: Path):
    """Nạp state_dict an toàn trên CPU, tương thích nhiều phiên bản PyTorch."""
    try:
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(ckpt_path, map_location="cpu")


def format_patient_label(radar_path: Path) -> str:
    """Tách tên đối tượng, thời gian ghi và phân vùng dữ liệu từ đường dẫn CSV."""
    stem = radar_path.name.replace("_Radar.csv", "")
    normalized = re.sub(r"([A-Za-z])(\d{8})", r"\1_\2", stem, count=1)
    parts = normalized.split("_", 1)
    raw_name = parts[0]
    spaced_name = re.sub(r"([a-z])([A-Z])", r"\1 \2", raw_name).upper()

    stamp = ""
    if len(parts) > 1 and len(parts[1]) >= 8:
        raw_ts = parts[1]
        if "-" in raw_ts and len(raw_ts) >= 13:
            d_part, t_part = raw_ts.split("-", 1)
            if len(d_part) == 8 and len(t_part) >= 4:
                stamp = f"{d_part[:4]}-{d_part[4:6]}-{d_part[6:8]} {t_part[:2]}:{t_part[2:4]}"
        if not stamp:
            stamp = raw_ts

    path_lower = str(radar_path).lower()
    if "valid" in path_lower:
        split_tag = "VALID - UNSEEN"
    elif "test" in path_lower:
        split_tag = "TEST - UNSEEN"
    elif "train" in path_lower:
        split_tag = "TRAIN"
    elif "sample" in path_lower:
        split_tag = "SAMPLE"
    else:
        split_tag = "CUSTOM CSV"

    if stamp:
        return f"{spaced_name} ({stamp}) [{split_tag}]"
    return f"{spaced_name} [{split_tag}]"


class RadarMonitorApp:
    def __init__(
        self,
        data_path=None,
        results_path=None,
        model_key="jepa",
        noise_mode="CLEAN",
        frame_step=4,
        test_run=False,
        max_frames=None,
        live_mode=False,
        radar_port=None,
        radar_baud=115200,
        radar_fps=44.9,
        ppg_port=None,
        ppg_baud=115200,
        cam_index=None,
    ):
        self.test_run = test_run
        self.max_frames = max_frames if max_frames is not None else (15 if test_run else None)
        self.is_paused = False
        self.noise_mode = noise_mode.upper()
        self.frame_step = max(1, int(frame_step))
        self.rbm_counter = 0

        self.live_mode = bool(live_mode and radar_port is not None)
        self.radar_port = radar_port
        self.radar_fps = float(radar_fps)
        self.ppg_port = ppg_port
        self.cam_index = cam_index

        # Luồng phần cứng chạy nền (Radar / Kẹp tay PPG / Camera)
        self.radar_reader = None
        self.ppg_reader = None
        self.cam_reader = None

        # Lịch sử dự đoán cho làm mượt nhân quả, Session MAE và biểu đồ xu hướng
        self.pred_history = []
        self.ai_trend = []
        self.ref_trend = []
        self.abs_errors = []
        self.locked_bin = None
        self.current_end = MODEL_WINDOW
        self.last_stats = {}

        # Bộ lọc IIR đồng nhất với dataset.py
        self.sos_base = butter(4, [0.05, 5.0], btype="bandpass", fs=FS, output="sos")
        self.sos_hr = butter(4, [0.70, 2.35], btype="bandpass", fs=FS, output="sos")

        # Danh sách các checkpoint thực tế có trong results/
        self.available_models = self.discover_available_models()
        if not self.available_models:
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint mô hình nào trong {BASE_DIR / 'results'}. "
                "Ứng dụng chỉ chạy trên trọng số AI đã huấn luyện thực tế."
            )

        self.model_key = model_key.lower()
        if self.model_key not in MODEL_SPECS:
            raise ValueError(f"Model không hợp lệ '{model_key}'. Hỗ trợ: {list(MODEL_SPECS.keys())}")

        # Khởi tạo mô hình AI thực tế
        self.model = None
        self.model_spec = None
        self.init_ai_model(self.model_key)

        # Khởi tạo nguồn dữ liệu (Live Hardware hoặc Offline CSV)
        self.playlist = self.discover_playlist()
        self.playlist_idx = 0
        self.radar_path = None
        self.results_path = None
        self.radar_full = None
        self.results_full = None
        self.total_frames = 0

        if self.live_mode:
            self.radar_reader = RadarStreamReader(
                source=radar_port,
                source_fs=self.radar_fps,
                baudrate=radar_baud,
                max_bins=225,
            )
            self.radar_reader.start()
            print(f"[+] Live Radar Stream started: {radar_port} ({self.radar_fps:.1f} Hz -> {FS} Hz)")
        else:
            self.load_data(data_path, results_path)

        if self.ppg_port is not None:
            self.ppg_reader = OximeterStreamReader(source=ppg_port, baudrate=ppg_baud)
            self.ppg_reader.start()
            print(f"[+] Live Finger PPG Stream started: {ppg_port} (baud={ppg_baud})")

        if self.cam_index is not None:
            self.cam_reader = CameraStreamReader(cam_index=self.cam_index)
            self.cam_reader.start()
            print(f"[+] Live Camera Stream started: index={self.cam_index}")

        # Thiết lập giao diện đồ họa
        self.setup_ui()

    def discover_available_models(self):
        """Liệt kê các mô hình có sẵn trọng số thực tế trong results/."""
        results_dir = BASE_DIR / "results"
        found = []
        for key, spec in MODEL_SPECS.items():
            if (results_dir / spec["ckpt"]).exists():
                found.append(key)
        return found

    def discover_playlist(self):
        """Tìm danh sách bản ghi hợp lệ, ưu tiên tập valid/test (unseen)."""
        search_roots = [
            BASE_DIR / "data" / "raw" / "valid",
            BASE_DIR / "data" / "raw" / "test",
            BASE_DIR / "data" / "sample",
            BASE_DIR / "data" / "raw" / "train",
        ]
        playlist = []
        seen = set()
        for root in search_roots:
            if not root.exists():
                continue
            for r_path, res_path in pair_radar_results(str(root)):
                resolved = r_path.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    playlist.append((r_path, res_path))
        return playlist

    def init_ai_model(self, model_key: str):
        """Nạp chặt chẽ trọng số mô hình AI đã huấn luyện từ results/ (không fallback giả lập)."""
        spec = MODEL_SPECS[model_key]
        ckpt_path = BASE_DIR / "results" / spec["ckpt"]
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file trọng số thực tế: {ckpt_path}. "
                f"Các model hiện có: {self.available_models}"
            )

        model = spec["cls"](**spec["kwargs"]).eval()
        state = torch_load_state(ckpt_path)
        model.load_state_dict(state)

        self.model_key = model_key
        self.model_spec = spec
        self.model = model
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[+] Loaded AI Model: {spec['name']} ({ckpt_path.name}, {n_params:,} params)")

    def load_data(self, data_path=None, results_path=None):
        """Tải dữ liệu Radar CSV (và file Results PPG tham chiếu nếu có)."""
        if data_path is None:
            if not self.playlist:
                raise FileNotFoundError(
                    "Không tìm thấy dữ liệu *_Radar.csv trong data/raw/valid, data/sample hoặc data/raw/train."
                )
            data_path, results_path = self.playlist[self.playlist_idx]
        else:
            data_path = Path(data_path)
            if results_path is None and data_path.name.endswith("_Radar.csv"):
                auto_res = data_path.with_name(data_path.name.replace("_Radar.csv", "_Results.csv"))
                if auto_res.exists():
                    results_path = auto_res
            elif results_path is not None:
                results_path = Path(results_path)

            # Đồng bộ vị trí playlist nếu file nằm trong playlist
            resolved = data_path.resolve()
            for idx, (r_p, _) in enumerate(self.playlist):
                if r_p.resolve() == resolved:
                    self.playlist_idx = idx
                    break

        if not Path(data_path).exists():
            raise FileNotFoundError(f"Không tìm thấy file Radar CSV: {data_path}")

        self.radar_path = Path(data_path)
        self.results_path = Path(results_path) if (results_path and Path(results_path).exists()) else None

        print(f"[*] Loading Radar CSV: {self.radar_path}")
        self.radar_full = read_csv_array(str(self.radar_path), kind="radar", max_radar_bins=225)
        if self.radar_full.shape[1] < 50:
            raise ValueError(f"File Radar chỉ có {self.radar_full.shape[1]} range bins (< 50 bins bắt buộc).")

        if self.results_path is not None:
            print(f"[*] Loading Reference PPG CSV: {self.results_path}")
            self.results_full = read_csv_array(str(self.results_path), kind="results")
            self.total_frames = min(self.radar_full.shape[0], self.results_full.shape[0])
            self.radar_full = self.radar_full[:self.total_frames]
            self.results_full = self.results_full[:self.total_frames]
        else:
            print("[!] Reference _Results.csv not provided/found -> Running in Reference-Free standalone mode.")
            self.results_full = None
            self.total_frames = self.radar_full.shape[0]

        # Reset trạng thái phiên theo dõi cho bản ghi mới
        self.pred_history.clear()
        self.ai_trend.clear()
        self.ref_trend.clear()
        self.abs_errors.clear()
        self.rbm_counter = 0
        self.locked_bin = None
        self.current_end = min(MODEL_WINDOW, self.total_frames)
        print(f"[+] Ready: {self.total_frames} frames ({self.total_frames / FS:.1f}s) | {format_patient_label(self.radar_path)}")

    def inject_noise(self, raw_window: np.ndarray) -> np.ndarray:
        """Bơm nhiễu stress-test 1 lần duy nhất trên toàn cửa sổ 450 khung hình."""
        noisy = np.copy(raw_window)
        T, R = noisy.shape

        if self.noise_mode == "RBM":
            self.rbm_counter += 1
            intensity = 4.5 + 2.0 * np.sin(self.rbm_counter * 0.3)
            burst_len = min(45, T)
            noisy[-burst_len:, :] *= intensity
            scale = float(np.max(np.abs(raw_window)) + 1e-6)
            noisy[-burst_len:, :] += np.random.normal(0.0, scale * 0.25, size=(burst_len, R)).astype(np.float32)

        elif self.noise_mode == "FAN":
            t = np.arange(T, dtype=np.float32) / FS
            anchor = self.locked_bin if self.locked_bin is not None else 35
            fan_bin = min(max(5, anchor + 15), R - 2)
            amp = float(np.max(np.abs(raw_window)) + 1e-6) * 1.8
            fan_signal = np.abs(amp * np.sin(2 * np.pi * 2.5 * t))
            noisy[:, fan_bin] += fan_signal
            noisy[:, fan_bin - 1] += fan_signal * 0.5
            noisy[:, fan_bin + 1] += fan_signal * 0.5

        elif self.noise_mode == "THERMAL":
            noisy = add_thermal_noise(noisy, target_snr_db=10).astype(np.float32)

        elif self.noise_mode == "MULTIPATH":
            noisy = add_multipath_noise(noisy, attenuation_db=-10, delay_bins=10).astype(np.float32)

        return noisy

    def setup_ui(self):
        """Thiết lập giao diện Dark Clinical Monitor với 4 biểu đồ (+ Camera nếu bật)."""
        plt.style.use("dark_background")
        has_cam = self.cam_reader is not None
        fig_w = 17.5 if has_cam else 15.5
        self.fig = plt.figure(figsize=(fig_w, 9.0), facecolor="#0a0e17")
        try:
            self.fig.canvas.manager.set_window_title("Vital Radar Monitor - Real AI Inference Station")
        except Exception:
            pass

        n_cols = 3 if has_cam else 2
        w_ratios = [1.05, 1.0, 0.80] if has_cam else [1.05, 1.0]
        gs = gridspec.GridSpec(
            4,
            n_cols,
            height_ratios=[1.15, 3.0, 2.8, 0.55],
            width_ratios=w_ratios,
            hspace=0.36,
            wspace=0.20,
            left=0.05,
            right=0.97,
            top=0.945,
            bottom=0.07,
        )

        # 1. HUD HEADER
        self.ax_hud = self.fig.add_subplot(gs[0, :])
        self.ax_hud.set_facecolor("#111726")
        self.ax_hud.set_xticks([])
        self.ax_hud.set_yticks([])
        for spine in self.ax_hud.spines.values():
            spine.set_color("#1e293b")
            spine.set_linewidth(1.5)

        self.ax_hud.text(
            0.012, 0.74, "VITAL RADAR CLINICAL MONITOR",
            color="#38bdf8", fontsize=13.5, fontweight="bold", va="center",
        )
        self.hud_subtitle = self.ax_hud.text(
            0.012, 0.27, self._subtitle_text(),
            color="#94a3b8", fontsize=9.0, va="center",
        )

        # Thẻ HUD: AI Heart Rate + Latency/Confidence
        self.hud_ai_title = self.ax_hud.text(
            0.39, 0.78, f"AI HEART RATE ({self.model_spec['name']})",
            color="#94a3b8", fontsize=8.5, ha="center",
        )
        self.hud_ai_hr = self.ax_hud.text(
            0.39, 0.36, "-- BPM", color="#00f5d4", fontsize=19, fontweight="bold", ha="center", va="center"
        )
        self.hud_ai_meta = self.ax_hud.text(
            0.39, 0.10, "ckpt: -- | latency: -- ms", color="#64748b", fontsize=7.8, ha="center", va="center"
        )

        # Thẻ HUD: Clean PPG Reference
        self.ax_hud.text(0.545, 0.78, "REF PPG (CLEAN CZT)", color="#94a3b8", fontsize=8.5, ha="center")
        self.hud_ref_hr = self.ax_hud.text(
            0.545, 0.34, "-- BPM", color="#10b981", fontsize=19, fontweight="bold", ha="center", va="center"
        )

        # Thẻ HUD: Error |Δ| & Session MAE
        self.ax_hud.text(0.685, 0.78, "ERROR |Δ|", color="#94a3b8", fontsize=8.5, ha="center")
        self.hud_diff = self.ax_hud.text(
            0.685, 0.40, "-- BPM", color="#10b981", fontsize=16.5, fontweight="bold", ha="center", va="center"
        )
        self.hud_mae = self.ax_hud.text(
            0.685, 0.12, "Session MAE: --", color="#cbd5e1", fontsize=8.0, ha="center", va="center"
        )

        # Thẻ HUD: Respiration
        self.ax_hud.text(0.815, 0.78, "RESPIRATION", color="#94a3b8", fontsize=8.5, ha="center")
        self.hud_resp = self.ax_hud.text(
            0.815, 0.34, "-- RPM", color="#f59e0b", fontsize=17.5, fontweight="bold", ha="center", va="center"
        )

        # Trạng thái & Chế độ
        self.hud_status = self.ax_hud.text(
            0.988, 0.78, "STREAMING | 0s", color="#22c55e", fontsize=8.8, fontweight="bold", ha="right"
        )
        self.hud_mode = self.ax_hud.text(
            0.988, 0.28, f"MODE: {self.noise_mode}", color="#38bdf8", fontsize=8.8, fontweight="bold", ha="right", va="center"
        )

        # 2. ĐỒ THỊ 1: RADAR RANGE HEATMAP (FAST VS SLOW TIME)
        self.ax_radar = self.fig.add_subplot(gs[1, 0])
        self.ax_radar.set_facecolor("#0f172a")
        self.ax_radar.set_title("1. Real-time Radar Range Heatmap (Post-EMA, 150 frames)", fontsize=10.5, color="#e2e8f0", fontweight="bold", pad=7)
        self.ax_radar.set_xlabel("Fast-time (Range bin)", fontsize=9, color="#94a3b8")
        self.ax_radar.set_ylabel("Slow-time (Frames)", fontsize=9, color="#94a3b8")

        init_radar = np.zeros((DISPLAY_WINDOW, DISPLAY_BINS), dtype=np.float32)
        self.im_radar = self.ax_radar.imshow(
            init_radar, aspect="auto", cmap="jet", origin="lower",
            extent=[0, DISPLAY_BINS, 0, DISPLAY_WINDOW], vmin=0, vmax=1.0,
        )
        self.cbar = self.fig.colorbar(self.im_radar, ax=self.ax_radar, pad=0.02, fraction=0.035)
        self.cbar.ax.tick_params(labelsize=7.5, colors="#94a3b8")

        self.chest_lock_line = self.ax_radar.axvline(30, color="#f43f5e", linestyle="--", linewidth=2.0)
        self.lock_text = self.ax_radar.text(
            33, DISPLAY_WINDOW - 14, "CHEST LOCK", color="#f43f5e", fontsize=8.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#1e293b", alpha=0.85, edgecolor="none"),
        )

        # 3. ĐỒ THỊ 2: CHEST DISPLACEMENT WAVEFORM
        self.ax_chest = self.fig.add_subplot(gs[1, 1])
        self.ax_chest.set_facecolor("#0f172a")
        self.ax_chest.set_title("2. Chest Displacement Waveform (Locked Range Bin)", fontsize=10.5, color="#e2e8f0", fontweight="bold", pad=7)
        self.ax_chest.set_xlabel("Time (seconds in display window)", fontsize=9, color="#94a3b8")
        self.ax_chest.set_ylabel("Normalized Amplitude", fontsize=9, color="#94a3b8")
        self.ax_chest.grid(True, linestyle=":", alpha=0.35, color="#475569")

        self.time_axis = np.arange(DISPLAY_WINDOW) / FS
        self.line_chest, = self.ax_chest.plot(self.time_axis, np.zeros(DISPLAY_WINDOW), color="#00f5d4", lw=1.9)
        self.ax_chest.set_xlim(0, self.time_axis[-1])
        self.ax_chest.set_ylim(-2.5, 2.5)

        # 4. ĐỒ THỊ 3 (TRÁI DƯỚI): PHỔ TẦN SỐ + PHÂN PHỐI XÁC SUẤT RADAR-JEPA
        self.ax_fft = self.fig.add_subplot(gs[2, 0])
        self.ax_fft.set_facecolor("#0f172a")
        self.ax_fft.set_title("3. Frequency Spectrum (0.15-0.5Hz Resp | 0.7-2.2Hz HR) + AI Dist", fontsize=10.2, color="#e2e8f0", fontweight="bold", pad=7)
        self.ax_fft.set_xlabel("Frequency (Hz)", fontsize=9, color="#94a3b8")
        self.ax_fft.set_ylabel("Normalized Density", fontsize=9, color="#94a3b8")
        self.ax_fft.grid(True, linestyle=":", alpha=0.35, color="#475569")

        self.ax_fft.axvspan(0.15, 0.50, color="#f59e0b", alpha=0.14, label="Resp (9-30 RPM)")
        self.ax_fft.axvspan(0.70, 2.20, color="#00f5d4", alpha=0.12, label="HR (42-132 BPM)")

        self.freq_plot_limit = 3.2
        self.line_fft, = self.ax_fft.plot([0], [0], color="#e2e8f0", lw=1.6, label="Radar FFT")
        self.line_jepa_dist, = self.ax_fft.plot([], [], color="#f472b6", lw=2.0, label="Radar-JEPA Posterior")
        self.marker_resp = self.ax_fft.axvline(0.3, color="#f59e0b", linestyle=":", lw=1.4)
        self.marker_ai_hr = self.ax_fft.axvline(1.2, color="#00f5d4", linestyle="--", lw=1.8, label="AI Output (Hz)")
        self.text_peak_resp = self.ax_fft.text(0.3, 0.92, "", color="#f59e0b", fontsize=8.0, fontweight="bold")
        self.text_peak_hr = self.ax_fft.text(1.2, 0.92, "", color="#00f5d4", fontsize=8.0, fontweight="bold")

        self.ax_fft.set_xlim(0, self.freq_plot_limit)
        self.ax_fft.set_ylim(0, 1.15)
        self.ax_fft.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", fontsize=7.5)

        # 5. ĐỒ THỊ 4 (PHẢI DƯỚI): XU HƯỚNG NHỊP TIM THỰC TẾ (AI VS CLEAN PPG)
        self.ax_trend = self.fig.add_subplot(gs[2, 1])
        self.ax_trend.set_facecolor("#0f172a")
        self.ax_trend.set_title("4. Live Heart Rate Tracking Trend (Real AI vs Clean PPG)", fontsize=10.2, color="#e2e8f0", fontweight="bold", pad=7)
        self.ax_trend.set_xlabel("Recent Inference Steps", fontsize=9, color="#94a3b8")
        self.ax_trend.set_ylabel("Heart Rate (BPM)", fontsize=9, color="#94a3b8")
        self.ax_trend.grid(True, linestyle=":", alpha=0.35, color="#475569")

        self.line_ai_trend, = self.ax_trend.plot([], [], color="#00f5d4", lw=2.2, marker="o", markersize=3.0, label="AI Model")
        self.line_ref_trend, = self.ax_trend.plot([], [], color="#10b981", lw=1.8, linestyle="--", label="Ref PPG (CZT)")
        self.ax_trend.set_xlim(0, TREND_HISTORY)
        self.ax_trend.set_ylim(45, 125)
        self.ax_trend.legend(loc="upper right", facecolor="#1e293b", edgecolor="#334155", fontsize=8.0)

        # 5b. ĐỒ THỊ 5 (CỘT PHẢI): LIVE CAMERA FEED & TRẠNG THÁI PHẦN CỨNG (NẾU BẬT --cam)
        self.ax_cam = None
        self.im_cam = None
        self.cam_status_text = None
        if has_cam:
            self.ax_cam = self.fig.add_subplot(gs[1:3, 2])
            self.ax_cam.set_facecolor("#0f172a")
            self.ax_cam.set_title(f"5. Live Camera Feed (Cam #{self.cam_index})", fontsize=10.2, color="#e2e8f0", fontweight="bold", pad=7)
            self.ax_cam.set_xticks([])
            self.ax_cam.set_yticks([])
            blank_cam = np.zeros((240, 320, 3), dtype=np.uint8)
            self.im_cam = self.ax_cam.imshow(blank_cam)
            self.cam_status_text = self.ax_cam.text(
                0.03,
                0.04,
                "Initializing camera...",
                transform=self.ax_cam.transAxes,
                color="#38bdf8",
                fontsize=8.5,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", alpha=0.82, edgecolor="#334155"),
            )

        # 6. THANH ĐIỀU KHIỂN CHỨC NĂNG THỰC
        btn_specs = [
            ("[1] Clean", self.set_clean, "#10b981"),
            ("[2] RBM", self.set_rbm, "#ef4444"),
            ("[3] Fan", self.set_fan, "#f59e0b"),
            ("[4] Thermal", self.set_thermal, "#8b5cf6"),
            ("[5] Multipath", self.set_multipath, "#ec4899"),
            ("[M] Model", self.cycle_model, "#06b6d4"),
            ("[O] Open CSV", self.open_csv_dialog, "#14b8a6"),
            ("[N] Next", self.next_patient, "#38bdf8"),
            ("[Space] Pause", self.toggle_pause, "#3b82f6"),
            ("[Q] Quit", self.quit_app, "#64748b"),
        ]
        self.buttons = []
        n_btns = len(btn_specs)
        left_margin = 0.035
        total_w = 0.93
        gap = 0.008
        btn_w = (total_w - gap * (n_btns - 1)) / n_btns

        for i, (label, callback, color) in enumerate(btn_specs):
            ax_btn = self.fig.add_axes([left_margin + i * (btn_w + gap), 0.015, btn_w, 0.042])
            btn = Button(ax_btn, label, color="#1e293b", hovercolor=color)
            btn.label.set_color("#f8fafc")
            btn.label.set_fontsize(8.0)
            btn.label.set_fontweight("bold")
            btn.on_clicked(callback)
            self.buttons.append(btn)

        self._refresh_mode_badge()
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self._on_close)

    def _on_close(self, event=None):
        self.stop_streams()

    def stop_streams(self):
        """Dừng an toàn tất cả luồng phần cứng (Radar, PPG, Camera)."""
        for reader in (self.radar_reader, self.ppg_reader, self.cam_reader):
            if reader is not None:
                try:
                    reader.stop()
                except Exception:
                    pass

    def _subtitle_text(self) -> str:
        if self.live_mode:
            src_info = f"LIVE RADAR ({self.radar_port} @ {self.radar_fps:.1f}Hz->{FS}Hz)"
            if self.ppg_port:
                src_info += f" | PPG: {self.ppg_port}"
            if self.cam_index is not None:
                src_info += f" | CAM: #{self.cam_index}"
            return f"{src_info} | MODEL: {self.model_spec['name']} ({self.model_spec['ckpt']})"

        extra = ""
        if self.ppg_port:
            extra += f" | LIVE PPG: {self.ppg_port}"
        if self.cam_index is not None:
            extra += f" | CAM: #{self.cam_index}"
        return (
            f"IR-UWB RADAR (UMAIN {FS} Hz) | {format_patient_label(self.radar_path)}{extra} | "
            f"MODEL: {self.model_spec['name']} ({self.model_spec['ckpt']})"
        )

    def _refresh_mode_badge(self):
        colors = {
            "CLEAN": "#10b981",
            "RBM": "#ef4444",
            "FAN": "#f59e0b",
            "THERMAL": "#8b5cf6",
            "MULTIPATH": "#ec4899",
        }
        labels = {
            "CLEAN": "MODE: CLEAN",
            "RBM": "MODE: RBM (BODY MOTION)",
            "FAN": "MODE: FAN CLUTTER (2.5Hz)",
            "THERMAL": "MODE: THERMAL (10dB)",
            "MULTIPATH": "MODE: MULTIPATH (-10dB)",
        }
        self.hud_mode.set_text(labels.get(self.noise_mode, f"MODE: {self.noise_mode}"))
        self.hud_mode.set_color(colors.get(self.noise_mode, "#38bdf8"))

    # Callbacks tương tác UI
    def set_clean(self, event=None):
        self.noise_mode = "CLEAN"
        self._refresh_mode_badge()

    def set_rbm(self, event=None):
        self.noise_mode = "RBM"
        self.rbm_counter = 0
        self._refresh_mode_badge()

    def set_fan(self, event=None):
        self.noise_mode = "FAN"
        self._refresh_mode_badge()

    def set_thermal(self, event=None):
        self.noise_mode = "THERMAL"
        self._refresh_mode_badge()

    def set_multipath(self, event=None):
        self.noise_mode = "MULTIPATH"
        self._refresh_mode_badge()

    def cycle_model(self, event=None):
        """Chuyển sang mô hình AI thực tế tiếp theo có sẵn trong results/."""
        if len(self.available_models) <= 1:
            return
        cur_idx = self.available_models.index(self.model_key) if self.model_key in self.available_models else -1
        next_key = self.available_models[(cur_idx + 1) % len(self.available_models)]
        self.init_ai_model(next_key)
        self.pred_history.clear()
        self.hud_ai_title.set_text(f"AI HEART RATE ({self.model_spec['name']})")
        self.hud_subtitle.set_text(self._subtitle_text())
        if not self.model_spec["is_jepa"]:
            self.line_jepa_dist.set_data([], [])

    def open_csv_dialog(self, event=None):
        """Mở hộp thoại chọn file *_Radar.csv bất kỳ từ máy tính."""
        if self.test_run:
            return
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            init_dir = str(self.radar_path.parent) if self.radar_path else str(BASE_DIR / "data")
            selected = filedialog.askopenfilename(
                parent=root,
                title="Chọn file tín hiệu Radar UWB (*_Radar.csv)",
                initialdir=init_dir,
                filetypes=[("Radar CSV files", "*_Radar.csv"), ("All CSV files", "*.csv")],
            )
            root.destroy()
            if selected:
                self.load_data(selected, None)
                self.hud_subtitle.set_text(self._subtitle_text())
                self.ax_trend.relim()
        except Exception as exc:
            print(f"[!] Không thể mở file CSV: {exc}")

    def next_patient(self, event=None):
        """Chuyển sang bệnh nhân / phiên đo tiếp theo trong playlist."""
        if len(self.playlist) <= 1:
            return
        self.playlist_idx = (self.playlist_idx + 1) % len(self.playlist)
        r_path, res_path = self.playlist[self.playlist_idx]
        self.load_data(r_path, res_path)
        self.hud_subtitle.set_text(self._subtitle_text())

    def toggle_pause(self, event=None):
        self.is_paused = not self.is_paused
        if self.is_paused:
            self.hud_status.set_text(f"PAUSED | {self.current_end / FS:.1f}s")
            self.hud_status.set_color("#f59e0b")
        else:
            self.hud_status.set_text(f"STREAMING | {self.current_end / FS:.1f}s")
            self.hud_status.set_color("#22c55e")

    def quit_app(self, event=None):
        plt.close(self.fig)

    def on_key(self, event):
        if event.key == "1":
            self.set_clean()
        elif event.key == "2":
            self.set_rbm()
        elif event.key == "3":
            self.set_fan()
        elif event.key == "4":
            self.set_thermal()
        elif event.key == "5":
            self.set_multipath()
        elif event.key in ["m", "M"]:
            self.cycle_model()
        elif event.key in ["o", "O"]:
            self.open_csv_dialog()
        elif event.key in ["n", "N"]:
            self.next_patient()
        elif event.key in [" ", "space"]:
            self.toggle_pause()
        elif event.key in ["q", "Q", "escape"]:
            self.quit_app()

    def infer_current_window(self):
        """
        Thực hiện một bước suy luận thống nhất trên đúng cửa sổ 450 khung hình:
        - Hỗ trợ cả Live Hardware Stream (Radar/PPG/Camera) và Offline CSV
        - Bơm nhiễu 1 lần lên raw_450 -> EMA -> tìm đỉnh phương sai (crop 50 bins)
        - Lọc bandpass & trích 50 kênh spectral50 giống 100% dataset.py
        - Suy luận trực tiếp bằng mô hình PyTorch thật (`RadarJEPA` hoặc `CNN_Config1..5`)
        """
        if self.live_mode:
            raw_450 = self.radar_reader.get_resampled_window(MODEL_WINDOW, FS)
            if raw_450 is None:
                return {
                    "buffering": True,
                    "buffered": self.radar_reader.buffered_count(),
                    "required": self.radar_reader.required_source_frames(MODEL_WINDOW, FS),
                    "error": self.radar_reader.last_error,
                }
            end = self.radar_reader.frames_received
            ctx_start = max(0, end - MODEL_WINDOW)
        else:
            if self.current_end > self.total_frames:
                self.current_end = min(MODEL_WINDOW, self.total_frames)

            end = self.current_end
            ctx_start = max(0, end - MODEL_WINDOW)
            raw_450 = self.radar_full[ctx_start:end, :]
            if raw_450.shape[0] < MODEL_WINDOW:
                pad_len = MODEL_WINDOW - raw_450.shape[0]
                raw_450 = np.pad(raw_450, ((pad_len, 0), (0, 0)), mode="edge")

            # Tiến con trỏ thời gian cho khung tiếp theo
            self.current_end += self.frame_step

        # 1. Bơm nhiễu 1 lần duy nhất cho cả hiển thị lẫn AI
        noisy_450 = self.inject_noise(raw_450)
        ema_450 = apply_exponential_average(noisy_450, alpha=ALPHA)

        # 2. Định vị lồng ngực chính xác như dataset.py
        sb, eb = person_detect_crop_bounds(ema_450, crop_size=50)
        search_limit = min(200, ema_450.shape[1])
        best_bin = int(np.argmax(np.var(ema_450[:, :search_limit], axis=0)))
        if self.locked_bin is None:
            self.locked_bin = best_bin
        else:
            self.locked_bin = int(round(0.75 * self.locked_bin + 0.25 * best_bin))

        cropped_450 = ema_450[:, sb:eb]

        # 3. Trích xuất 50 kênh phổ-hòa tần số & suy luận PyTorch thật
        w_base = sosfiltfilt(self.sos_base, cropped_450, axis=0).astype(np.float32)[None, :, :]
        w_hr = sosfiltfilt(self.sos_hr, cropped_450, axis=0).astype(np.float32)[None, :, :]
        feats, sqi, bpm_grid = extract_spectral50_batch(w_base, w_hr, fs=FS)

        t0 = time.perf_counter()
        inp = torch.from_numpy(feats)
        probs_np = None
        with torch.no_grad():
            if self.model_spec["is_jepa"]:
                hr_tensor, probs_t, _ = self.model.predict_hr(inp, return_dist=True)
                raw_pred = float(hr_tensor.item())
                if probs_t is not None:
                    probs_np = probs_t.squeeze(0).numpy()
            else:
                raw_pred = float(self.model(inp).item())
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Làm mượt nhân quả nhẹ 5 khung (~0.4s) tránh giật số tức thời
        self.pred_history.append(raw_pred)
        if len(self.pred_history) > 5:
            self.pred_history.pop(0)
        ai_hr_bpm = float(np.median(self.pred_history))

        # 4. Nhịp tim tham chiếu (ưu tiên từ máy đo kẹp tay live nếu có, ngược lại từ file Results CSV)
        ref_hr_bpm = None
        abs_err = None
        if self.ppg_reader is not None:
            ref_hr_bpm = self.ppg_reader.get_latest_bpm()
        elif not self.live_mode and self.results_full is not None:
            res_450 = self.results_full[ctx_start:end]
            if res_450.shape[0] < MODEL_WINDOW:
                pad_len = MODEL_WINDOW - res_450.shape[0]
                res_450 = np.pad(res_450, ((pad_len, 0), (0, 0)), mode="edge")
            ref_hr_bpm = compute_clean_hr_bpm(res_450, fs=FS)

        if ref_hr_bpm is not None:
            abs_err = abs(ai_hr_bpm - ref_hr_bpm)
            self.abs_errors.append(abs_err)

        # Lưu lịch sử biểu đồ xu hướng
        self.ai_trend.append(ai_hr_bpm)
        if len(self.ai_trend) > TREND_HISTORY:
            self.ai_trend.pop(0)
        if ref_hr_bpm is not None:
            self.ref_trend.append(ref_hr_bpm)
            if len(self.ref_trend) > TREND_HISTORY:
                self.ref_trend.pop(0)

        # Dữ liệu cho hiển thị đồ thị
        display_ema = ema_450[-DISPLAY_WINDOW:, :DISPLAY_BINS]
        chest_base_disp = w_base[0, -DISPLAY_WINDOW:, best_bin - sb]

        return {
            "end_frame": end,
            "display_ema": display_ema,
            "chest_disp": chest_base_disp,
            "best_bin": best_bin,
            "ai_hr_bpm": ai_hr_bpm,
            "raw_pred": raw_pred,
            "ref_hr_bpm": ref_hr_bpm,
            "abs_err": abs_err,
            "session_mae": float(np.mean(self.abs_errors)) if self.abs_errors else None,
            "infer_ms": infer_ms,
            "sqi": float(sqi[0]),
            "bpm_grid": bpm_grid,
            "probs": probs_np,
        }

    def update_frame(self, frame_num):
        """Cập nhật toàn bộ đồ thị, camera và HUD cho từng khung thời gian thực."""
        if self.is_paused:
            return
        if self.max_frames is not None and frame_num >= self.max_frames:
            self.stop_streams()
            plt.close(self.fig)
            return

        # Cập nhật Camera feed độc lập ngay cả khi radar đang buffer
        if self.cam_reader is not None and self.im_cam is not None:
            cam_frame = self.cam_reader.get_latest_frame()
            if cam_frame is not None:
                self.im_cam.set_data(cam_frame)
                self.cam_status_text.set_text(f"CAM #{self.cam_index}: LIVE")
                self.cam_status_text.set_color("#22c55e")
            elif self.cam_reader.last_error:
                self.cam_status_text.set_text(self.cam_reader.last_error)
                self.cam_status_text.set_color("#ef4444")

        out = self.infer_current_window()
        self.last_stats = out

        if out.get("buffering"):
            err = out.get("error")
            if err:
                self.hud_status.set_text(f"WAIT: {err}")
                self.hud_status.set_color("#ef4444")
            else:
                self.hud_status.set_text(f"BUFFERING {out['buffered']}/{out['required']}")
                self.hud_status.set_color("#f59e0b")
            return

        # 1. Heatmap Radar
        heatmap_data = np.abs(out["display_ema"])
        vmax = float(np.percentile(heatmap_data, 98.5)) + 1e-6
        self.im_radar.set_data(heatmap_data / vmax)
        self.im_radar.set_clim(0.0, 1.0)

        vis_bin = min(max(0, self.locked_bin), DISPLAY_BINS - 1)
        self.chest_lock_line.set_xdata([vis_bin, vis_bin])
        text_x = vis_bin + 3 if vis_bin < DISPLAY_BINS - 32 else vis_bin - 30
        self.lock_text.set_position((text_x, DISPLAY_WINDOW - 14))
        self.lock_text.set_text(f"CHEST BIN {out['best_bin']}")

        # 2. Dạng sóng co bóp ngực
        c_sig = out["chest_disp"]
        c_disp = np.clip((c_sig - np.mean(c_sig)) / (np.std(c_sig) + 1e-6), -3.0, 3.0)
        self.line_chest.set_ydata(c_disp)
        self.ax_chest.set_ylim(min(-2.5, float(np.min(c_disp)) * 1.15), max(2.5, float(np.max(c_disp)) * 1.15))
        if self.noise_mode == "RBM":
            self.line_chest.set_color("#ef4444")
            self.line_chest.set_linewidth(2.4)
        else:
            self.line_chest.set_color("#00f5d4")
            self.line_chest.set_linewidth(1.8)

        # 3. Phổ FFT nhịp thở + xác suất posterior của Radar-JEPA
        n_fft = 1024
        taper = np.hanning(DISPLAY_WINDOW)
        fft_vals = np.abs(fft(c_sig * taper, n_fft))
        freqs = fftfreq(n_fft, 1.0 / FS)
        pos_mask = (freqs >= 0.0) & (freqs <= self.freq_plot_limit)
        f_pos = freqs[pos_mask]
        mag_norm = fft_vals[pos_mask] / (np.max(fft_vals[pos_mask]) + 1e-6)
        self.line_fft.set_data(f_pos, mag_norm)

        resp_mask = (f_pos >= 0.15) & (f_pos <= 0.50)
        if np.any(resp_mask):
            peak_resp_f = float(f_pos[resp_mask][np.argmax(mag_norm[resp_mask])])
            resp_rpm = peak_resp_f * 60.0
            self.marker_resp.set_xdata([peak_resp_f, peak_resp_f])
            self.text_peak_resp.set_position((peak_resp_f + 0.04, 0.96))
            self.text_peak_resp.set_text(f"Resp: {resp_rpm:.1f} RPM")
        else:
            resp_rpm = 18.0

        ai_hz = out["ai_hr_bpm"] / 60.0
        self.marker_ai_hr.set_xdata([ai_hz, ai_hz])
        self.text_peak_hr.set_position((min(ai_hz + 0.04, 2.35), 0.84))
        self.text_peak_hr.set_text(f"AI: {out['ai_hr_bpm']:.1f} BPM")

        if out["probs"] is not None:
            p_norm = out["probs"] / (np.max(out["probs"]) + 1e-6)
            self.line_jepa_dist.set_data(out["bpm_grid"] / 60.0, p_norm)
            conf_str = f"conf: {np.max(out['probs']) * 100:.1f}%"
        else:
            self.line_jepa_dist.set_data([], [])
            conf_str = f"SQI: {out['sqi']:.2f}"

        # 4. Biểu đồ xu hướng nhịp tim (Real AI vs Ref PPG)
        xs_ai = np.arange(len(self.ai_trend))
        self.line_ai_trend.set_data(xs_ai, self.ai_trend)
        if self.ref_trend:
            xs_ref = np.arange(len(self.ref_trend))
            self.line_ref_trend.set_data(xs_ref, self.ref_trend)
            ymin = min(min(self.ai_trend), min(self.ref_trend))
            ymax = max(max(self.ai_trend), max(self.ref_trend))
        else:
            self.line_ref_trend.set_data([], [])
            ymin, ymax = min(self.ai_trend), max(self.ai_trend)
        self.ax_trend.set_xlim(0, max(20, len(self.ai_trend)))
        self.ax_trend.set_ylim(max(40, ymin - 8), min(140, ymax + 8))

        # 5. Cập nhật HUD
        total_lbl = "LIVE" if self.live_mode else str(self.total_frames)
        self.hud_ai_hr.set_text(f"{out['ai_hr_bpm']:.1f} BPM")
        self.hud_ai_meta.set_text(f"{conf_str} | infer: {out['infer_ms']:.1f} ms | frame {out['end_frame']}/{total_lbl}")
        self.hud_resp.set_text(f"{resp_rpm:.1f} RPM")
        self.hud_status.set_color("#22c55e")
        self.hud_status.set_text(
            f"LIVE | {out['end_frame']} frames" if self.live_mode else f"STREAMING | {out['end_frame'] / FS:.1f}s"
        )

        if out["ref_hr_bpm"] is not None:
            self.hud_ref_hr.set_text(f"{out['ref_hr_bpm']:.1f} BPM")
            self.hud_ref_hr.set_color("#10b981")
            self.hud_diff.set_text(f"{out['abs_err']:.1f} BPM")
            self.hud_mae.set_text(f"Session MAE: {out['session_mae']:.2f} BPM")
            if out["abs_err"] < 3.0:
                self.hud_diff.set_color("#10b981")
            elif out["abs_err"] < 8.0:
                self.hud_diff.set_color("#facc15")
            else:
                self.hud_diff.set_color("#ef4444")
        else:
            self.hud_ref_hr.set_text("N/A (No Ref)")
            self.hud_ref_hr.set_color("#64748b")
            self.hud_diff.set_text("N/A")
            self.hud_diff.set_color("#64748b")
            self.hud_mae.set_text("Standalone Mode")

    def run(self):
        """Khởi động ứng dụng (hoặc chạy kiểm thử tuần tự nếu --test-run)."""
        print("[+] Vital Radar Clinical Monitor started.")
        print("    Hotkeys: [1] Clean | [2] RBM | [3] Fan | [4] Thermal | [5] Multipath | [M] Model | [O] Open CSV | [N] Next | [Space] Pause | [Q] Quit")

        if self.test_run:
            n_frames = self.max_frames if self.max_frames is not None else 15
            for i in range(n_frames):
                self.update_frame(i)
                st = self.last_stats
                if st.get("buffering"):
                    print(f"  Step {i:2d}: BUFFERING {st['buffered']}/{st['required']}")
                    continue
                ref_s = f"{st['ref_hr_bpm']:.1f}" if st["ref_hr_bpm"] is not None else "N/A"
                err_s = f"{st['abs_err']:.2f}" if st["abs_err"] is not None else "N/A"
                total_lbl = "LIVE" if self.live_mode else str(self.total_frames)
                print(
                    f"  Frame {st['end_frame']:4d}/{total_lbl} | "
                    f"AI({self.model_spec['name']})={st['ai_hr_bpm']:.1f} BPM | "
                    f"Ref={ref_s} BPM | |Δ|={err_s} | bin={st['best_bin']} | {st['infer_ms']:.1f} ms"
                )
            if self.abs_errors:
                print(f"[+] Test-run completed ({n_frames} steps) | Session MAE: {np.mean(self.abs_errors):.2f} BPM")
            else:
                print(f"[+] Test-run completed ({n_frames} steps, standalone reference-free mode)")
            self.stop_streams()
            plt.close(self.fig)
            return

        self.anim = FuncAnimation(
            self.fig,
            self.update_frame,
            interval=50,
            blit=False,
            cache_frame_data=False,
        )
        try:
            plt.show()
        finally:
            self.stop_streams()


def main():
    parser = argparse.ArgumentParser(description="Vital Radar Monitor - Real AI Clinical Dashboard")
    parser.add_argument("--radar", type=str, default=None, help="Đường dẫn file *_Radar.csv")
    parser.add_argument("--results", type=str, default=None, help="Đường dẫn file *_Results.csv (tùy chọn)")
    parser.add_argument(
        "--model",
        type=str,
        default="jepa",
        choices=list(MODEL_SPECS.keys()),
        help="Mô hình AI thực tế trong results/ (mặc định: jepa)",
    )
    parser.add_argument(
        "--noise",
        type=str,
        default="CLEAN",
        choices=["CLEAN", "RBM", "FAN", "THERMAL", "MULTIPATH"],
        help="Chế độ nhiễu ban đầu (mặc định: CLEAN)",
    )
    parser.add_argument("--step", type=int, default=4, help="Bước nhảy khung hình mỗi lần suy luận (mặc định: 4)")
    parser.add_argument("--live", action="store_true", help="Bật chế độ đọc trực tiếp từ phần cứng / live CSV")
    parser.add_argument("--radar-port", type=str, default=None, help="Cổng Serial (VD: COM3) hoặc đường dẫn CSV đang ghi của Radar")
    parser.add_argument("--radar-baud", type=int, default=115200, help="Baudrate cổng Serial Radar (mặc định: 115200)")
    parser.add_argument("--radar-fps", type=float, default=44.9, help="Tần số lấy mẫu thực của Radar lab (VD: 20.0 hoặc 44.9)")
    parser.add_argument("--ppg-port", type=str, default=None, help="Cổng Serial (VD: COM4) hoặc CSV của máy đo nhịp tim kẹp tay")
    parser.add_argument("--ppg-baud", type=int, default=115200, help="Baudrate cổng Serial máy kẹp tay (mặc định: 115200)")
    parser.add_argument("--cam", type=int, default=None, help="Chỉ số Camera OpenCV (VD: 0) để hiển thị luồng video trực tiếp")
    parser.add_argument("--test-run", action="store_true", help="Chạy kiểm thử suy luận thật và in kết quả tự động")
    parser.add_argument("--max-frames", type=int, default=None, help="Số bước khung hình tối đa khi chạy --test-run")
    args = parser.parse_args()

    app = RadarMonitorApp(
        data_path=args.radar,
        results_path=args.results,
        model_key=args.model,
        noise_mode=args.noise,
        frame_step=args.step,
        test_run=args.test_run,
        max_frames=args.max_frames,
        live_mode=args.live,
        radar_port=args.radar_port,
        radar_baud=args.radar_baud,
        radar_fps=args.radar_fps,
        ppg_port=args.ppg_port,
        ppg_baud=args.ppg_baud,
        cam_index=args.cam,
    )
    app.run()


if __name__ == "__main__":
    main()
