import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.fft import fft, ifft, fftfreq
from scipy.signal.windows import hamming

# --- CONSTANTS ---
WINDOW_SIZE = 450 
STRIDE = 50       
FS = 44.9         
ALPHA = 0.99

def pair_radar_results(base_dir: str):
    """Find paired radar/results files under a folder."""
    base_path = Path(base_dir)
    grouped = {}
    for file in base_path.rglob("*.csv"):
        if file.name.endswith("_Radar.csv"):
            key = file.name.replace("_Radar.csv", "")
            grouped.setdefault(key, {})["radar"] = file
        elif file.name.endswith("_Results.csv"):
            key = file.name.replace("_Results.csv", "")
            grouped.setdefault(key, {})["results"] = file
    pairs = []
    for key, item in grouped.items():
        if "radar" in item and "results" in item:
            pairs.append((item["radar"], item["results"]))
    return sorted(pairs)

def read_csv_array(file_path: str, kind: str, max_radar_bins: int = 225) -> np.ndarray:
    """Đọc CSV nhanh bằng cách chỉ lấy các cột cần thiết (tới 225 bins cho radar, 2 cột cho results)."""
    if kind == "radar":
        with open(file_path, "rb") as f:
            n_cols = f.readline().count(b",") + 1
        if max_radar_bins is not None:
            usecols = range(1, min(max_radar_bins + 1, n_cols))
        else:
            usecols = range(1, n_cols)
        return pd.read_csv(file_path, header=None, usecols=usecols, dtype=np.float32).to_numpy()
    elif kind == "results":
        with open(file_path, "rb") as f:
            n_cols = f.readline().count(b",") + 1
        usecols = [0, 1] if n_cols >= 2 else [0]
        return pd.read_csv(file_path, header=None, usecols=usecols, dtype=np.float32).to_numpy()
    return pd.read_csv(file_path, header=None, dtype=np.float32).to_numpy()

from .add_noise import add_thermal_noise, add_static_clutter, add_multipath_noise
from scipy.signal import lfilter, lfilter_zi, butter, sosfiltfilt
from scipy.fft import rfft, rfftfreq


# --- Signal Processing ---
def apply_bpf(signal, fs=FS, low_cut=0.01, high_cut=5.0):
    """Apply Bandpass filter (low_cut - high_cut Hz) over the time dimension."""
    N = signal.shape[0]
    fft_vals = fft(signal, axis=0)
    freqs = fftfreq(N, 1 / fs)

    bpf_mask = (np.abs(freqs) >= low_cut) & (np.abs(freqs) <= high_cut)
    if signal.ndim > 1:
        bpf_mask = bpf_mask[:, None]

    fft_filtered = fft_vals * bpf_mask
    return np.real(ifft(fft_filtered, axis=0)).astype(np.float32)


def apply_exponential_average(x_window, alpha=ALPHA):
    """Khử nhiễu nền bằng Exponential moving average. Trả về tín hiệu đã trừ nền."""
    b = [1.0 - alpha]
    a = [1.0, -alpha]
    zi = lfilter_zi(b, a)
    bg, _ = lfilter(b, a, x_window, axis=0, zi=zi * x_window[0:1, :])
    return (x_window - bg).astype(np.float32)


def person_detect_crop_bounds(radar_window, crop_size=50):
    """Tìm khoảng range bin [start_bin, end_bin) quanh đỉnh phương sai lớn nhất."""
    search_limit = min(200, radar_window.shape[1])
    variances = np.var(radar_window[:, :search_limit], axis=0)
    best_bin = int(np.argmax(variances))

    half_crop = crop_size // 2
    start_bin = best_bin - half_crop
    end_bin = best_bin + (crop_size - half_crop)

    if start_bin < 0:
        start_bin = 0
        end_bin = min(crop_size, radar_window.shape[1])
    elif end_bin > radar_window.shape[1]:
        end_bin = radar_window.shape[1]
        start_bin = max(0, end_bin - crop_size)

    return start_bin, end_bin


def person_detect_crop(radar_window, crop_size=50):
    """Select 50 range bins around the maximum variance bin."""
    start_bin, end_bin = person_detect_crop_bounds(radar_window, crop_size=crop_size)
    return radar_window[:, start_bin:end_bin]


def czt(x, fs, fl, fh, M):
    """Compute the Chirp z-Transform (CZT)."""
    fn = np.arange(M) / M
    fz = (fh - fl) * fn + fl
    W = np.exp(-1j * 2 * np.pi * (fh - fl) / (M * fs))
    A = np.exp(1j * 2 * np.pi * fl / fs)

    x = np.asarray(x, dtype=np.complex64) * hamming(M)
    N = x.size
    L = int(2**np.ceil(np.log2(M + N - 1)))

    n = np.arange(N, dtype=float)
    y = np.power(A, -n) * np.power(W, n**2 / 2) * x
    Y = np.fft.fft(y, L)

    v = np.zeros(L, dtype=np.complex64)
    v[:M] = np.power(W, -n[:M]**2 / 2)
    v[L - N + 1:] = np.power(W, -n[N - 1:0:-1]**2 / 2)
    V = np.fft.fft(v)

    g = np.fft.ifft(V * Y)[:M]
    k = np.arange(M)
    g *= np.power(W, k**2 / 2)

    return abs(g), fz


def get_HR(signal, FS):
    sig = signal[:, 0] - np.mean(signal[:, 0])
    return time_to_bpm(np.expand_dims(sig, 0), FS)[0][0]


def time_to_bpm(y_valid_time, FS):
    y_valid_time = np.atleast_2d(y_valid_time)
    N = len(y_valid_time)
    z_valid = np.zeros(y_valid_time.shape, dtype=float)
    fmax_valid = np.zeros((N, 1))

    for i in range(N):
        sig = y_valid_time[i] - np.mean(y_valid_time[i])
        z_valid[i, :], fz = czt(sig, FS, 0.70, 2.25, y_valid_time.shape[1])
        fmax_valid[i] = fz[np.argmax(z_valid[i, :])]

    return fmax_valid * 60.0


def compute_clean_hr_bpm(y_win: np.ndarray, fs: float = FS, n_fft: int = 2048) -> float:
    """Tính nhịp tim chuẩn (BPM) từ sóng PPG thô ở Cột 0 (loại bỏ gai cảm biến Cột 1)."""
    ppg = y_win[:, 0].astype(np.float32)
    if np.std(ppg) < 1e-6 and y_win.shape[1] > 1:
        return float(np.median(y_win[:, 1]))
    w = (ppg - np.mean(ppg)) * np.hanning(len(ppg)).astype(np.float32)
    freqs = rfftfreq(n_fft, 1.0 / fs)
    gt_mask = (freqs >= 0.70) & (freqs <= 2.25)
    spec = np.abs(rfft(w, n_fft))[gt_mask]
    return float(freqs[gt_mask][np.argmax(spec)] * 60.0)


def extract_spectral50_batch(
    w_base: np.ndarray,
    w_hr: np.ndarray,
    fs: float = FS,
    n_fft: int = 2048,
    chunk_size: int = 256,
):
    """
    Trích xuất 50 kênh phổ-hòa tần số (N, K=69, 50) tương thích trực tiếp với in_channels=50
    của 5 mô hình CNN_Config1..5 gốc (gồm 12 bin tim, 12 đạo hàm, các kênh sub-harmonic f/2..f/4,
    tọa độ tần số chuẩn hóa và 13 dải cơ sở RBF trong vùng 42-131 BPM).
    Trả về (feats, sqi, bpm_grid).
    """
    n_samples, t_len, _ = w_hr.shape
    freqs = rfftfreq(n_fft, 1.0 / fs)
    m_hr = (freqs >= 0.70) & (freqs <= 2.20)
    m_base = (freqs >= 0.10) & (freqs <= 2.30)
    bpm_grid = (freqs[m_hr] * 60.0).astype(np.float32)
    idx_hr = np.where(m_hr)[0]

    tap = np.hanning(t_len)[None, :, None].astype(np.float32)
    tap_dx = np.hanning(t_len - 1)[None, :, None].astype(np.float32)

    sub2_idx = np.round(idx_hr / 2.0).astype(int)
    sub3_idx = np.round(idx_hr / 3.0).astype(int)
    sub4_idx = np.round(idx_hr / 4.0).astype(int)
    harm2_idx = np.minimum((n_fft // 2), idx_hr * 2)

    f_norm = ((bpm_grid - 40.0) / 95.0)[None, :]
    centers = np.linspace(45.0, 125.0, 13)
    rbf_basis = [np.exp(-0.5 * ((bpm_grid[None, :] - c) / 8.0) ** 2).astype(np.float32) for c in centers]

    all_feats, all_sqi = [], []
    for s in range(0, n_samples, chunk_size):
        xb_chunk = w_base[s:s + chunk_size]
        xh_chunk = w_hr[s:s + chunk_size]

        var_hr = np.var(xh_chunk, axis=1)
        top_idx = np.argsort(var_hr, axis=1)[:, -12:]

        xb = np.take_along_axis(xb_chunk, top_idx[:, None, :], axis=2)
        xh = np.take_along_axis(xh_chunk, top_idx[:, None, :], axis=2)

        fb = np.abs(rfft(xb * tap, n_fft, axis=1))
        fh = np.abs(rfft(xh * tap, n_fft, axis=1))
        dx = np.diff(xh, axis=1)
        fdx = np.abs(rfft(dx * tap_dx, n_fft, axis=1))

        p_top12 = fh[:, m_hr, :] ** 2
        p_top12 /= (np.max(p_top12, axis=1, keepdims=True) + 1e-6)
        p_dx12 = fdx[:, m_hr, :] ** 2
        p_dx12 /= (np.max(p_dx12, axis=1, keepdims=True) + 1e-6)

        p_hr = np.mean(p_top12, axis=2)
        p_hr /= (np.max(p_hr, axis=1, keepdims=True) + 1e-6)

        p_dx = np.mean(p_dx12, axis=2)
        p_dx /= (np.max(p_dx, axis=1, keepdims=True) + 1e-6)

        p_log = np.log1p(10.0 * p_hr)
        p_log /= (np.max(p_log, axis=1, keepdims=True) + 1e-6)

        p_all_b = np.mean(fb ** 2, axis=2)
        p_all_b /= (np.max(p_all_b[:, m_base], axis=1, keepdims=True) + 1e-6)
        sub2 = p_all_b[:, sub2_idx]
        sub3 = p_all_b[:, sub3_idx]
        sub4 = p_all_b[:, sub4_idx]
        harm2 = p_all_b[:, harm2_idx]

        p_top1 = p_top12[:, :, -1]
        p_top3 = np.mean(p_top12[:, :, -3:], axis=2)
        p_top3 /= (np.max(p_top3, axis=1, keepdims=True) + 1e-6)

        rbf_chans = [p_dx * b for b in rbf_basis]
        extra = np.stack(
            [
                p_hr, p_dx, p_log, p_top1, p_top3, sub2, sub3, sub4, harm2,
                p_dx * f_norm, p_hr * f_norm, (p_dx ** 2) * f_norm, (p_dx ** 3) * f_norm,
            ]
            + rbf_chans,
            axis=-1,
        )

        feats = np.concatenate([p_top12, p_dx12, extra], axis=-1).astype(np.float32)
        sqi = (np.max(p_dx, axis=1) / (np.mean(p_dx, axis=1) + 1e-6)).astype(np.float32)
        all_feats.append(feats)
        all_sqi.append(sqi)

    return np.concatenate(all_feats, axis=0), np.concatenate(all_sqi, axis=0), bpm_grid


def _inject_deterministic_noise(radar_win: np.ndarray, seed: int, prob: float) -> np.ndarray:
    """Bơm nhiễu ngẫu nhiên có seed cố định để đánh giá công bằng trên tập valid."""
    rng_state = np.random.get_state()
    np.random.seed(seed)
    out = np.copy(radar_win)
    if np.random.rand() < prob:
        noise_type = np.random.randint(0, 3)
        if noise_type == 0:
            out = add_thermal_noise(out, target_snr_db=np.random.uniform(0, 30))
        elif noise_type == 1:
            out = add_static_clutter(out, clutter_db=np.random.uniform(-40, 0), num_scatterers=np.random.randint(1, 5))
        else:
            out = add_multipath_noise(out, attenuation_db=np.random.uniform(-20, -5), delay_bins=np.random.randint(5, 20))
    np.random.set_state(rng_state)
    return out


class RadarVitalDataset(Dataset):
    """
    Dataset Radar UWB cho 5 mô hình CNN_Config1..5 gốc (hỗ trợ cả 'spectral50' (69, 50) và 'time' (450, 50)).
    Nhiễu chỉ bơm khi test/valid (is_train=False), train dùng dữ liệu sạch.
    """
    def __init__(
        self,
        data_dir,
        is_train=True,
        augment_prob=0.5,
        feature_mode="spectral50",
        label_mode="czt",
        low_cut=0.70,
        high_cut=2.35,
        use_cache=True,
    ):
        super().__init__()
        self.is_train = is_train
        self.augment_prob = float(augment_prob)
        self.feature_mode = feature_mode
        self.label_mode = label_mode
        self.low_cut = float(low_cut)
        self.high_cut = float(high_cut)

        pairs = pair_radar_results(data_dir)
        data_path = Path(data_dir)
        split_tag = data_path.name
        cache_name = f".cache_v2_{split_tag}_{feature_mode}_{label_mode}_lc{low_cut:.2f}_hc{high_cut:.2f}_aug{self.augment_prob:.1f}.npz"
        cache_path = data_path.parent / cache_name

        # Kiểm tra cache đĩa (cho chế độ pre-computed: clean train hoặc deterministic valid)
        can_use_disk_cache = use_cache and ((self.augment_prob == 0.0) or (not self.is_train))
        if can_use_disk_cache and cache_path.exists():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                if int(cached["num_pairs"]) == len(pairs):
                    self.X = cached["X"].astype(np.float32)
                    self.y = cached["y"].astype(np.float32)
                    self.rec_ids = cached["rec_ids"].astype(np.int64)
                    self.sqi = cached["sqi"].astype(np.float32)
                    self.dynamic_aug = False
                    print(f"[+] Loaded cached {feature_mode} dataset from {cache_path.name}: {len(self.X)} windows")
                    return
            except Exception:
                pass

        print(f"Loading and pre-processing ({feature_mode}, label={label_mode}) dataset from {data_dir} ({len(pairs)} files)...")
        self.dynamic_aug = bool(self.is_train and self.augment_prob > 0.0 and self.feature_mode == "time")

        sos_hr = butter(4, [0.70, 2.35], btype="bandpass", fs=FS, output="sos")
        sos_base = butter(4, [0.05, 5.0], btype="bandpass", fs=FS, output="sos")
        sos_time = butter(4, [self.low_cut, self.high_cut], btype="bandpass", fs=FS, output="sos")

        x_list, base_list, hr_list, y_list, rec_list, sqi_list = [], [], [], [], [], []
        self.raw_samples = []
        global_idx = 0

        for r_id, (radar_path, results_path) in enumerate(pairs):
            if r_id > 0 and r_id % 10 == 0:
                print(f"  ... processed {r_id}/{len(pairs)} files", flush=True)
            radar = read_csv_array(str(radar_path), kind="radar", max_radar_bins=225)
            results = read_csv_array(str(results_path), kind="results")

            T = min(radar.shape[0], results.shape[0])
            radar = radar[:T]
            results = results[:T]

            # Nếu không bơm nhiễu, lọc sẵn cả file 1 lần duy nhất
            if self.augment_prob == 0.0:
                ema_full = apply_exponential_average(radar, ALPHA)
                if self.feature_mode == "spectral50":
                    base_full = sosfiltfilt(sos_base, ema_full, axis=0).astype(np.float32)
                    hr_full = sosfiltfilt(sos_hr, ema_full, axis=0).astype(np.float32)
                elif not self.dynamic_aug:
                    time_full = sosfiltfilt(sos_time, ema_full, axis=0).astype(np.float32)

            for start in range(0, T - WINDOW_SIZE + 1, STRIDE):
                end = start + WINDOW_SIZE
                y_win = results[start:end]
                if self.label_mode == "czt":
                    hr_bpm = compute_clean_hr_bpm(y_win, fs=FS)
                else:
                    hr_bpm = float(np.mean(y_win[:, 1])) if y_win.shape[1] > 1 else float(np.mean(y_win[:, 0]))

                if self.dynamic_aug:
                    self.raw_samples.append((radar[start:end], hr_bpm, r_id))
                    y_list.append(hr_bpm)
                    rec_list.append(r_id)
                    global_idx += 1
                    continue

                if self.augment_prob == 0.0:
                    sb, eb = person_detect_crop_bounds(ema_full[start:end], crop_size=50)
                    if self.feature_mode == "spectral50":
                        base_list.append(base_full[start:end, sb:eb])
                        hr_list.append(hr_full[start:end, sb:eb])
                    else:
                        w_t = time_full[start:end, sb:eb]
                        r_mean, r_std = w_t.mean(), w_t.std()
                        w_t = np.clip((w_t - r_mean) / r_std, -3.0, 3.0) if r_std > 1e-8 else np.zeros_like(w_t)
                        x_list.append(w_t.astype(np.float32))
                else:
                    # Bơm nhiễu cố định 1 lần duy nhất trong __init__ cho valid
                    seed = global_idx if not self.is_train else (global_idx + 100000)
                    w_noisy = _inject_deterministic_noise(radar[start:end], seed=seed, prob=self.augment_prob)
                    w_ema = person_detect_crop(apply_exponential_average(w_noisy, ALPHA), crop_size=50)
                    if self.feature_mode == "spectral50":
                        base_list.append(sosfiltfilt(sos_base, w_ema, axis=0).astype(np.float32))
                        hr_list.append(sosfiltfilt(sos_hr, w_ema, axis=0).astype(np.float32))
                    else:
                        w_t = sosfiltfilt(sos_time, w_ema, axis=0).astype(np.float32)
                        r_mean, r_std = w_t.mean(), w_t.std()
                        w_t = np.clip((w_t - r_mean) / r_std, -3.0, 3.0) if r_std > 1e-8 else np.zeros_like(w_t)
                        x_list.append(w_t.astype(np.float32))

                y_list.append(hr_bpm)
                rec_list.append(r_id)
                global_idx += 1

        self.y = np.array(y_list, dtype=np.float32)
        self.rec_ids = np.array(rec_list, dtype=np.int64)

        if self.dynamic_aug:
            self.X = None
            self.sqi = np.ones(len(self.y), dtype=np.float32)
            return

        if self.feature_mode == "spectral50":
            w_base_arr = np.stack(base_list, axis=0)
            w_hr_arr = np.stack(hr_list, axis=0)
            self.X, self.sqi, _ = extract_spectral50_batch(w_base_arr, w_hr_arr, fs=FS)
        else:
            self.X = np.stack(x_list, axis=0).astype(np.float32)
            self.sqi = np.ones(len(self.y), dtype=np.float32)

        if can_use_disk_cache and len(self.y) > 0:
            try:
                np.savez(cache_path, X=self.X, y=self.y, rec_ids=self.rec_ids, sqi=self.sqi, num_pairs=len(pairs))
                print(f"[+] Saved dataset cache to {cache_path.name}")
            except Exception:
                pass

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        if not self.dynamic_aug:
            return torch.from_numpy(self.X[idx]), torch.tensor([self.y[idx]], dtype=torch.float32)

        raw_win, hr_bpm, _ = self.raw_samples[idx]
        radar_win = np.copy(raw_win)
        if np.random.rand() < self.augment_prob:
            noise_type = np.random.randint(0, 3)
            if noise_type == 0:
                radar_win = add_thermal_noise(radar_win, target_snr_db=np.random.uniform(0, 30))
            elif noise_type == 1:
                radar_win = add_static_clutter(radar_win, clutter_db=np.random.uniform(-40, 0), num_scatterers=np.random.randint(1, 5))
            else:
                radar_win = add_multipath_noise(radar_win, attenuation_db=np.random.uniform(-20, -5), delay_bins=np.random.randint(5, 20))

        radar_win = apply_exponential_average(radar_win, ALPHA)
        radar_win = person_detect_crop(radar_win, crop_size=50)
        radar_win = apply_bpf(radar_win, FS, self.low_cut, self.high_cut)
        r_mean, r_std = radar_win.mean(), radar_win.std()
        if r_std > 1e-8:
            radar_win = np.clip((radar_win - r_mean) / r_std, -3.0, 3.0)
        else:
            radar_win = np.zeros_like(radar_win)

        return torch.tensor(radar_win, dtype=torch.float32), torch.tensor([hr_bpm], dtype=torch.float32)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    valid_dir = base_dir / "data" / "raw" / "valid"
    if valid_dir.exists():
        ds = RadarVitalDataset(valid_dir, is_train=False, augment_prob=1.0, feature_mode="spectral50")
        print(f"Total valid samples: {len(ds)}")
        if len(ds) > 0:
            x, y = ds[0]
            print(f"x shape: {x.shape}, y: {y.item():.2f}")
