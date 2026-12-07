import matplotlib.pyplot as plt

from pathlib import Path
import numpy as np
import pandas as pd

# Global constants for preprocessing
FS = 44.9
WINDOW_SIZE = 150
STRIDE = 50
ALPHA = 0.99

TRAIN_DIR = Path("D:/AIRB/Nam5/doantichhopliennganh/demo/raw/train")
VALID_DIR = Path("D:/AIRB/Nam5/doantichhopliennganh/demo/raw/valid")

from scipy.fft import fft, ifft, fftfreq
from scipy.signal.windows import hamming


# Processing signals
def fft_bandpass_filter(signal, fs, low_cut=0.8, high_cut=2.0):
    N = len(signal)

    fft_vals = fft(signal)
    freqs = fftfreq(N, 1/fs)

    pos_mask = freqs >= 0
    freqs_pos = freqs[pos_mask]
    fft_mag = np.abs(fft_vals[pos_mask])

    bpf_mask = (np.abs(freqs) >= low_cut) & (np.abs(freqs) <= high_cut)
    fft_filtered = fft_vals * bpf_mask

    filtered_signal = np.real(ifft(fft_filtered))

    return filtered_signal


# Get HR result
def get_HR(signal, FS):
    return time_to_bpm(np.expand_dims(signal[:, 0], 0), FS)[0][0]

def time_to_bpm(y_valid_time, FS):
    y_valid_time = np.atleast_2d(y_valid_time)  # Ensure it's 2D
    N = len(y_valid_time)
    
    z_valid = np.zeros(y_valid_time.shape)
    fmax_valid = np.zeros((N, 1))

    for i in range(N):
        z_valid[i, :], fz = czt(y_valid_time[i], FS, 0.5, 2.0, y_valid_time.shape[1])
        fmax_valid[i] = fz[np.argmax(z_valid[i, :])]  # Get dominant frequency

    bpm_values = fmax_valid * 60  # Convert Hz to BPM
    return bpm_values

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

def read_csv_array(file_path: str, kind: str) -> np.ndarray:
    """
    Read a CSV and convert it to the expected numpy representation.
    kind: "radar" or "results"
    """
    df = pd.read_csv(file_path, header=None)
    arr = df.to_numpy()

    if kind == "radar":
        # same as tmp.py: drop first column, keep range bins
        arr = arr[:, 1:].astype(np.float32)
    elif kind == "results":
        # same as tmp.py: keep only PPG values
        arr = arr[:, :1].astype(np.float32)
    else:
        raise ValueError(f"Unsupported kind: {kind}")

    return arr


def pair_radar_results(base_dir: str):
    """
    Find paired radar/results files under a folder.
    Returns a list of (radar_path, results_path).
    """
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


def window_1d_sequence(x: np.ndarray, y: np.ndarray, window_size: int = WINDOW_SIZE, stride: int = STRIDE):
    """
    Sliding-window over the first dimension.
    x: (T, C) or (T,)
    y: (T, 1) or (T,)
    returns:
      x_windows: (N, window_size, C)
      y_windows: (N, window_size, 1) or (N, window_size)
    """
    if x.shape[0] != y.shape[0]:
        min_len = min(x.shape[0], y.shape[0])
        x = x[:min_len]
        y = y[:min_len]

    x_windows = []
    y_windows = []

    for start in range(0, x.shape[0] - window_size + 1, stride):
        end = start + window_size
        x_windows.append(x[start:end])
        y_windows.append(y[start:end])

    if len(x_windows) == 0:
        return np.empty((0, window_size, x.shape[1] if x.ndim > 1 else 1), dtype=x.dtype), \
               np.empty((0, window_size, y.shape[1] if y.ndim > 1 else 1), dtype=y.dtype)

    x_windows = np.stack(x_windows)
    y_windows = np.stack(y_windows)
    return x_windows, y_windows


from scipy.signal import lfilter, lfilter_zi

def apply_exponential_average(x_windows: np.ndarray, alpha: float = ALPHA):
    """
    Apply exponential moving average along time axis for each sample and each feature.
    x_windows shape: (N, W, C)
    """
    if x_windows.ndim == 1:
        x_windows = x_windows[:, None]
        
    b = [1.0 - alpha]
    a = [1.0, -alpha]
    zi = lfilter_zi(b, a)
    
    if x_windows.ndim == 3:
        # lfilter over axis=1 for (N, W, C)
        # zi shape must match the other dimensions, which is tricky.
        # It's easier to keep the old Python loop or properly broadcast zi.
        out = np.empty_like(x_windows, dtype=np.float32)
        out[:, 0, :] = x_windows[:, 0, :]
        for t in range(1, x_windows.shape[1]):
            out[:, t, :] = alpha * out[:, t - 1, :] + (1.0 - alpha) * x_windows[:, t, :]
        return x_windows - out
    else:
        bg, _ = lfilter(b, a, x_windows, axis=0, zi=zi * x_windows[0:1, :])
        return x_windows - bg


def build_split_dataset(split_dir: str):
    """
    Build dataset for one split (train or valid).
    Returns:
      X: (N, W, C)
      y: (N, W, 1)
    """
    pairs = pair_radar_results(split_dir)
    X_all = []
    y_all = []

    for radar_path, results_path in pairs:
        radar = read_csv_array(str(radar_path), kind="radar")
        results = read_csv_array(str(results_path), kind="results")

        # enforce same time length
        T = min(radar.shape[0], results.shape[0])
        radar = radar[:T]
        results = results[:T]

        x_win, y_win = window_1d_sequence(radar, results, window_size=WINDOW_SIZE, stride=STRIDE)

        # if x_win.shape[0] == 0:
        #     continue

        # # apply EMA on input windows
        # x_win = apply_exponential_average(x_win, alpha=ALPHA)

        X_all.append(x_win)
        y_all.append(y_win)

        # Testing
        # X_all.append(radar)
        # y_all.append(results)
        break


    if len(X_all) == 0:
        return np.empty((0, WINDOW_SIZE, 0), dtype=np.float32), np.empty((0, WINDOW_SIZE, 0), dtype=np.float32)

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)

    return X, y


def build_train_valid_datasets():
    X_train, y_train = build_split_dataset(str(TRAIN_DIR))
    X_valid, y_valid = build_split_dataset(str(VALID_DIR))

    return {
        "train": {"X": X_train, "y": y_train},
        "valid": {"X": X_valid, "y": y_valid},
    }

if __name__ == '__main__':
    import time

    start = time.time()
    proc = build_train_valid_datasets()
    print(f'Process cost {time.time() - start:.2f} seconds...')

    train, valid = proc['train'], proc['valid']
    print('Train data shape:', train['X'].shape, train['y'].shape)
    print('Valid data shape:', valid['X'].shape, valid['y'].shape)
    
    if train['y'].shape[0] > 0:
        i = np.random.randint(0, train['y'].shape[0])

        print('Sample', i)
        radar = train['X'][i]
        result = train['y'][i]

        # Visualize PPG signal and BPM values
        PPG_signal = result[:150]
        print(f'HR: {get_HR(PPG_signal, FS)} BPM')

        plt.figure(figsize = (16, 6))

        plt.plot(PPG_signal, 'g')
        plt.xlabel('Time')
        plt.ylabel('Amplitude')
        plt.title('PPG signal')

        plt.tight_layout()
        plt.show()

        # Visualize radar data
        radar_show = radar[:, :200]

        a = plt.pcolormesh(radar_show, cmap='jet')
        plt.colorbar(a)
        plt.xlabel('Fast time')
        plt.ylabel('Slow time')
        plt.axis('off')
        plt.show()
    else:
        print("No training data found at the hardcoded paths to visualize.")

