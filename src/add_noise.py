import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.ndimage import shift
from pathlib import Path
import sys

# Ensure UTF-8 encoding for stdout
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

def add_thermal_noise(radar_matrix, target_snr_db=10):
    """
    Thermal Noise: x' = x + n, n ~ N(0, Pn)
    với SNR = 10 * log10(Psig / Pn)
    """
    signal_power = np.mean(radar_matrix ** 2)
    signal_power_db = 10 * np.log10(signal_power + 1e-10)
    noise_power_db = signal_power_db - target_snr_db
    noise_power = 10 ** (noise_power_db / 10)
    
    noise = np.random.normal(0, np.sqrt(noise_power), radar_matrix.shape)
    noisy_radar = radar_matrix + noise
    return noisy_radar.astype(radar_matrix.dtype, copy=False)

def add_static_clutter(radar_matrix, clutter_db=-20, num_scatterers=1):
    """
    Static Clutter: Thêm hằng số biên độ vào dọc trục slow-time tại một số range bins cố định.
    Biên độ được tính theo dB so với mục tiêu.
    """
    noisy_radar = np.copy(radar_matrix)
    _, num_bins = radar_matrix.shape

    # Ước lượng biên độ của Target theo trị tuyệt đối vì sóng RF lưỡng cực
    target_amplitude = np.max(np.abs(radar_matrix))
    clutter_amp = target_amplitude * (10 ** (clutter_db / 20.0))

    # Chọn an toàn range bin gây nhiễu
    low_bin = 50 if num_bins >= 150 else 0
    high_bin = min(150, num_bins)
    pool = range(low_bin, high_bin)
    k = min(num_scatterers, len(pool))
    if k > 0:
        clutter_bins = np.random.choice(pool, k, replace=False)
        for c_bin in clutter_bins:
            noisy_radar[:, c_bin] += clutter_amp

    return noisy_radar

def add_position_uncertainty(radar_matrix, range_std_bins=1.0):
    """
    Position / Range Uncertainty:
    Làm xê dịch tín hiệu ngẫu nhiên theo chiều Range bin (tương đương sai số đo đạc cự ly).
    """
    noisy = np.copy(radar_matrix)
    T, R = noisy.shape
    for t in range(T):
        shift_val = np.random.normal(0, range_std_bins)
        # Sử dụng scipy.ndimage.shift để dịch mảng
        noisy[t, :] = shift(noisy[t, :], shift_val, mode='nearest')
    return noisy

def add_multipath_noise(radar_matrix, attenuation_db=-10, delay_bins=10):
    """Multipath: Sóng phản xạ tạo ra bóng ma trễ và suy hao biên độ."""
    noisy_radar = np.copy(radar_matrix)
    attenuation_factor = 10 ** (attenuation_db / 20.0)
    multipath_signal = np.roll(radar_matrix, shift=delay_bins, axis=1) * attenuation_factor
    multipath_signal[:, :delay_bins] = 0
    noisy_radar += multipath_signal
    return noisy_radar


def plot_single_image(radar_matrix, title, save_path, vmin=0, vmax=None):
    """
    Vẽ và lưu từng ảnh riêng biệt
    """
    plt.figure(figsize=(7, 5))
    radar_show = radar_matrix[:500, :200]
    current_vmax = vmax if vmax is not None else np.max(radar_show)
    
    # Dùng abs() và colormap jet
    pcm = plt.pcolormesh(np.abs(radar_show), shading='auto', cmap='jet', vmin=vmin, vmax=current_vmax)
    plt.title(title, fontsize=14, pad=15, fontweight='bold')
    plt.xlabel('Range bin', fontsize=12)
    plt.ylabel('Slow-time', fontsize=12)
    plt.colorbar(pcm)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    train_dir = base_dir / "data" / "raw" / "train"
    radar_files = list(train_dir.rglob("*_Radar.csv"))
    
    if not radar_files:
        print("Cảnh báo: Không tìm thấy file radar trong data/raw/train.")
        radar = np.zeros((1000, 200))
        radar[:, 30:40] = 1.0 # Tín hiệu ảo
    else:
        print(f"Đang tải dữ liệu gốc từ: {radar_files[0].name}")
        radar = pd.read_csv(radar_files[0], header=None).to_numpy()[:, 1:]
    
    # Lấy max gốc để cố định thang màu cho tất cả ảnh
    global_vmax = np.max(radar[:500, :200])

    # Tạo cấu trúc thư mục rõ ràng
    out_base = base_dir / "results" / "noise_simulation"
    
    # 1. Receiver Thermal Noise
    print("Đang tạo ảnh cho Receiver Thermal Noise...")
    thermal_dir = out_base / "thermal_noise"
    thermal_dir.mkdir(parents=True, exist_ok=True)
    snrs = [30, 20, 10, 0]
    for snr in snrs:
        noisy = add_thermal_noise(radar, target_snr_db=snr)
        plot_single_image(noisy, f"Receiver Thermal Noise: SNR = {snr} dB", 
                          thermal_dir / f"thermal_snr_{snr}dB.png", 
                          vmin=0, vmax=global_vmax)
                          
    # 2. Static Clutter
    print("Đang tạo ảnh cho Static Clutter...")
    clutter_dir = out_base / "static_clutter"
    clutter_dir.mkdir(parents=True, exist_ok=True)
    clutter_dbs = [-40, -30, -20, -10, 0]
    for cdb in clutter_dbs:
        noisy = add_static_clutter(radar, clutter_db=cdb, num_scatterers=1)
        plot_single_image(noisy, f"Static Clutter: amplitude = {cdb} dB", 
                          clutter_dir / f"static_clutter_{str(cdb).replace('-','minus_')}dB.png", 
                          vmin=0, vmax=global_vmax)
                          
    # 3. Position / Range Uncertainty
    print("Đang tạo ảnh cho Position Uncertainty...")
    pos_dir = out_base / "position_uncertainty"
    pos_dir.mkdir(parents=True, exist_ok=True)
    range_stds = [0.1, 0.5, 1.0, 2.0]
    for std in range_stds:
        noisy = add_position_uncertainty(radar, range_std_bins=std)
        plot_single_image(noisy, f"Range Uncertainty = {std} bins", 
                          pos_dir / f"pos_uncertainty_{str(std).replace('.','_')}bins.png", 
                          vmin=0, vmax=global_vmax)
                          
    print(f"Hoàn thành! Toàn bộ file ảnh đã được lưu tại: {out_base}")
