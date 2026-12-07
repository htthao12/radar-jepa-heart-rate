import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Ensure UTF-8 encoding for stdout
sys.stdout.reconfigure(encoding='utf-8')

base_dir = Path(__file__).resolve().parent.parent
TRAIN_DIR = base_dir / "data" / "raw" / "train"

def add_rbm(radar_matrix, duration=25):
    """
    Random Body Movement (RBM): 
    Mô phỏng cử động ngẫu nhiên làm khuếch đại mạnh tín hiệu phản xạ 
    trong một khoảng thời gian ngắn trên tất cả các khoảng cách.
    """
    noisy = np.copy(radar_matrix)
    T, R = noisy.shape
    start = T // 2 - duration // 2
    noisy[start:start+duration, :] *= 6.0 # Khuếch đại mạnh biên độ
    return noisy

def add_dynamic_clutter(radar_matrix, bin_idx=80, freq=4.0, fs=44.9):
    """
    Dynamic Clutter (Nhiễu Động): 
    Mô phỏng một vật thể rung lắc hoặc xoay (như quạt máy) tại một khoảng cách cố định, 
    tạo ra dải tần số tuần hoàn đánh lừa nhịp tim.
    """
    noisy = np.copy(radar_matrix)
    T, R = noisy.shape
    t = np.arange(T) / fs
    target_amp = np.max(radar_matrix) * 1.5
    # Tín hiệu dao động tuần hoàn
    clutter = target_amp * np.sin(2 * np.pi * freq * t)
    
    noisy[:, bin_idx] += np.abs(clutter)
    noisy[:, bin_idx-1] += np.abs(clutter) * 0.5
    noisy[:, bin_idx+1] += np.abs(clutter) * 0.5
    return noisy

def add_interference(radar_matrix):
    """
    Interference (Nhiễu giao thoa vô tuyến):
    Mô phỏng các xung gai (spikes) năng lượng cao đâm ngang dải tần 
    do các thiết bị không dây khác phát ra.
    """
    noisy = np.copy(radar_matrix)
    T, R = noisy.shape
    num_spikes = 8
    # Tạo các vạch gai ngẫu nhiên
    for _ in range(num_spikes):
        t_idx = np.random.randint(0, T)
        noisy[t_idx, :] += np.max(radar_matrix) * 3.0
    return noisy

def main():
    radar_files = list(TRAIN_DIR.rglob("*_Radar.csv"))
    if not radar_files:
        print("Không tìm thấy dữ liệu radar mẫu.")
        return
    radar_path = radar_files[0]
    
    print(f"Đang đọc dữ liệu từ: {radar_path.name}")
    df = pd.read_csv(radar_path, header=None)
    radar_full = df.to_numpy()[:, 1:].astype(np.float32)
    
    # Cắt 150 frames, 200 range bins để giống các ảnh trước
    T_SHOW, R_SHOW = 150, 200
    radar_clean = radar_full[0:T_SHOW, 0:R_SHOW]
    
    print("Đang tạo các mô phỏng nhiễu phức tạp...")
    rbm_noise = add_rbm(radar_clean)
    dynamic_clutter = add_dynamic_clutter(radar_clean)
    interference = add_interference(radar_clean)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    titles = [
        "1. Original Signal (Gốc sạch)", 
        "2. Random Body Movement (RBM - Cử động ngẫu nhiên)", 
        "3. Dynamic Clutter (Quạt máy/Vật di động)", 
        "4. Radio Interference (Giao thoa vô tuyến)"
    ]
    data = [radar_clean, rbm_noise, dynamic_clutter, interference]
    
    for i in range(4):
        ax = axes[i]
        # Dùng abs() và colormap jet cho radar heatmap giống ảnh mẫu bạn đã ưng ý
        im = ax.pcolormesh(np.abs(data[i]), cmap='jet')
        ax.set_title(titles[i], fontsize=14, fontweight='bold')
        ax.set_xlabel('Fast time (Range bin)')
        ax.set_ylabel('Slow-time (Frames)')
        fig.colorbar(im, ax=ax)
        
    plt.tight_layout()
    out_path = base_dir / "results" / "complex_noises.png"
    plt.savefig(out_path, dpi=200)
    print(f"Đã lưu ảnh trực quan hóa các loại nhiễu tại: {out_path}")

if __name__ == "__main__":
    main()
