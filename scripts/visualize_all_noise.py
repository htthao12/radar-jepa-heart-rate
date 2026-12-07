import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path

# Thêm thư mục gốc vào sys.path để import src
base_dir = Path(__file__).resolve().parent.parent
sys.path.append(str(base_dir))
from src.add_noise import add_thermal_noise, add_static_clutter, add_multipath_noise

def load_data(radar_path, results_path):
    print("Loading data...")
    # Load radar
    radar_df = pd.read_csv(radar_path, header=None)
    radar = radar_df.to_numpy()[:, 1:].astype(np.float32) # Bỏ cột thời gian
    
    # Load vital (results)
    results_df = pd.read_csv(results_path, header=None)
    results = results_df.to_numpy().astype(np.float32)
    
    return radar, results

# --- CÁC NHIỄU MỚI (TÌM HIỂU THÊM) ---

def add_random_body_movement(radar_matrix, movement_duration=30, amplitude_multiplier=4.0):
    """
    RBM (Random Body Movement): Nhiễu do người dùng cử động thân mình ngẫu nhiên.
    Tạo ra một vệt sáng chói trên nhiều range bins trong một khoảng thời gian ngắn.
    """
    noisy = np.copy(radar_matrix)
    t_len, r_len = noisy.shape
    
    if t_len <= movement_duration:
        return noisy
        
    start_t = np.random.randint(0, t_len - movement_duration)
    # Khuếch đại mạnh tín hiệu trong khoảng thời gian cử động
    noisy[start_t:start_t+movement_duration, :] *= amplitude_multiplier
    return noisy

def add_dynamic_clutter(radar_matrix, bin_idx=80, frequency=2.5, fs=44.9, amplitude_ratio=0.8):
    """
    Dynamic Clutter: Nhiễu động từ môi trường (ví dụ quạt máy đang quay).
    Tạo ra dải tín hiệu dao động hình sin tuần hoàn tại một khoảng cách cố định.
    """
    noisy = np.copy(radar_matrix)
    t_len = noisy.shape[0]
    t = np.arange(t_len) / fs
    target_amp = np.max(radar_matrix)
    
    # Tạo dao động hình sin
    dynamic_signal = target_amp * amplitude_ratio * np.sin(2 * np.pi * frequency * t)
    
    # Chèn vào một bin nhất định (đại diện cho vị trí quạt)
    noisy[:, bin_idx] += np.abs(dynamic_signal) # Lấy abs để thể hiện năng lượng phản xạ
    return noisy

def main():
    radar_file = base_dir / 'data' / 'sample' / 'LeMinhHuy_20201005-134015_Radar.csv'
    results_file = base_dir / 'data' / 'sample' / 'LeMinhHuy_20201005-134015_Results.csv'
    output_path = base_dir / 'results' / 'data_vital.png'
    
    if not radar_file.exists() or not results_file.exists():
        print("Lỗi: Không tìm thấy file dữ liệu mẫu trong data/sample/")
        return
        
    radar, results = load_data(str(radar_file), str(results_file))
    
    # Để hiển thị đẹp, ta cắt một đoạn 500 frame (khoảng hơn 10 giây) và 200 range bins
    T_SHOW = 500
    R_SHOW = 200
    
    radar_show = radar[:T_SHOW, :R_SHOW]
    vital_time = results[:T_SHOW, 0]
    vital_hr = results[:T_SHOW, 1] # Cột 1 là Heart Rate
    
    # --- Vẽ đồ thị Vital Data ---
    print("Đang vẽ đồ thị Vital Data...")
    plt.figure(figsize=(12, 5))
    plt.plot(vital_time, vital_hr, color='red', linewidth=2)
    plt.title("Ground Truth Vital Data (Heart Rate) over Time", fontsize=16, fontweight='bold')
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Heart Rate (BPM)", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    
    # Lưu ảnh
    plt.savefig(output_path, dpi=300)
    print(f"Đã lưu ảnh Vital Data tại: {output_path}")

if __name__ == "__main__":
    main()
