import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Ensure UTF-8 encoding for stdout
sys.stdout.reconfigure(encoding='utf-8')

base_dir = Path(__file__).resolve().parent.parent
TRAIN_DIR = base_dir / "data" / "raw" / "train"

def main():
    radar_files = list(TRAIN_DIR.rglob("*_Radar.csv"))
    if not radar_files:
        print("Không tìm thấy file csv nào trong thư mục raw/train.")
        return
    
    # Lấy file đầu tiên để vẽ minh họa
    radar_path = radar_files[0]
    print(f"Đang đọc dữ liệu từ file: {radar_path.name}...")
    
    df = pd.read_csv(radar_path, header=None)
    # Lấy trị tuyệt đối để có nền dark blue với colormap jet
    radar_full = np.abs(df.to_numpy()[:, 1:].astype(np.float32))
    
    T, R = radar_full.shape
    print(f"Kích thước dữ liệu gốc (Full radar shape): {radar_full.shape}")
    
    # Tạo figure
    plt.figure(figsize=(10, 6))
    
    # Vẽ ảnh full frame
    # pcolormesh vẽ với trục X là số cột (Range bin), trục Y là số hàng (Time)
    a = plt.pcolormesh(radar_full, cmap='jet')
    
    plt.colorbar(a)
    plt.xlabel('Fast time (Range bin)', fontsize=12)
    plt.ylabel('Slow-time', fontsize=12)
    plt.title(f"Full Frame Radar Data ({T}, {R})", fontsize=14)
    
    # Lưu ảnh
    out_path = base_dir / "results" / "full_frame_radar_darkblue.png"
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"Đã lưu ảnh minh họa thành công tại: {out_path}")

if __name__ == "__main__":
    main()
