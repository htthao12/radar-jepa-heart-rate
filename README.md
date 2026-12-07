# 🏥 Vital Radar - Đo Lường Dấu Hiệu Sinh Tồn Bằng Radar FMCW & AI

Hệ thống giám sát nhịp tim (Heart Rate - HR) và nhịp thở (Respiration Rate - RR) không tiếp xúc thời gian thực sử dụng sóng Radar FMCW kết hợp các mô hình mạng nơ-ron học sâu (Deep Learning 1D-CNN và Radar-JEPA).

---

## 📁 Cấu Trúc Thư Mục Dự Án (Project Structure)

Sau khi tái cấu trúc và chuẩn hóa mã nguồn, toàn bộ cây thư mục được sắp xếp khoa học theo chức năng:

```text
demo/
├── .vscode/                     # Cấu hình môi trường IDE (Python Interpreter, encoding)
│   └── settings.json
├── archive/                     # Mã nguồn thử nghiệm cũ, script lưu trữ lịch sử
│   ├── colab_training_code_only.zip
│   ├── data_processor.py        # Module xử lý dữ liệu phiên bản cũ
│   └── tmp.py                   # Script thử nghiệm ban đầu
├── data/                        # Dữ liệu đo Radar và Ground Truth y tế
│   ├── raw/
│   │   ├── train/               # Tập huấn luyện (Radar + Results CSV)
│   │   └── valid/               # Tập kiểm thử xác thực (Radar + Results CSV)
│   └── sample/                  # Mẫu dữ liệu lâm sàng dùng cho Demo trực quan
│       ├── LeMinhHuy_20201005-134015_Radar.csv
│       └── LeMinhHuy_20201005-134015_Results.csv
├── docs/                        # Tài liệu nghiên cứu, báo cáo học thuật
│   ├── code_pdfs/               # Tài liệu mã nguồn định dạng PDF
│   ├── papers/                  # Bài báo khoa học quốc tế & bài nghiên cứu
│   │   ├── dinh_luong_bat_dinh_kep_radar.pdf
│   │   └── manuscript.pdf
│   ├── presentations/           # Slide thuyết trình hội thảo (RIVF)
│   │   └── 22.August29th-RIVF.pptx
│   └── reports/                 # Các báo cáo tiến độ, phân tích kỹ thuật (.md, .docx)
│       ├── BaoCao_BoSung_CacLoaiNhieu_Radar.md
│       ├── BaoCao_TrinhBay_Radar_JEPA.md
│       ├── Bao_cao_Radar-JEPA_Aug2026.docx
│       └── PhanTich_5_MoHinh_CNN_Baseline.md
├── notebooks/                   # Jupyter Notebook phân tích và trực quan hóa
│   └── tmp.ipynb
├── results/                     # Kết quả huấn luyện, biểu đồ và trọng số mô hình
│   ├── noise_simulation/        # Mô phỏng các loại nhiễu vật lý (Thermal, Clutter, Position)
│   ├── bang_so_sanh_cnn.csv     # Bảng số liệu đối sánh 5 cấu hình CNN
│   ├── best_cnn_config4.pth     # Checkpoint trọng số mô hình tốt nhất (CNN_Config4)
│   └── complex_noises.png       # Biểu đồ mô phỏng nhiễu phức tạp
├── scripts/                     # Các script tiện ích và trực quan hóa dữ liệu
│   ├── visualize_all_noise.py   # Trực quan hóa dữ liệu sinh tồn và mô phỏng nhiễu
│   ├── visualize_complex_noises.py # Vẽ các dạng nhiễu RBM, quạt máy, xung sóng
│   └── visualize_full_radar.py  # Vẽ ảnh phổ Radar toàn khung (Full-frame)
├── src/                         # Mã nguồn lõi (Core AI & Signal Processing Pipeline)
│   ├── __init__.py
│   ├── add_noise.py             # Các mô hình toán học bơm nhiễu vật lý (Thermal, Clutter, Multipath,...)
│   ├── dataset.py               # PyTorch Dataset loader, tiền xử lý EMA, BPF và lọc động
│   └── models.py                # Kiến trúc mạng CNN (Config 1-5) và Radar-JEPA
├── demo_monitor.py              # Chương trình giám sát Monitor phòng mổ thời gian thực
├── train.py                     # Script huấn luyện và đánh giá đối sánh mô hình
└── README.md                    # Hướng dẫn sử dụng và tài liệu tổng quan
```

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Chương Trình

### 1. Kích hoạt môi trường (Environment Setup)
Đảm bảo đã kích hoạt môi trường Python (Python 3.10+ hoặc Conda):
```bash
conda activate base
```

Các thư viện chính được sử dụng: `torch`, `torchvision`, `numpy`, `scipy`, `pandas`, `matplotlib`, `tqdm`.

---

### 2. Chạy Demo Giám Sát Thời Gian Thực (Clinical Real-Time Monitor)
Khởi động giao diện màn hình Monitor phòng mổ / ICU với chế độ hoạt họa thời gian thực:
```bash
python demo_monitor.py
```

#### Tính năng trên giao diện:
- **Đồ thị 1 (Radar Heatmap):** Bản đồ nhiệt thời gian thực hiển thị phản xạ sóng qua các Range Bins cùng **vạch khóa tự động (Target Chest Lock)** định vị lồng ngực bệnh nhân.
- **Đồ thị 2 (Chest Waveform):** Dạng sóng co bóp lồng ngực sau khi qua bộ lọc khử nền tĩnh EMA ($\alpha=0.99$) và lọc dải thông BPF ($0.1 - 3.0\text{ Hz}$).
- **Đồ thị 3 (Spectrum Analysis):** Phân tích phổ FFT/CZT thể hiện trực quan:
  - Dải nhịp thở Respiration Band: $0.15 - 0.5\text{ Hz}$ ($9 - 30\text{ RPM}$).
  - Dải nhịp tim Heartbeat Band: $0.8 - 2.0\text{ Hz}$ ($48 - 120\text{ BPM}$).
- **Bảng HUD chỉ số sinh tồn:**
  - **AI Heart Rate:** Nhịp tim dự đoán từ mô hình học sâu `CNN_Config4` hoặc ước lượng phổ CZT/FFT.
  - **Ref PPG:** Nhịp tim tham chiếu chuẩn từ cảm biến kẹp tay y tế (Ground Truth).
  - **Sai số tức thời $|\Delta|$:** Tự động đổi màu:
    - 🟢 **Xanh lá:** Sai số $< 3\text{ BPM}$ (Rất chính xác).
    - 🟡 **Vàng:** Sai số $< 8\text{ BPM}$ (Chấp nhận được).
    - 🔴 **Đỏ:** Sai số $\ge 8\text{ BPM}$ (Cảnh báo).
  - **Respiration Rate:** Nhịp thở ước tính (lần/phút).

#### Phím tắt & Nút bấm Stress-test độ bền vững:
| Phím | Nút bấm | Mô tả thử nghiệm |
|:---:|:---|:---|
| **`[1]`** | `[1] Clean` | Trở về tín hiệu radar sạch nguyên bản |
| **`[2]`** | `[2] RBM (Motion)` | Bơm nhiễu cử động cơ thể (người ho, rung lắc), đường sóng chuyển màu đỏ rực |
| **`[3]`** | `[3] Fan (2.5Hz)` | Bơm nhiễu động quạt máy quay ở tần số $2.5\text{ Hz}$ |
| **`[4]`** | `[4] Thermal` | Bơm nhiễu nhiệt mạch thu với mức $\text{SNR} = 10\text{ dB}$ |
| **`[Space]`**| `[Space] Pause` | Tạm dừng hoặc tiếp tục luồng truyền dữ liệu |
| **`[Q]`** | `[Q] Quit` | Thoát ứng dụng |

---

### 3. Huấn Luyện & Đánh Giá Mô Hình (Training)

#### A. Huấn luyện đối sánh 5 cấu hình CNN Baseline
Chạy thử nghiệm đối sánh cả 5 cấu hình mạng CNN trên tập `data/raw/train` và kiểm thử độ bền vững với nhiễu trên tập `data/raw/valid`:
```bash
python train.py --model compare --epochs 50
```
- Các checkpoint tốt nhất của từng mô hình được tự động lưu vào `results/best_cnn_config{1-5}.pth`.
- Bảng tổng hợp đối sánh các chỉ số RMSE, MAE, Std, Percentage Error được lưu vào `results/bang_so_sanh_cnn.csv`.

#### B. Huấn luyện mô hình tốt nhất (`CNN_Config4`)
Huấn luyện riêng cấu hình tối ưu `CNN_Config4` (3 Blocks tích chập, 32 filters khởi đầu) và lưu checkpoint tự động:
```bash
python train.py --model cnn --epochs 20
```
- Checkpoint được lưu tại: `results/best_cnn_config4.pth`.
- Ngay sau khi hoàn thành huấn luyện, `demo_monitor.py` sẽ tự động nhận diện và sử dụng trọng số mới này cho AI Heart Rate.

---

### 4. Chạy Các Script Trực Quan Hóa (Visualization Scripts)

Các script tiện ích đã được gom gọn gàng trong thư mục `scripts/`:

```bash
# 1. Vẽ dữ liệu nhịp tim tham chiếu PPG và trực quan hóa các loại nhiễu
python scripts/visualize_all_noise.py

# 2. Vẽ đối sánh 4 loại nhiễu phức tạp (Sạch, RBM, Quạt máy, Giao thoa RF)
python scripts/visualize_complex_noises.py

# 3. Vẽ toàn bộ ma trận dữ liệu Radar Full-Frame (Fast-time vs Slow-time)
python scripts/visualize_full_radar.py
```
Toàn bộ ảnh kết quả được xuất tự động vào thư mục `results/`.

