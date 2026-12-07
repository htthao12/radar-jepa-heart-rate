# HỒ SƠ TỔNG HỢP TOÀN DIỆN DỰ ÁN (TÀI LIỆU BÀN GIAO CHO TÁC VỤ VIẾT BÁO CÁO)

**Tên đề tài đăng ký:** ƯỚC LƯỢNG NHỊP TIM KHÔNG TIẾP XÚC BẰNG UWB RADAR TRONG ĐIỀU KIỆN NHIỄU  
**Sinh viên thực hiện:** Hoàng Thị Thảo (Mã SV: 22011077, Lớp: K16-AI&RB)  
**Giảng viên hướng dẫn:** Ph.D. Lê Minh Huy (Khoa Điện – Điện tử, Trường Đại học Phenikaa)  
**Mục đích tài liệu:** Tổng hợp toàn bộ cấu trúc cây thư mục, dữ liệu, nguyên lý xử lý tín hiệu, mô hình nhiễu, quy trình huấn luyện – đánh giá, diễn tiến cải tiến kết quả (từ báo cáo giữa kỳ đến bản hoàn thiện mới nhất) và các điểm cần lưu ý để tác nhân viết báo cáo nắm trọn bối cảnh, viết chuẩn xác mà không cần đọc mã nguồn.

---

## PHẦN 1. BỐI CẢNH KHOA HỌC, MỤC TIÊU VÀ PHẠM VI ĐỀ TÀI

### 1.1. Bài toán nghiên cứu và thách thức vật lý
Đề tài giải quyết bài toán theo dõi nhịp tim không tiếp xúc bằng công nghệ **Radar xung siêu băng rộng (IR-UWB)** đơn kênh (1 ăng-ten phát, 1 ăng-ten thu), sử dụng dữ liệu đo từ thiết bị **UMAIN C300** (tần số trung tâm 4,60 GHz, bước sóng 65,2 mm, băng thông 550 MHz, khoảng cách giữa hai ô cự ly là 1,44 cm/bin, công suất phát chuẩn -41,3 dBm/MHz, tốc độ khung hình 44,9 Hz với 659 ô cự ly).

Ba khó khăn vật lý cốt lõi của bài toán gồm:
1. **Nghịch lý biên độ giữa hô hấp và tim:** Chuyển động thành ngực do hít thở đạt biên độ 1 đến 12 mm (dải tần 0,1–0,5 Hz), lớn gấp 10 đến 100 lần vi dao động do tim đập là 0,1 đến 0,5 mm (dải tần 0,8–2,0 Hz). Qua điều biến pha phi tuyến, phổ radar xuất hiện hàng loạt họa âm bậc cao của hô hấp (bậc 2, 3, 4) đè thẳng lên vùng tần số nhịp tim, khiến phương pháp tìm đỉnh phổ truyền thống rất dễ nhận nhầm họa âm thở thành nhịp tim.
2. **Rò rỉ nhiễu nền tĩnh (Clutter-Leakage) và điểm triệt tiêu pha (Null-point):** Phản xạ tĩnh từ tường, bàn ghế có công suất lớn hơn chuyển động ngực nhiều lần. Theo nghiên cứu của phòng thí nghiệm ICSLab tại Phenikaa, tỷ số biên độ nền tĩnh trên căn bậc hai công suất chuyển động ngực của radar UMAIN có trung vị là 6,8 (cao gấp 3,4 lần radar Novelda), với tỷ số tín hiệu trên nhiễu (SNR) tự nhiên quanh ngực chỉ khoảng 7–12 dB. Ngoài ra, radar đơn kênh có thể rơi vào điểm triệt tiêu pha tại một số vị trí đặt cố định, làm suy giảm tần số cơ bản của tim và dồn năng lượng sang họa âm bậc hai.
3. **Đánh giá trên người hoàn toàn mới (Subject-Disjoint) trong điều kiện có nhiễu:** Hệ thống phải tổng quát hóa sang bệnh nhân chưa từng xuất hiện trong tập huấn luyện, đồng thời duy trì độ ổn định khi có nhiễu nhiệt mạch thu, nhiễu nền tĩnh và phản xạ đa đường. Tiêu chuẩn đối chiếu lâm sàng tham khảo theo chuẩn ANSI/AAMI EC13:2002 yêu cầu sai số nhịp tim trong ngưỡng ±5 nhịp/phút (BPM) hoặc ±10%.

### 1.2. Phạm vi chốt cho báo cáo cuối kỳ
* **Hướng đi chính thống:** Đi theo nhánh đơn cảm biến IR-UWB UMAIN 44,9 Hz trong tài liệu thuyết trình hội thảo RIVF (tháng 8/2026), khác với hướng đa cảm biến kết hợp Camera + FMCW + 2 UWB Radar của bài báo IEEE TIM 2026 (dùng cùng phòng thí nghiệm).
* **Nhánh mô hình đối chứng có giám sát (5 CNN gốc):** Giữ nguyên **5 cấu hình mạng tích chập một chiều (1D-CNN)** ban đầu (Cấu hình 1 đến Cấu hình 5), không thêm kiến trúc CNN ngoài luồng. Độ chính xác được nâng cao nhờ chuẩn hóa nhãn tham chiếu, sửa lỗi mô phỏng nhiễu, trích xuất 50 kênh phổ–hòa tần số và làm trơn nhân quả chuỗi dự đoán.
* **Nhánh mô hình tự giám sát mục tiêu (Radar-JEPA):** **Đã cài đặt hoàn chỉnh và huấn luyện thực nghiệm xong** lớp mạng Radar-JEPA (Context Encoder, Target Encoder cập nhật EMA, Predictor dự đoán vùng che khối 25%, đầu đọc dự đoán nhịp tim qua 2 pha Linear Probe + Fine-tune), lưu trọng số tại `results/radar_jepa.pth` và bảng kết quả tại `results/radar_jepa_results.csv`, đạt kết quả vượt trội cả 5 mô hình CNN.

---

## PHẦN 2. GIẢI MÃ TOÀN BỘ CÂY THƯ MỤC DỰ ÁN

Thư mục gốc của dự án được tổ chức thành 9 phân khu chức năng rõ ràng. Bảng dưới đây mô tả vai trò và trạng thái thực tế của từng thư mục và tệp quan trọng:

| Thành phần trong cây thư mục | Tệp / Thư mục con tiêu biểu | Vai trò thực tế và trạng thái hiện tại |
| :--- | :--- | :--- |
| **Mã nguồn lõi (thư mục `src`)** | Tệp khởi tạo gói, tệp mô phỏng nhiễu (`add_noise`), tệp nạp dữ liệu và tiền xử lý (`dataset`), tệp định nghĩa mô hình (`models`) | Chứa toàn bộ đường ống xử lý hiện hành: 4 hàm tạo suy giảm tín hiệu vật lý, bộ nạp dữ liệu có lưu đệm đĩa tự động, bộ trích xuất 50 kênh phổ–hòa tần số, hàm chuẩn hóa nhãn bằng biến đổi Chirp Z-Transform, 5 lớp mạng 1D-CNN gốc và lớp **RadarJEPA** hoàn chỉnh. |
| **Kịch bản điều phối chính (thư mục gốc)** | Tệp huấn luyện (`train`), tệp giám sát trực quan (`demo_monitor`), tệp hướng dẫn (`README`) | Tệp huấn luyện hỗ trợ huấn luyện đối sánh 5 cấu hình CNN, huấn luyện riêng cấu hình 5 và huấn luyện 2 giai đoạn Radar-JEPA. Tệp giám sát xây dựng giao diện y tế thời gian thực 25 khung hình/giây đã đồng bộ trích xuất 50 kênh phổ trên cửa sổ ngữ cảnh 450 khung khớp với trọng số mới. |
| **Gói chạy Google Colab (`Train ggColab`)** | Sổ tay Colab (`train_on_colab`) và gói mã nguồn nén (`colab_training_code`, khoảng 16,5 KB) | Phiên bản đóng gói sạch mã nguồn lõi mới nhất (bao gồm cả Radar-JEPA) để tải trực tiếp lên Colab, tự động tải dữ liệu từ Google Drive, huấn luyện đối sánh 5 CNN và Radar-JEPA trên GPU T4. |
| **Dữ liệu đo đạc (`data`)** | Tập huấn luyện (`raw/train` gồm 4 thư mục ngày đo), tập xác thực (`raw/valid` gồm 1 thư mục ngày đo), dữ liệu mẫu (`sample`), gói dữ liệu nén gốc (`raw.zip`) và các tệp đệm `.npz` | Chứa 55 cặp tệp đo đồng bộ Radar–PPG (43 cặp train từ 15 người, 12 cặp valid từ 4 người mới) cùng 1 cặp mẫu của bệnh nhân Lê Minh Huy dùng cho demo. |
| **Kết quả hiện hành (`results`)** | Bảng so sánh 5 CNN (`bang_so_sanh_cnn.csv`), kết quả JEPA (`radar_jepa_results.csv`), 5 trọng số CNN (`best_cnn_config1..5.pth`), trọng số JEPA (`radar_jepa.pth`), ảnh mô phỏng nhiễu (`noise_simulation`) | Chứa **bộ kết quả mới nhất** của cả 5 mô hình CNN (`6,50–7,18 MAE`) và **Radar-JEPA** (`6,36 MAE`), cùng ảnh minh họa các dạng nhiễu. |
| **Lưu trữ báo cáo giữa kỳ (`results/report`)** | Báo cáo PDF 36 trang (`22011077_HoangThiThao_BC_DALN.pdf`), 2 bản Word, 1 mẫu Word ĐALN, 15 hình vẽ (`figures`), 3 tệp số liệu JSON (`cnn_results`, `curves`, `robustness`, `stats`), 5 trọng số cũ (`best_config1..5`) và các mảng dự đoán `.npy` | Phản ánh **mốc giữa kỳ trước khi sửa lỗi thuật toán**, khi 5 mô hình CNN trên chuỗi thời gian thô đạt MAE 10,61–13,30 BPM và có bộ kiểm thử chi tiết 17 kịch bản nhiễu. **Rất quan trọng:** Người viết báo cáo cần phân biệt rạch ròi số liệu mốc giữa kỳ (nằm ở đây) với số liệu cải tiến sau sửa lỗi (nằm ở `results/`). |
| **Công cụ trực quan (`scripts`)** | 3 kịch bản vẽ biểu đồ (`visualize_all_noise`, `visualize_complex_noises`, `visualize_full_radar`) | Dùng để xuất các biểu đồ dữ liệu PPG, ma trận radar toàn khung, chuỗi ảnh mô phỏng nhiễu nhiệt/clutter/bất định vị trí và 3 loại nhiễu phức tạp (cử động cơ thể, quạt máy, giao thoa vô tuyến) vào thư mục kết quả. |
| **Tài liệu tham khảo & phân tích (`docs`)** | 3 bài báo khoa học (`papers`), slide hội thảo (`presentations/22.August29th-RIVF.pptx`), hồ sơ tổng hợp mới nhất và mẫu ĐALN (`reports`), bản in PDF mã nguồn (`code_pdfs`) | Cung cấp đầy đủ cơ sở lý thuyết, sơ đồ quy trình gốc của nhóm nghiên cứu, mẫu trình bày của trường và tài liệu tổng hợp cập nhật nhất (các bản nháp phân tích cũ trước khi sửa code đã được dọn bỏ). |
| **Mã nguồn cũ & nháp (`archive`, `notebooks`, `.vscode`)** | Bản xử lý cũ (`data_processor`), script thử nghiệm (`tmp`), gói zip cũ, sổ tay phân tích (`tmp.ipynb`), cấu hình IDE | Lưu trữ các phiên bản thử nghiệm ban đầu (lúc cửa sổ dài 150 khung, tần số 44,5 Hz, hằng số EMA 0,1), được tách riêng để không lẫn với mã nguồn chính. |

---

## PHẦN 3. PHÂN TÍCH DỮ LIỆU THỰC NGHIỆM VÀ CÁC PHÁT HIỆN GỐC RỄ

Bộ dữ liệu thực nghiệm được chia theo giao thức **tách biệt hoàn toàn đối tượng đo (Subject-Disjoint)** dựa trên ngày thu thập trong tháng 10/2020:

* **Tập huấn luyện:** 43 bản ghi từ 15 người (thu vào các ngày 04, 09, 14 và 15/10/2020), tổng cộng 342.358 khung hình (khoảng 127,1 phút). Với cửa sổ trượt độ dài 450 khung (khoảng 10,0 giây) và bước nhảy 50 khung (khoảng 1,11 giây, chồng lấp 88,9%), thu được **6.493 cửa sổ mẫu**.
* **Tập xác thực / kiểm thử:** 12 bản ghi từ 4 người hoàn toàn mới (thu ngày 10/10/2020), tổng cộng 96.132 khung hình (khoảng 35,7 phút), tương ứng **1.824 cửa sổ mẫu**.

Qua kiểm chứng định lượng trực tiếp trên toàn bộ 55 tệp CSV (ghi nhận trong tệp thống kê `stats.json`), dự án phát hiện **5 đặc tính vật lý – dữ liệu mang tính quyết định**:

1. **Dữ liệu radar thô mang tính lưỡng cực, không phải tín hiệu dương:** Tệp radar có 660 cột (cột đầu là chỉ số thời gian, 659 cột sau là biên độ theo cự ly từ khoảng 0 đến 9,5 mét). Điện áp RF thô dao động quanh giá trị 0 (trên tệp mẫu từ -0,608 đến +0,539), trong đó khoảng **56,0% đến 64,2% mẫu mang dấu âm**. Mọi phép cắt ngưỡng âm về 0 đều gây biến dạng chỉnh lưu bán kỳ phi vật lý.
2. **Ý nghĩa thực sự của tệp tham chiếu và sai số nhãn thiết bị:** Tệp kết quả gồm 9 cột. Phân tích phổ cho thấy **cột đầu tiên chính là dạng sóng PPG thô** thu từ cảm biến quang (mang đúng tần số nhịp tim thực), **cột thứ hai là chỉ số nhịp tim BPM do phần mềm thiết bị tính sẵn**, và cột thứ ba là tín hiệu hô hấp. Do lỏng cảm biến kẹp ngón tay khi đo, cột thứ hai chứa nhiều gai lỗi đột ngột từ 34 BPM nhảy vọt lên 250 BPM. Trên tập xác thực, độ lệch trung bình giữa nhãn tính sẵn của thiết bị và nhịp tim chuẩn trích xuất bằng biến đổi phổ mịn (CZT/FFT) từ sóng PPG cột đầu tiên lên tới **MAE = 3,47 BPM** (có **8,33%** số cửa sổ lệch trên 10 BPM; ở tập huấn luyện độ lệch này là **2,70 BPM**).
3. **Chênh lệch phân bố giữa hai tập dữ liệu (Domain Shift):** Nhịp tim trung bình chuẩn hóa trên 15 người huấn luyện là **74,66 BPM** (theo nhãn thiết bị là 75,07 ± 14,42 BPM), trong khi trên 4 người kiểm thử là **83,08 BPM** (theo nhãn thiết bị là 84,29 ± 10,13 BPM) — tức chênh lệch tới **+8,4 đến +9,2 BPM**. Chính vì vậy, ngay cả mô hình đoán mù theo trung bình tập huấn luyện (75,07 BPM) cũng cho **MAE = 10,43 BPM** và **RMSE = 13,70 BPM** trên tập xác thực.
4. **Hô hấp chiếm áp đảo năng lượng trong dải lọc rộng:** Sau khi lọc dải thông rộng 0,01–5,0 Hz ở phiên bản cũ, năng lượng thuộc băng nhịp thở (0,1–0,5 Hz) chiếm tới **62,2%** (tập train) và **72,0%** (tập valid), trong khi năng lượng băng nhịp tim chỉ chiếm khoảng **6,2%** (0,0619–0,0624). Hệ quả là chuẩn hóa Z-score toàn cục làm biên độ sóng tim bị nén quá nhỏ dưới sóng thở.
5. **Lệch vùng định vị lồng ngực (Boundary Clipping):** Đa số đối tượng ngồi gần radar nên ô cự ly có phương sai chuyển động cực đại (vị trí lồng ngực) có trung vị nằm ở **bin 24**. Có tới **63,1%** số cửa sổ train và **62,0%** số cửa sổ valid có đỉnh phương sai nhỏ hơn bin 25, khiến thao tác cắt đối xứng 50 bin bị kẹp cứng vào biên đầu `[0, 50)`, làm vị trí kênh không gian của thành ngực xô lệch giữa các người đo khác nhau.

---

## PHẦN 4. QUY TRÌNH XỬ LÝ TÍN HIỆU, MÔ HÌNH NHIỄU VÀ KIẾN TRÚC ĐÃ TRIỂN KHAI

Để giải quyết triệt để các nút thắt trên mà **vẫn giữ nguyên hoàn toàn 5 kiến trúc 1D-CNN ban đầu**, hệ thống hiện hành triển khai đường ống xử lý gồm 6 giai đoạn liên tiếp:

### Bước 1: Đọc dữ liệu tối ưu và tạo nhãn chuẩn hóa
* Hệ thống chỉ nạp tối đa **225 ô cự ly đầu tiên** từ tệp radar (vì vùng tìm kiếm lồng ngực chỉ nằm trong 200 bin đầu cộng 25 bin biên phải) và 2 cột đầu từ tệp kết quả ở định dạng số thực 32-bit, giúp giảm hơn 3 lần thời gian đọc đĩa và bộ nhớ so với đọc toàn bộ 659 bin.
* Thay vì dùng cột nhịp tim có sẵn bị gai, nhãn chuẩn của mỗi cửa sổ 450 khung được tính trực tiếp từ **sóng PPG thô ở cột 0**: khử thành phần một chiều, nhân cửa sổ Hanning, thực hiện biến đổi phổ phân giải cao 2048 điểm và lấy tần số đỉnh trong băng sinh lý **0,70–2,25 Hz** (tương ứng **42–135 BPM**). Chỉ khi cột PPG bị phẳng bất thường mới dự phòng bằng trung vị cột 1.

### Bước 2: Bơm nhiễu có kiểm soát theo quy tắc "Test only – No train"
* **Nguyên tắc đánh giá:** Toàn bộ **6.493 cửa sổ huấn luyện** được giữ nguyên **tín hiệu sạch (xác suất bơm nhiễu bằng 0)** để mạng học biểu diễn sinh lý thuần túy. Nhiễu chỉ được tiêm vào **100% các cửa sổ xác thực** (xác suất bằng 1,0) ở pha kiểm thử. Mỗi cửa sổ thứ tự `idx` sử dụng hạt giống ngẫu nhiên khóa cứng theo đúng chỉ số `idx`, chọn ngẫu nhiên đều **1 trong 3 nguồn suy giảm vật lý chuẩn** sau:
  1. **Nhiễu nhiệt mạch thu (Thermal AWGN):** Cộng nhiễu trắng Gauss với công suất tính theo tỷ số tín hiệu trên nhiễu **SNR chọn ngẫu nhiên đều trong đoạn từ 0 dB đến 30 dB**. Ở phiên bản mới đã bỏ phép cắt bỏ giá trị âm, giữ nguyên tính lưỡng cực của sóng RF.
  2. **Nhiễu vật cản tĩnh (Static Clutter):** Ước lượng biên độ mục tiêu theo giá trị tuyệt đối cực đại, chọn ngẫu nhiên từ **1 đến 4 vật tán xạ** đặt tại các ô cự ly từ bin 50 đến bin 149, cộng thêm thành phần tĩnh có cường độ ngẫu nhiên đều trong đoạn từ **-40 dB đến 0 dB** so với đỉnh mục tiêu.
  3. **Phản xạ đa đường (Multipath):** Tạo bản sao dịch chuyển trễ dọc trục cự ly từ **5 đến 19 ô cự ly** (tương đương độ trễ khoảng 7 đến 27 cm) với hệ số suy hao ngẫu nhiên đều trong đoạn từ **-20 dB đến -5 dB**, rồi cộng chập vào tín hiệu gốc.
* **Các mô hình nhiễu mở rộng phục vụ minh họa & demo:** Ngoài 3 loại nhiễu đưa vào tập kiểm thử định lượng nêu trên, tệp mô phỏng nhiễu và các script trực quan hóa còn cài đặt đầy đủ **bất định vị trí** (dịch từng khung theo phân bố chuẩn dọc trục cự ly với độ lệch chuẩn 0,1 đến 2,0 bin) cùng **3 nhiễu động phức tạp** là cử động cơ thể ngẫu nhiên (RBM, khuếch đại biên độ 4–6 lần trong đoạn 25–40 khung), nhiễu quạt máy (dao động điều hòa 2,5–4,0 Hz tại bin cố định) và xung giao thoa vô tuyến (các vạch gai biên độ cao dọc trục thời gian).

### Bước 3: Khử nền tĩnh (EMA) và Khoanh vùng lồng ngực (ROI)
* Tín hiệu radar đi qua bộ lọc chỉ thị mục tiêu chuyển động dạng **trung bình động hàm mũ (EMA)** đệ quy bậc một với hệ số suy giảm **0,99** (hằng số thời gian khoảng 2,2 giây ở 44,9 Hz). Trạng thái đầu bộ lọc được khởi tạo đúng bằng khung hình đầu tiên của cửa sổ để triệt tiêu xung quá độ khởi động.
* Để định vị người, hệ thống tính phương sai dọc theo trục thời gian chậm trên **200 bin cự ly đầu tiên**, xác định bin có chuyển động mạnh nhất rồi cắt một lát cắt rộng **50 bin** xung quanh đỉnh đó (kẹp biên an toàn nếu đỉnh nằm gần 0 hoặc gần cuối). Với tập huấn luyện sạch, EMA và bước lọc băng thông tiếp theo được chạy một lần trên toàn bộ bản ghi trước khi cắt cửa sổ; với tập xác thực có nhiễu, quy trình bơm nhiễu và tiền xử lý được tính một lần duy nhất khi khởi tạo và **lưu đệm ra tệp `.npz` trên đĩa**, giúp thời gian huấn luyện mỗi epoch trên GPU giảm từ 14,7 giây xuống còn chưa tới 0,3 giây.

### Bước 4: Lọc tách hai băng và trích xuất biểu diễn 50 kênh Phổ–Hòa tần số
Để khắc phục giới hạn trường tiếp nhận ngắn (khoảng 0,67 giây) của các mô hình 1D-CNN trên miền thời gian thô, tín hiệu 50 bin quanh ngực được lọc bằng **bộ lọc Butterworth bậc 4 không dịch pha** thành hai luồng: luồng dải rộng **0,05–5,0 Hz** (giữ lại tần số hô hấp cơ bản) và luồng chuyên biệt nhịp tim **0,70–2,35 Hz**.

Từ hai luồng này, hệ thống chọn ra **12 ô cự ly có phương sai dải tim cao nhất**, nhân cửa sổ Hanning và biến đổi phổ 2048 điểm để trích xuất đúng **69 điểm tần số** nằm trong vùng tim mạch từ **42,09 BPM đến 131,54 BPM** (bước phân giải 1,32 BPM). Tại mỗi điểm tần số, hệ thống xây dựng một **vector 50 kênh** đầu vào (khớp hoàn toàn kích thước 50 kênh vào của 5 CNN gốc), bao gồm:
* **12 kênh phổ công suất dải tim chuẩn hóa** của từng ô cự ly trong nhóm 12 ô mạnh nhất.
* **12 kênh phổ đạo hàm bậc một theo thời gian** của 12 ô đó (phép lấy sai phân khuếch đại biên độ thành phần tim tần số cao so với thành phần hô hấp tần số thấp).
* **9 kênh tổng hợp và nhận diện họa âm:** phổ trung bình tim, phổ trung bình đạo hàm, phổ thang logarit, phổ của ô mạnh nhất, phổ trung bình 3 ô mạnh nhất, cùng **4 kênh đối chiếu hài/hạ hài** tại các vị trí bằng một nửa, một phần ba, một phần tư và gấp đôi tần số đang xét (nhằm phân biệt đỉnh nhịp tim thật với họa âm bậc 2, 3, 4 của nhịp thở truyền từ luồng dải rộng).
* **17 kênh mã hóa tọa độ tần số:** 4 kênh tích có trọng số giữa cường độ phổ với tọa độ tần số chuẩn hóa, kết hợp với **13 dải cơ sở hàm xuyên tâm Gaussian (RBF)** rải đều từ 45 đến 125 BPM. Nhờ có 17 kênh định vị tần số này, tầng gộp trung bình toàn cục ở cuối mạng 1D-CNN vẫn đọc chính xác được vị trí đỉnh nhịp tim theo từng BPM mà không bị mất thông tin vị trí sau khi gộp.

### Bước 5: Năm kiến trúc 1D-CNN gốc và chiến lược huấn luyện
Toàn bộ 5 mô hình giữ nguyên cấu trúc tích chập một chiều (kích thước nhân lọc bằng 3, đệm bằng 1, theo sau bởi chuẩn hóa lô BatchNorm, hàm kích hoạt ReLU và gộp cực đại MaxPool giảm đôi chiều dài) trước khi đi qua gộp trung bình toàn cục và 1 lớp tuyến tính dự đoán trực tiếp giá trị BPM:

| Tên cấu hình | Số khối tích chập | Số lớp tích chập / khối | Tiến trình số kênh qua các khối | Số tham số huấn luyện |
| :--- | :---: | :---: | :--- | :---: |
| **Cấu hình 1** | 3 khối | 1 lớp | 50 → 16 → 32 → 64 | 10.481 |
| **Cấu hình 2** | 4 khối | 1 lớp | 50 → 16 → 32 → 64 → 128 | 35.505 |
| **Cấu hình 3** | 3 khối | 2 lớp | 50 → 16 → 32 → 64 | 26.945 |
| **Cấu hình 4** | 3 khối | 1 lớp | 50 → 32 → 64 → 128 | 36.321 |
| **Cấu hình 5** | 4 khối | 2 lớp | 50 → 16 → 32 → 64 → 128 | 101.505 |

**Cải tiến kỹ thuật trong quá trình huấn luyện và đánh giá:**
* **Khởi tạo độ lệch (bias) lớp đầu ra bằng nhịp tim trung bình tập huấn luyện:** Do hàm mất mát Smooth L1 có độ dốc giới hạn, việc khởi tạo bias mặc định quanh 0 khiến mạng mất hàng trăm bước chỉ để dịch đầu ra lên vùng 75 BPM. Gán sẵn bias khởi đầu bằng trung bình nhãn tập train giúp mạng tập trung ngay vào việc học sai khác tần số quanh mức nền.
* **Cấu hình tối ưu hóa:** Huấn luyện trong **30 epoch**, kích thước lô **128**, bộ tối ưu **AdamW** với tốc độ học khởi tạo **0,002**, suy giảm trọng số **0,02**, lịch giảm tốc độ học **CosineAnnealingLR** và hàm mất mát **Smooth L1 Loss (beta = 2,0)**.
* **Hậu xử lý làm trơn trung vị nhân quả (Causal Median Smoothing):** Trên luồng cửa sổ liên tiếp cách nhau khoảng 1,1 giây của cùng một bản ghi, giá trị nhịp tim dự đoán tại mỗi thời điểm được lấy trung vị trượt trên tối đa **7 cửa sổ gần nhất về phía quá khứ** (không nhìn trước dữ liệu tương lai), giúp loại bỏ các cú nhảy cóc tức thời khi có nhiễu.

### Bước 6: Kiến trúc tự giám sát Radar-JEPA và quy trình huấn luyện 2 giai đoạn
Nhằm khắc phục giới hạn của học có giám sát thuần túy và hiện thực hóa kiến trúc mục tiêu của đồ án, hệ thống hoàn thiện lớp **RadarJEPA** gồm **49.345 tham số suy luận** (133.891 tham số khi tiền huấn luyện) theo cấu trúc Joint-Embedding Predictive Architecture:
* **Bộ mã hóa ngữ cảnh (Context Encoder) và Bộ mã hóa mục tiêu (Target Encoder):** Cả hai dùng chung cấu trúc tích chập giãn nở đa tỷ lệ với 3 khối dư giãn nở (hệ số giãn nở lần lượt 1, 2 và 4 trên không gian ẩn 64 chiều) để bao phủ toàn bộ ngữ cảnh tần số tim mạch mà không làm mất biên độ đỉnh phổ. Target Encoder không lan truyền ngược mà được cập nhật chậm từ Context Encoder bằng trung bình động hàm mũ (EMA, hệ số suy giảm 0,99).
* **Mạng dự đoán (Predictor) và Che khối ngẫu nhiên:** Ở Giai đoạn 1 (tiền huấn luyện tự giám sát 6 epoch không dùng nhãn nhịp tim), 25% chuỗi đặc trưng liên tiếp bị che bởi một token mặt nạ học được; Predictor dùng 2 lớp tích chập 1D để dự đoán vector biểu diễn ẩn tại vùng bị che sao cho khớp với đầu ra của Target Encoder thông qua hàm mất mát Smooth L1, kèm thành phần điều chuẩn phương sai chống sụp đổ biểu diễn ("Informative without Collapsing").
* **Đọc biểu diễn ẩn và Tinh chỉnh 2 bước:** Ở Giai đoạn 2, mỗi vị trí tần số qua Context Encoder đi qua đầu đọc tuyến tính nhỏ để tạo phân bố xác suất Softmax trên lưới 69 điểm tần số BPM. Mạng được huấn luyện 4 epoch đầu theo kiểu Linear Probe (khóa cứng Context Encoder để bảo toàn biểu diễn tự giám sát), sau đó mở khóa tinh chỉnh toàn bộ ở tốc độ học thấp (0,0005 cho Encoder, 0,0015 cho đầu đọc) trong 10 epoch với hàm mất mát kết hợp KL-Divergence và Smooth L1.

---

## PHẦN 5. TỔNG HỢP KẾT QUẢ THỰC NGHIỆM: DIỄN TIẾN TỪ GIỮA KỲ ĐẾN HIỆN TẠI

### 5.1. Giai đoạn Báo cáo giữa kỳ (Tháng 11/2026 — Lưu tại `results/report/`)
Ở bản báo cáo giữa kỳ (36 trang), 5 mô hình 1D-CNN nhận đầu vào là **chuỗi thời gian thô (450 × 50)** trong dải thông 0,01–5,0 Hz, nhãn lấy từ cột 1 thiết bị, có lỗi cắt nửa âm ở nhiễu nhiệt, huấn luyện 30 epoch với kích thước lô 32, tốc độ học 0,001:
* **Kết quả mốc đối chứng:** Tìm đỉnh phổ FFT cổ điển (0,8–2,0 Hz) đạt **MAE = 23,23 BPM** (RMSE = 27,17 BPM) trên tập sạch vì nhận nhầm họa âm thở; Mốc đoán hằng số trung bình tập train (75,07 BPM) đạt **MAE = 10,43 BPM** (RMSE = 13,70 BPM).
* **Kết quả 5 CNN giữa kỳ:**
  * Cấu hình 1: MAE nhiễu **12,29** / MAE sạch **12,19** (RMSE 15,84)
  * Cấu hình 2: MAE nhiễu **12,73** / MAE sạch **13,30** (RMSE 15,62)
  * Cấu hình 3: MAE nhiễu **11,94** / MAE sạch **12,15** (RMSE 15,37)
  * Cấu hình 4: MAE nhiễu **12,94** / MAE sạch **13,26** (RMSE 16,22)
  * Cấu hình 5 (tốt nhất giai đoạn này, đạt đáy sớm ở epoch 2): MAE nhiễu **10,61** / MAE sạch **11,19** (RMSE 14,15)
* **Thử nghiệm tách riêng 17 kịch bản nhiễu trên Cấu hình 5 bản cũ:** Bất định vị trí làm sai số tăng vọt ngay ở mức nhỏ nhất 0,5 bin (lên **13,16 MAE** / **17,46 RMSE**); nhiễu tĩnh ở mức -40, -20 và 0 dB đều cho ra đúng **11,19 MAE** y hệt tín hiệu sạch vì bị bộ lọc EMA xóa sạch hằng số; toàn bộ 5 CNN lúc này **chưa vượt qua được mốc đoán trung bình 10,43 BPM**.

### 5.2. Giai đoạn Hoàn thiện hiện tại (Sau sửa lỗi, nâng cấp 5 CNN gốc & hoàn thành Radar-JEPA — Lưu tại `results/`)
Sau khi sửa toàn bộ các lỗi tiền xử lý, giữ nguyên đúng 5 cấu hình CNN gốc với đầu vào 50 kênh phổ–hòa tần số (chạy trên Google Colab GPU T4, kết quả lưu tại `results/bang_so_sanh_cnn.csv`) và huấn luyện hoàn chỉnh mô hình tự giám sát **Radar-JEPA** (`results/radar_jepa_results.csv`, đạt ngay **7,01 MAE** khi khóa cứng Encoder ở pha Linear Probe và giảm xuống **6,36 MAE** sau Fine-tune), bảng tổng kết toàn dự án trên tập xác thực có 100% mẫu bị bơm nhiễu (`val_noise = 1.0`, đánh giá tách biệt người dùng) như sau:

| Mô hình (Trên 100% tập test có nhiễu `val_noise = 1.0`) | RMSE (BPM) | MAE (BPM) | Độ lệch chuẩn Std (BPM) | Sai số phần trăm (%) | Mức cải thiện MAE so với giữa kỳ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Config 1:** 3 khối, 1 tích chập/khối, 16 filter | 8,46 | **6,74** | 5,12 | 8,14% | Giảm **5,55 BPM** (từ 12,29) |
| **Config 2:** 4 khối, 1 tích chập/khối, 16 filter | 8,26 | **6,50** | 5,09 | 7,90% | Giảm **6,23 BPM** (từ 12,73) |
| **Config 3:** 3 khối, 2 tích chập/khối, 16 filter | 8,53 | **6,73** | 5,25 | 8,06% | Giảm **5,21 BPM** (từ 11,94) |
| **Config 4:** 3 khối, 1 tích chập/khối, 32 filter | 8,23 | **6,60** | **4,92** | 7,99% | Giảm **6,34 BPM** (từ 12,94) |
| **Config 5:** 4 khối, 2 tích chập/khối, 16 filter | 9,06 | **7,18** | 5,53 | 8,90% | Giảm **3,43 BPM** (từ 10,61) |
| **Radar-JEPA (SSL + Fine-tune, 49.345 tham số suy luận)** | **8,13** *(Tốt nhất)* | **6,36** *(Tốt nhất)* | 5,07 | **7,44%** *(Tốt nhất)* | Vượt cả 5 CNN có giám sát (Raw MAE trước làm trơn: 7,18) |

*(Tham chiếu thêm kết quả kiểm chứng cục bộ của 5 CNN trên tập xác thực sạch không bơm nhiễu `val_noise = 0.0` trước đó: 5 cấu hình đạt MAE trong khoảng **5,48 đến 6,37 BPM**, với Cấu hình 5 đạt 5,48 BPM sau làm trơn và Cấu hình 3 đạt 5,96 BPM).*

### 5.3. Phân tích độ bền chi tiết trên từng loại nhiễu của toàn bộ 6 mô hình đã hoàn thành (`results/`)
Khi chạy kiểm tra lại cả 5 tệp trọng số CNN mới (`best_cnn_config1..5.pth`) và trọng số `radar_jepa.pth` trên từng nhóm mẫu theo 3 loại nhiễu trong tập xác thực (`1.824` cửa sổ):

| Cấu hình | MAE tổng (Nhiễu hỗn hợp) | Nhiễu nhiệt `0–30 dB` | *(SNR < 10 dB / SNR ≥ 10 dB)* | Nhiễu nền tĩnh `-40..0 dB` | Nhiễu đa đường `-20..-5 dB` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Config 1** | 6,74 | 6,69 | 6,61 / 6,73 | 6,86 | 6,65 |
| **Config 2** | 6,50 | 6,83 | 6,88 / 6,80 | 6,41 | 6,28 |
| **Config 3** | 6,73 | 7,07 | 7,28 / 6,96 | 6,57 | 6,54 |
| **Config 4** | 6,60 | **6,63** | **6,63 / 6,63** | 6,65 | 6,50 |
| **Config 5** | 7,18 | 7,25 | 7,14 / 7,31 | 7,09 | 7,20 |
| **Radar-JEPA** | **6,36** | 6,66 | 7,06 / **6,45** | **6,35** | **6,06** |

**Bốn kết luận khoa học rút ra từ bảng số liệu hoàn thiện:**
1. **Vượt xa mọi mốc cơ sở:** Cả 5 cấu hình CNN và Radar-JEPA đều đánh bại hoàn toàn mốc đoán trung bình (10,43 BPM) và giảm gần 4 lần sai số so với FFT truyền thống (23,23 BPM), đưa tỷ lệ sai số phần trăm xuống còn **7,44% – 8,90%** (nằm gọn trong ngưỡng ±10% của ANSI/AAMI EC13 ngay cả khi kiểm thử 100% có nhiễu trên người hoàn toàn mới).
2. **Hiệu quả thực chất của Radar-JEPA:** Nhờ tiền huấn luyện che khối tự giám sát trong không gian ẩn trước khi tinh chỉnh, **Radar-JEPA đạt kết quả toàn diện tốt nhất** ở cả MAE (6,36 BPM), RMSE (8,13 BPM) và sai số phần trăm (7,44%), dẫn đầu trên hai loại nhiễu **Static Clutter (6,35 BPM)** và **Multipath (6,06 BPM)**, đồng thời ở pha Linear Probe (khóa cứng bộ mã hóa) đã đạt **7,01 MAE** — chứng minh biểu diễn ẩn tự học đã mang sẵn thông tin nhịp tim bất biến trước nhiễu.
3. **Độ bền đồng đều trước nhiễu nặng:** Chênh lệch MAE giữa nhóm nhiễu nhiệt nặng (SNR dưới 10 dB), nhiễu nhiệt nhẹ (SNR từ 10 đến 30 dB), nhiễu tĩnh và nhiễu đa đường chỉ dao động rất hẹp. Riêng Cấu hình 4 giữ mức ổn định tuyệt đối ở **6,63 BPM** cho cả hai dải SNR thấp và cao.
4. **Vai trò kiến trúc trong nhóm CNN:** Các mạng có độ sâu 4 khối với ít lớp trên mỗi khối (Cấu hình 2: MAE 6,50 BPM) hoặc 3 khối với 32 bộ lọc khởi đầu (Cấu hình 4: RMSE 8,23 BPM, Std 4,92 BPM) tổng quát hóa tốt hơn trên tập người mới so với mạng quá nhiều tham số (Cấu hình 5: 101.505 tham số).

---

## PHẦN 6. HỆ THỐNG GIÁM SÁT THỜI GIAN THỰC VÀ CÁC LƯU Ý BẮT BUỘC KHI VIẾT BÁO CÁO

### 6.1. Ứng dụng Demo Giám sát Lâm sàng (`demo_monitor.py`)
Hệ thống trình diễn mô phỏng màn hình Monitor ICU/phòng mổ chạy ở tốc độ **25 khung hình/giây** trên bản ghi mẫu `LeMinhHuy_20201005-134015` (cửa sổ hiển thị trực quan 150 khung tức 3,34 giây, đồng bộ cùng bộ đệm ngữ cảnh 450 khung để trích xuất đúng 50 kênh phổ–hòa tần số nạp vào trọng số mới `best_cnn_config4.pth`, kết hợp làm trơn 7 khung gần nhất — đã kiểm thử cho kết quả AI đạt 68,0 BPM so với tham chiếu 65,0 BPM ở khung đầu, sai số tức thời 3,0 BPM), gồm 4 vùng hiển thị:
1. **Bảng thông số HUD:** Hiển thị song song Nhịp tim AI, Nhịp tim PPG tham chiếu, Nhịp thở ước tính (RPM) và Sai số tuyệt đối (đổi màu xanh khi dưới 3 BPM, vàng khi 3 đến dưới 8 BPM, đỏ khi từ 8 BPM trở lên).
2. **Bản đồ nhiệt Radar (160 ô cự ly):** Kèm vạch khóa lồng ngực tự động được làm mượt chống giật theo hệ số 0,85 / 0,15.
3. **Dạng sóng co bóp lồng ngực:** Hiển thị tín hiệu sau lọc EMA (0,99) và dải thông 0,1–3,0 Hz.
4. **Phổ tần số FFT 1024 điểm:** Phân tách trực quan vùng nhịp thở (0,15–0,5 Hz) và vùng nhịp tim (0,8–2,0 Hz).
* **Kiểm thử áp lực tương tác:** Cung cấp 4 phím/nút chuyển chế độ nhiễu trực tiếp khi đang chạy: Sạch [1], Cử động cơ thể RBM [2] (sóng ngực chuyển đỏ), Quạt máy 2,5 Hz [3] (minh họa hiện tượng quạt máy kéo trôi vạch khóa lồng ngực từ bin 24 sang bin 107) và Nhiễu nhiệt SNR = 10 dB [4].

### 6.2. Những điểm cần lưu ý, không được viết sai khi biên tập báo cáo cuối kỳ
Để đảm bảo báo cáo cuối kỳ thống nhất 100% giữa văn bản, bảng biểu và mã nguồn thực tế, tác nhân viết báo cáo cần tuân thủ 6 nguyên tắc kiểm soát sự thật sau:

1. **Tách bạch rõ 2 giai đoạn thực nghiệm (Giữa kỳ vs Sau cải tiến & Radar-JEPA):** Không trộn lẫn số liệu 10,61–12,94 BPM của `results/report/` (bản cũ chạy chuỗi thời gian thô, nhãn cột 1, cắt âm nhiễu nhiệt) với số liệu **6,50–7,18 BPM** (5 CNN sau cải tiến) và **6,36 BPM** (`Radar-JEPA`) trong `results/`. Cách trình bày chuẩn là đưa số liệu cũ làm **Baseline ban đầu**, phân tích 6 nguyên nhân gốc rễ, trình bày giải pháp tiền xử lý + 50 kênh phổ + **Radar-JEPA**, rồi đưa bảng kết quả hoàn thiện làm **Kết quả cuối kỳ**.
2. **Đúng danh sách 6 mô hình đã hoàn thành trong mã nguồn:** Hệ thống hiện hành có đúng **5 cấu hình 1D-CNN gốc (Config 1 đến Config 5)** và mô hình **Radar-JEPA** (đều đã có code và checkpoint `.pth` chạy thực tế). Tuyệt đối không đưa thêm mô hình thử nghiệm ngoài luồng nào khác.
3. **Cập nhật đúng tiến độ Radar-JEPA và Giao diện Demo:** Hạng mục `Radar-JEPA` và `Tổng hợp số liệu` ở Bảng 3.1 (trang 4 & 18–19 bản giữa kỳ) nay chuyển sang trạng thái **Hoàn thành**; đồng thời `demo_monitor.py` đã được sửa đồng bộ để dùng đúng đặc trưng phổ 50 kênh với trọng số `best_cnn_config4.pth`.
4. **Cẩn thận khi dùng số liệu từ Bảng 3.3 giữa kỳ (17 kịch bản nhiễu rời rạc):** Bảng 17 kịch bản ở `results/report/robustness.json` được đo trên checkpoint **Config 5 bản cũ** (`11,19` MAE sạch). Với bộ checkpoint mới (`best_cnn_config1..5.pth` và `radar_jepa.pth`), hiện đã có **số liệu tách riêng theo 3 loại nhiễu** từ tập test hỗn hợp ở Bảng mục 5.3. Nếu muốn đưa bảng 17 kịch bản phiên bản mới vào báo cáo cuối kỳ, cần chạy lại kịch bản đánh giá trên trọng số mới trước khi điền số.
5. **Trung thực về giới hạn kỹ thuật còn tồn tại:**
   * Hàm thêm nhiễu tĩnh trong `add_noise.py` vẫn đặt vật cản ở vùng bin 50–149 và cộng hằng số không trôi pha, nên bộ lọc EMA vẫn triệt tiêu gần hết thành phần tĩnh.
   * Hướng phát triển tiếp theo thực chất cho giai đoạn sau ĐALN là tích hợp Chỉ số Chất lượng Tín hiệu (SQI) cảnh báo nhiễu nặng, thử nghiệm hiệu chuẩn cá nhân hóa 1 cửa sổ để kéo sai số xuống dưới 5 BPM, và tối ưu triển khai trên phần cứng nhúng.
6. **Sửa các lỗi hình thức đã phát hiện ở bản giữa kỳ:** Sửa học vị GVHD ở trang 2 từ "Th.D." thành "Ph.D.", sửa lỗi lặp tiêu đề đánh số "II)" ở trang 4, điền đầy đủ nhận xét vào mục "Đánh giá tiến độ thực hiện" (trang 5 đang bỏ trống), và thống nhất thông số tần số lấy mẫu 44,9 Hz xuyên suốt tài liệu.
