# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (trọng số pretrained COCO, giữ cố định cho cả `baseline`, `round0`, `round1` và `round2` với cùng cấu hình 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp (`car`, `truck`, `pedestrian`):** 30 ảnh cố định (trích từ 3 đoạn ghi R04, R05, R06), tổng cộng 84 box gồm: `car` 72 box, `truck` 5 box, `pedestrian` 7 box.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng lệnh `py tools/al.py init --seed 42` để lấy ngẫu nhiên có kiểm soát 20 ảnh từ `data/pool/images/`, rải đều cả 7 đoạn ghi của pool (`R01`: 3, `R02`: 3, `R03`: 3, `R07`: 3, `R08`: 3, `R09`: 3, `R10`: 2) và bảo đảm các ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train khởi tạo đa dạng bối cảnh (góc đường, ánh sáng, mật độ xe) thay vì bị dồn vào một đoạn video giống nhau. Tổng nhãn vòng 0 gồm 35 `car`, 3 `truck`, 5 `pedestrian`.
- **Quy ước tôi tự thêm khi gán nhãn:** Tuân thủ đầy đủ `docs/GUIDELINE.md` (ngưỡng cao ≥ 16 px, bỏ hẳn xe buýt, rơ-moóc, người đang ngồi trên yên xe đạp và bóng phản chiếu). Với các xe ở rất xa ngay sát ngưỡng 16 px (ví dụ `d19_212.jpg` ban đầu có box cao 15 px đã được xóa khi rà lại), tôi kiểm tra bằng cảnh báo viền cam trong editor để chỉ giữ box có chiều cao ≥ 16 px và nhận diện rõ hình dạng xe.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.595 | 0.684 | 0.798 | 0.736 | 0.825 | 0.142 | 0.818 |
| round0 | 20 | 0.554 | 0.750 | 0.786 | 0.767 | 0.872 | 0.400 | 0.390 |
| round1 | 35 | 0.681 | 0.774 | 0.857 | 0.814 | 0.879 | 0.453 | 0.709 |
| round2 | 50 | 0.646 | 0.753 | 0.869 | 0.807 | 0.891 | 0.387 | 0.662 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 60 / 2 / 3 / 1 / 4 | `d19_093.jpg` (`uncertainty = 0.9234`): khung cảnh đông xe nối đuôi dưới bóng nắng gắt, có xe bị cắt ở hai mép ảnh và một xe buýt lớn màu trắng bên phải gây nhiễu giữa `truck`/`car`; model sinh tới 10 box ứng viên ở conf ≥ 0,05 và gán nhầm lớp trên một đối tượng (`pedestrian` thay vì `truck`), phải đổi lớp khi soát nhãn. |
| round2 | 15 / 15 | 36 / 3 / 0 / 4 / 0 | `d19_075.jpg` (`uncertainty = 0.8070`): giữa ảnh là một rơ-moóc khung lưới đen ngược sáng đậm che khuất xe kéo, phía sau bên trái là chiếc xe tải thùng trắng (`truck`) chỉ lộ một phần sau xe pickup và xe con; model phân vân mạnh và bỏ sót chiếc `truck` này trong pre-label (phải thêm mới thủ công). |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Ở `round0` (20 ảnh), mAP50 giảm nhẹ so với `baseline` (`0.554` so với `0.595`) dù Precision (`0.750` vs `0.684`) và F1 (`0.767` vs `0.736`) tăng, chủ yếu do `pedestrian` tụt mạnh (`0.818` → `0.390`) khi tập train ban đầu mới có 5 box người.
  - Từ `round1` (35 ảnh) đến `round2` (50 ảnh), cả hai vòng đều vượt rõ rệt `baseline`: mAP50 đạt đỉnh `0.681` (+0.086) ở `round1` và `0.646` (+0.051) ở `round2`; Recall tăng liên tục qua các vòng từ `0.798` → `0.857` → `0.869`, F1 tăng từ `0.736` → `0.814` (`round1`) và `0.807` (`round2`).
  - Xét theo từng lớp giữa `baseline` và `round2`: `car` tăng đều qua mọi vòng (`0.825` → `0.872` → `0.879` → `0.891`, +0.066); `truck` tăng mạnh từ `0.142` lên `0.453` (`round1`) rồi `0.387` (`round2`, vẫn cao hơn baseline +0.245); riêng `pedestrian` hồi phục mạnh từ `0.390` (`round0`) lên `0.709` (`round1`) và `0.662` (`round2`), nhưng vẫn thấp hơn `baseline` COCO (`0.818`).
- **Lớp cải thiện nhiều nhất, lớp kém nhất và vì sao:**
  - **Cải thiện nhiều nhất so với baseline:** `truck` (+0.245 AP50 ở `round2`, +0.311 ở `round1`), vì baseline COCO sinh rất nhiều nhận nhầm (`FP = 12` trên chỉ 5 `gt`) do khác định nghĩa lớp (COCO hay nhận nhầm pickup, xe buýt thành `truck`). Sau khi fine-tune theo đúng guideline, số FP của `truck` giảm mạnh từ 12 xuống còn 2. Xét về độ ổn định tăng trưởng, `car` là lớp học hiệu quả và ổn định nhất (AP50 tăng liên tục lên `0.891`, Recall đạt `0.917`) nhờ chiếm tỷ trọng lớn nhất trong dữ liệu train (128 box `car` trên 50 ảnh).
  - **Kém nhất:** `truck` (`AP50 = 0.387`, `TP = 2`, `FP = 2`, `FN = 3` ở `round2`). Nguyên nhân chính là mất cân bằng dữ liệu nặng: toàn bộ 50 ảnh train chỉ có đúng 8 box `truck` (`round0`: 3, `round1`: 3, `round2`: 2), trong khi hình dáng xe tải/pickup gắn thùng chuyên dụng rất đa dạng và dễ nhầm với `car` hoặc xe buýt. Với `pedestrian`, tổng số mẫu train cũng còn ít (16 box) nên model chưa thắng được trọng số `person` đã học trên hàng trăm nghìn ảnh của COCO.
- **Lỗi theo ID ảnh (trên kết quả `round2`, `results/round2/test_predictions.csv` và `preview.jpg`):**
  - **Ví dụ bỏ sót (FN):**
    1. `d19_123.jpg` (`car`, FN): Chiếc xe đen đỗ bên lề phải ở xa (tọa độ `229, 154, 250, 170`, cao đúng ngưỡng 16 px) bị bỏ sót hoàn toàn, model chỉ phát hiện được xe bên trái (`conf = 0.79`). *Giả thuyết:* xe có kích thước nhỏ sát ngưỡng 16 px và màu tối hòa vào bóng râm tán cây nên tín hiệu đặc trưng quá yếu sau khi đi qua backbone cố định (`freeze=23`).
    2. `d19_272.jpg` (`truck`, FN): Chiếc xe tải/pickup gắn thùng chuyên dụng cao hơn cabin (`258, 135, 305, 181`) bị model dự đoán nhầm thành `car` (`conf = 0.81`, IoU = 0.87) nên thành FN của lớp `truck`. *Giả thuyết:* thiếu mẫu `truck` trong tập train (chỉ 8 box) khiến đầu phân loại ưu tiên dự đoán lớp đa số `car` khi xe có kích thước trung bình nhìn từ phía sau.
  - **Ví dụ nhận nhầm (FP):**
    1. `d19_253.jpg` (`pedestrian`, FP — thấy rõ ở góc dưới phải `preview.jpg`): Model dự đoán `pedestrian` (`conf = 0.62`, tọa độ `441, 124, 465, 181`) lên một người đang ngồi đạp xe đạp ở mép phải khung hình (không được gán theo guideline) và thêm một box `pedestrian` (`conf = 0.40`, IoU = 0.85) chồng lên đuôi xe tải đen (`truck`). *Giả thuyết:* trọng số khởi tạo COCO gán mọi người kể cả người đi xe đạp là `person`, còn 50 ảnh train chưa có đủ mẫu người đi xe đạp làm mẫu âm để model học bỏ qua trường hợp này.
    2. `d19_024.jpg` (`car`, FP — góc trên trái `preview.jpg`): Model dự đoán thêm các box `car` (`conf = 0.84` và `0.81`) ở vùng xe đỗ/chạy rất tối dưới bóng cây phía xa bên phải giao lộ. *Giả thuyết:* vùng bóng râm đậm làm ranh giới giữa vật đủ điều kiện và nền/xe xa trở nên nhập nhằng, dẫn tới dự đoán tự tin cao nhưng không khớp nhãn test.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở vòng 0, 20 ảnh được rải đều cả 7 đoạn ghi (mỗi đoạn 2–3 ảnh), trong đó nhiều ảnh thoáng, ít xe và dễ đoán.
  - Ở vòng 1 và vòng 2, thuật toán chọn theo độ bất định tập trung mạnh vào các đoạn ghi đông đúc và khó hơn (chủ yếu `R03`, `R07`, `R08` chiếm 11/15 ảnh ở vòng 1 và 12/15 ảnh ở vòng 2): ảnh có nhiều xe chồng lấp, xe bị che một phần hoặc cắt mép, ngược sáng, có rơ-moóc hoặc xe buýt gây nhiễu lớp. Nhờ vậy, chỉ thêm 15 ảnh ở vòng 1 đã chứa tới 66 box (nhiều hơn cả 20 ảnh vòng 0 chỉ có 43 box) và chất lượng pre-label ở vòng 2 cải thiện rõ rệt (số box phải đổi lớp giảm từ 3 xuống 0, số box phải xóa giảm từ 4 xuống 0).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?**
  - Cỡ mẫu cực nhỏ ở các lớp thiểu số: toàn bộ test chỉ có **5 box `truck`** và **7 box `pedestrian`** (so với 72 `car`), nên chỉ cần thay đổi 1–2 dự đoán (ví dụ 1 box `truck` bị đổi sang `car` hoặc thêm 2–3 FP `pedestrian`) là AP50 của lớp đó nhảy 0.05–0.15 và kéo tụt toàn bộ mAP50 (vì mAP50 là trung bình không trọng số của 3 lớp). Đây là lý do giữa `round1` và `round2`, dù `car` AP50 tăng (`0.879` → `0.891`) và Recall chung tăng (`0.857` → `0.869`), mAP50 vẫn dao động giảm từ `0.681` xuống `0.646`.
  - 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`) nên chưa đại diện đầy đủ các điều kiện thời tiết, ban đêm, góc camera khác hay mật độ người đi bộ cao; kết quả đo chỉ phản ánh tốt hiệu năng trên phân phối tương tự 3 đoạn ghi này.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng sau khi hoàn thành đầy đủ **vòng 2** (tổng 50 ảnh train) vì đã hoàn tất quy trình 2 vòng active learning bắt buộc, AP50 của `car` và tổng Recall đã tăng ổn định, đồng thời pre-label vòng 2 đã khá sạch (0 box đổi lớp, 0 box xóa).
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp vòng 3 nhưng bổ sung chiến lược **class-balanced / hard-class sampling** ưu tiên chọn các ảnh trong pool có dự đoán hoặc nghi ngờ chứa `truck` và `pedestrian` (nhất là trường hợp người đi xe đạp và xe buýt làm mẫu âm khó) để khắc phục mất cân bằng lớp; (2) rà soát tính nhất quán nhãn giữa các vòng train đối với các xe ở sát ngưỡng 16 px và vùng bóng râm; (3) thử nghiệm so sánh có kiểm soát (tách riêng khỏi bảng so sánh chính) với `yolo26s.pt` hoặc mở đóng băng một phần backbone trên tập validation tách từ pool khi số ảnh train đạt ≥ 80–100 ảnh.
