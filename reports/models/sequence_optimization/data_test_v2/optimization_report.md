# Tối ưu mô hình chuỗi trên `data_test_v2`

**Ngày:** 04/12/2026  
**Mục tiêu:** dự báo PM2.5 t+1; metric chính là MAE trên nhãn OpenAQ.

## Thiết lập

Giữ nguyên split thời gian của `data_test_v2` (train đến 22/07/2026, validation đến 23/09/2026, test đến 25/11/2026). So sánh N-BEATS với residual persistence B0, seed cố định, cùng feature/input pipeline:

- Input PM2.5 chỉ từ OpenAQ; forward-fill nhân quả tối đa 2 giờ và có cờ quan sát.
- Feature set `pm_only`; target vẫn là `pm25_train` mixed, non-OpenAQ train rows giữ trọng số 0,25.
- Loss MAE; early stopping và chọn epoch theo validation OpenAQ.
- So sánh seq_len 24 với 48, cùng ba seed (42, 7, 123) cho cửa sổ 48h. Huber seq24 được thử như một ứng viên riêng.
- Tất cả kết quả test dưới đây được tính lại trên **cùng 3.741 target OpenAQ** có mặt trong cả năm run. B0 cũng được tính trên đúng tập này.

## Kết quả

| Cấu hình | Seed | Validation MAE | Test MAE | Test RMSE | MAE delta so với seq24 |
|---|---:|---:|---:|---:|---:|
| N-BEATS, seq24, MAE | 42 | 5,474 | 5,946 | 8,516 | — |
| N-BEATS, seq48, MAE | 42 | 5,382 | **5,791** | **8,313** | -0,155 |
| N-BEATS, seq48, MAE | 7 | 5,408 | 5,909 | 8,438 | -0,037 |
| N-BEATS, seq48, MAE | 123 | **5,362** | 5,835 | 8,352 | -0,111 |
| N-BEATS, seq24, Huber | 42 | 5,464 | 5,954 | 8,513 | +0,008 |

B0 persistence có MAE **8,018** trên cùng 3.741 targets. Seq48 đạt MAE trung bình **5,845 ± 0,059** (mean ± sample SD qua ba seed), so với seq24 **5,946**; tương đương giảm MAE khoảng **1,7%**. Huber không cải thiện MAE so với seq24 MAE.

Bootstrap paired theo ngày (5.000 lần lấy mẫu) cho chênh lệch MAE `seq48 - seq24`:

| Seed seq48 | Chênh lệch MAE | Khoảng bootstrap 95% |
|---:|---:|---:|
| 42 | -0,155 | [-0,243; -0,065] |
| 7 | -0,037 | [-0,122; +0,050] |
| 123 | -0,111 | [-0,189; -0,024] |

Hai seed cho kết quả có lợi; seed 7 chưa loại trừ khả năng không có cải thiện. Các khoảng này phản ánh biến thiên theo ngày với từng checkpoint cố định, không bao gồm biến thiên giữa các lần huấn luyện.

Theo trạm, checkpoint seed 123 cũng giảm MAE trên cả ba trạm trong tập ghép:

| Trạm | n | Seq24 MAE | Seq48 seed123 MAE |
|---|---:|---:|---:|
| Nhân Chính | 1.278 | 4,224 | 4,130 |
| ĐHBK | 1.124 | 7,527 | 7,343 |
| OceanPark | 1.339 | 6,262 | 6,197 |

## Biểu đồ kết quả

Các hình dưới đây là biểu đồ chẩn đoán được tạo cho lần chạy **N-BEATS seq48, seed 123**. Chúng minh họa kết quả của checkpoint ứng viên, không phải biểu đồ so sánh trực tiếp seq24 với seq48; so sánh định lượng seq24/seq48 dùng chung 3.741 target được trình bày trong các bảng phía trên.

### Đường cong huấn luyện

MAE train tiếp tục giảm, trong khi validation MAE chững lại và dao động nhẹ sau khoảng epoch 11. Checkpoint được lựa chọn theo validation MAE tốt nhất.

![N-BEATS seq48 seed 123: MAE trên train và validation](./seq48_seed123/training_curves.png)

### MAE theo trạm

Biểu đồ cho thấy MAE của N-BEATS so với baseline persistence B0 tại từng trạm trong báo cáo đánh giá của run.

![N-BEATS seq48 seed 123: MAE theo trạm so với B0](./seq48_seed123/mae_by_station.png)

### MAE theo giờ trong ngày

Sai số thay đổi theo giờ; N-BEATS có MAE thấp hơn B0 ở phần lớn các giờ trong biểu đồ. Đây là phân rã theo giờ của run, không thay thế phép so sánh ghép target seq24/seq48 ở bảng kết quả.

![N-BEATS seq48 seed 123: MAE theo giờ trong ngày](./seq48_seed123/mae_by_hour.png)

### Ví dụ chuỗi dự báo

Ví dụ này hiển thị 336 giờ hợp lệ cuối cùng của trạm OceanPark: PM2.5 quan trắc, persistence B0 và dự báo N-BEATS. Đây là một đoạn minh họa, không đại diện cho toàn bộ test set.

![N-BEATS seq48 seed 123: dự báo PM2.5 tại OceanPark](./seq48_seed123/forecast_sample_timeseries.png)

## Độ phủ và lựa chọn

Seq24 có 3.880 target OpenAQ trong test; seq48 có 3.741, giảm **139 target (3,6%)** do yêu cầu lịch sử dài hơn. Vì vậy không dùng metric trên toàn bộ các test row để so trực tiếp; bảng trên đã ghép đúng timestamp/trạm. Trên tập ghép, seq48 cải thiện ở cả ba trạm, nhưng mức cải thiện khác nhau; DHBK vẫn có MAE cao nhất.

**Ứng viên nên dùng cho vòng thử nghiệm tiếp theo:** seq48 N-BEATS, seed 123 (chọn theo validation MAE thấp nhất, không chọn theo test). Không đổi cấu hình mặc định hoặc tuyên bố triển khai tối ưu: chỉ có ba seed, test đã được xem trong các phân tích trước, độ phủ giảm, và chưa có future holdout sau 25/11/2026.

## Tái lập

```powershell
python scripts\train_sequence.py --dataset mixed_six --split-dir data_test_v2 --models nbeats --seq-len 48 --window-mode causal_ffill --max-ffill-gap 2 --pm25-input-source openaq --feature-set pm_only --loss mae --seed 123 --epochs 30 --patience 7 --batch-size 256 --owm-weight 0.25 --models-dir models\sequence_optimization\data_test_v2\seq48_seed123 --out-dir reports\models\sequence_optimization\data_test_v2\seq48_seed123
```

Checkpoint và metadata của ứng viên được lưu riêng trong `models/sequence_optimization/data_test_v2/seq48_seed123/` và `reports/models/sequence_optimization/data_test_v2/seq48_seed123/`. Bảng paired đầy đủ nằm tại [`matched_test_comparison.csv`](./matched_test_comparison.csv).
