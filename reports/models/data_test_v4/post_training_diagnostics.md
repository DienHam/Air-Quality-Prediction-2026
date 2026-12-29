# Chẩn đoán sau huấn luyện — data_test

## Phạm vi

Phân tích dựa trên 4.515 target OpenAQ trong tập test 23/09–25/11/2026, từ `test_predictions.parquet`. Các mô hình được huấn luyện trên split cố định; N-BEATS seed 42 là lần chạy đã có. Đây là phân tích retrospective trên cùng kỳ test, không phải holdout mới. Phân tích sai số theo ngưỡng dưới đây dùng các dải PM2.5 để chẩn đoán, không dùng để chọn model.

## Kết quả tổng thể và bất định ghép cặp

| Model | MAE | RMSE | Bias (dự báo − thực) |
|---|---:|---:|---:|
| B0 persistence | 8,059 | 11,558 | +0,115 |
| LSTM | 6,605 | 9,696 | +0,151 |
| N-BEATS | **6,287** | **9,056** | +0,387 |
| TFT | 6,314 | 9,292 | −0,185 |

Bootstrap theo ngày ghép cặp (2.000 lần lấy mẫu lại; mỗi block là một ngày, giữ đồng bộ các trạm cùng ngày) trên chênh lệch `MAE(model) − MAE(B0)`:

| Model | ΔMAE | Khoảng bootstrap 95% |
|---|---:|---:|
| LSTM | −1,454 | [−1,603; −1,294] |
| N-BEATS | −1,772 | [−2,011; −1,541] |
| TFT | −1,745 | [−1,934; −1,540] |

Cả ba khoảng đều nằm dưới 0 trong kỳ này. Đây là bất định có điều kiện trên đúng 61 ngày test; cần diễn giải cùng rolling-origin ở bên dưới và không xem là future holdout độc lập.

## Độ ổn định qua seed

N-BEATS được chạy thêm với seed 7 và 123; seed 42 là lần chạy gốc. Tất cả dùng cùng split/cấu hình và cùng 4.515 target OpenAQ:

| Seed | Best epoch | Validation MAE | Test MAE | Test RMSE |
|---:|---:|---:|---:|---:|
| 42 | 17 | 5,999 | 6,287 | 9,056 |
| 7 | 18 | 5,943 | 6,300 | 9,086 |
| 123 | 13 | 5,936 | 6,445 | 9,251 |
| **Mean ± SD** | — | — | **6,344 ± 0,088** | **9,131 ± 0,105** |

N-BEATS thắng B0 theo MAE ở cả ba seed (skill 20,0–22,0%). Dao động seed nhỏ hơn chênh lệch với B0, cho thấy kết quả không phụ thuộc seed 42 duy nhất trong cấu hình này. Tuy nhiên, ba seed dùng cùng một split nên không chứng minh tính khái quát theo thời gian.

## Sai số theo nồng độ mục tiêu

| PM2.5 thực | n | B0 MAE | LSTM MAE | N-BEATS MAE | TFT MAE |
|---|---:|---:|---:|---:|---:|
| ≤15 | 817 | 6,261 | 5,385 | 5,425 | **5,188** |
| 15–35 | 1.645 | 7,153 | 5,496 | 5,342 | **5,272** |
| 35–55 | 1.262 | 7,769 | 6,522 | 6,275 | **6,180** |
| >55 | 791 | 12,261 | 10,304 | **9,160** | 9,856 |

Ở nhóm >55 µg/m³, mọi mô hình đều có bias âm: LSTM −4,396; N-BEATS −2,824; TFT −4,716 µg/m³. Tỷ lệ dự báo thấp hơn thực tế lần lượt là 65,7%, 61,7% và 67,5%. Do đó N-BEATS có kết quả tốt nhất trong nhóm cao, nhưng vẫn có xu hướng đánh thấp đỉnh PM2.5; cần xem xét đây là điểm ưu tiên trước khi dùng cho cảnh báo.

## Khi persistence đã gần đúng và khi xu hướng thay đổi

| Mức thay đổi thực so với B0 | n | B0 MAE | LSTM MAE | N-BEATS MAE | TFT MAE |
|---|---:|---:|---:|---:|---:|
| ≤5 µg/m³ | 2.126 | **2,200** | 2,931 | 3,118 | 2,849 |
| 5–10 µg/m³ | 1.138 | 7,233 | 5,356 | 5,614 | **5,324** |
| >10 µg/m³ | 1.251 | 18,766 | 13,984 | **12,284** | 13,102 |

Các mô hình chuỗi đem lại lợi ích tập trung ở những giờ persistence sai nhiều; khi giá trị gần như ổn định, B0 vẫn tốt hơn. Hướng thử nghiệm tiếp theo là mô hình residual/hybrid có fallback persistence, nhưng ngưỡng/gating phải học trên train/validation và kiểm tra trên fold chưa dùng, tuyệt đối không chọn theo các nhóm test này.

## Theo trạm và mùa

- **ĐHBK:** N-BEATS MAE 8,329 so với B0 12,818; cải thiện lớn nhất trong các trạm đủ mẫu.
- **Nhân Chính:** TFT MAE 4,178 so với B0 5,617; thấp nhất tại trạm này.
- **OceanPark:** TFT MAE 5,959 so với B0 6,578.
- **Lưu Quang Vũ:** các mô hình khoảng 7,009–7,045 so với B0 7,083; cải thiện rất nhỏ (n=122).
- **Minh Khai:** khoảng 6,585–6,636 so với B0 6,646; cải thiện rất nhỏ (n=363).
- N-BEATS MAE mùa khô 5,733 và mùa mưa 6,590; mùa mưa khó hơn trong kỳ test.

Không nên lấy kết quả toàn cục làm cam kết cho từng trạm; hai trạm Lưu Quang Vũ/Minh Khai cần cải thiện nguồn dữ liệu hoặc fallback riêng.

## Kết luận và hành động

1. N-BEATS là ứng viên tốt nhất theo MAE OpenAQ tổng thể của lần test này, nhưng chênh lệch với TFT chỉ 0,027 µg/m³; chọn model cần chờ kết quả nhiều seed.
2. Phân tích cho thấy sai số đỉnh vẫn đáng kể và có bias thấp; giữ nguyên model như hệ thống cảnh báo chưa đủ an toàn nếu chưa kiểm tra ngưỡng cảnh báo/recall trên đợt ô nhiễm cao.
3. B0 có lợi thế ở các giờ ổn định; thử hybrid là hợp lý nhưng phải tune trên validation/rolling folds.
4. Đã chạy ba seed N-BEATS và rolling-origin ba fold. Skill MAE của N-BEATS dương ở cả ba seed và ba fold; chi tiết tại [`seed_summary.csv`](./seed_summary.csv) và [báo cáo rolling-origin](../rolling_origin_data_test/rolling_origin_analysis.md). Dataset kết thúc 25/11/2026; vẫn cần dữ liệu mới sau mốc đó cho future holdout độc lập.

## Tệp sinh ra

- Dự báo test gốc: [`test_predictions.parquet`](./test_predictions.parquet)
- Kết quả N-BEATS nhiều seed: [`seed_summary.csv`](./seed_summary.csv)
- Bất định ghép cặp: [`paired_block_bootstrap.csv`](./paired_block_bootstrap.csv)
- Sai số theo dải nồng độ: [`errors_by_target_band.csv`](./errors_by_target_band.csv)
- Sai số theo mức thay đổi so với persistence: [`errors_by_change_from_persistence.csv`](./errors_by_change_from_persistence.csv)
- Sai số OpenAQ theo trạm: [`errors_by_station_openaq.csv`](./errors_by_station_openaq.csv)
- Rolling-origin: [`rolling_origin_analysis.md`](../rolling_origin_data_test/rolling_origin_analysis.md)
