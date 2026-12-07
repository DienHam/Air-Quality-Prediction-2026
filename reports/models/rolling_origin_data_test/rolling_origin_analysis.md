# Rolling-origin backtest — N-BEATS trên data_test

## Thiết lập

Chạy N-BEATS cùng cấu hình feature (`all`), input mixed, cửa sổ 24 giờ, loss MAE, seed 42 trên ba expanding-window folds. Mỗi fold fit scaler trên train, chọn epoch theo validation OpenAQ, rồi chấm trên khoảng thời gian test tiếp theo. Các test fold không chồng lặp theo cặp trạm–giờ; tổng cộng có 13.950 target OpenAQ ở 175 ngày.

| Fold | Train đến | Validation đến | Khoảng test | OpenAQ test n |
|---|---|---|---|---:|
| 1 | 30/04/2026 23:00 | 31/05/2026 23:00 | 01/06–31/07/2026 | 5.148 |
| 2 | 30/06/2026 23:00 | 31/07/2026 23:00 | 01/08–22/09/2026 | 4.213 |
| 3 | 31/08/2026 23:00 | 22/09/2026 23:00 | 23/09–25/11/2026 | 4.589 |

Validation fold 3 ngắn hơn (22 ngày); các test period dài 53–64 ngày. Dữ liệu bắt đầu từ 01/10/2025, vì vậy không thể tạo nhiều fold với độ dài train/validation/test hoàn toàn đồng nhất mà vẫn giữ đủ lịch sử.

## Kết quả OpenAQ-only

| Fold | B0 MAE / RMSE | N-BEATS MAE / RMSE | Skill MAE so với B0 |
|---|---:|---:|---:|
| 1 | 7,850 / 12,635 | 7,069 / 11,285 | +10,0% |
| 2 | 7,603 / 10,444 | 6,142 / 8,766 | +19,2% |
| 3 | 8,060 / 11,542 | 6,192 / 8,969 | +23,2% |
| **Pooled, các test rows không lặp** | **7,844 / 11,648** | **6,500 / 9,832** | **+17,1%** |

N-BEATS tốt hơn persistence theo cả MAE và RMSE trong cả ba fold. Mức cải thiện không cố định: khoảng 10–23% theo MAE; fold 1 là giai đoạn khó hơn tương đối và cho lợi ích thấp nhất. Kết quả củng cố rằng lợi ích của mô hình chuỗi không chỉ xuất hiện với seed 42 trên kỳ test cuối, nhưng chưa chứng minh hiệu quả sẽ giữ nguyên ở mùa/năm khác.

## Cách diễn giải và giới hạn

- Đây là rolling-origin backtest hồi cứu trên dữ liệu đến 25/11/2026, không phải dự báo tương lai độc lập.
- Kỳ test fold 3 trùng thời gian với test của báo cáo `data_test_v4`; kết quả cần được xem là xác nhận theo cửa sổ huấn luyện khác, không phải holdout chưa từng được xem.
- Các test fold không chồng lặp nhau; tuy vậy dữ liệu lịch sử của fold trước được đưa vào train ở fold sau theo đúng expanding-window protocol.
- Tất cả fold dùng cùng một seed; độ nhạy seed được đánh giá riêng trên split cố định trong [`seed_summary.csv`](../data_test_v4/seed_summary.csv).
- Chưa có so sánh rolling-origin theo trạm và ngưỡng ô nhiễm cao trong báo cáo tổng hợp này. Sai số theo đỉnh từ test cuối được lưu ở [`errors_by_target_band.csv`](../data_test_v4/errors_by_target_band.csv).
- Cần thêm dữ liệu sau 25/11/2026 để có future holdout độc lập trước khi chốt dùng vận hành.

## Tệp kết quả

- Bảng fold và pooled metrics: [`rolling_origin_by_fold.csv`](./rolling_origin_by_fold.csv)
- Báo cáo chi tiết từng fold: [`fold_1/`](./fold_1/), [`fold_2/`](./fold_2/), [`fold_3/`](./fold_3/)
