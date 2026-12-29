# Kiểm toán chất lượng dữ liệu PM2.5 — `data_test_v2`

**Ngày:** 05/12/2026  
**Mục tiêu:** thực hiện theo thứ tự các bước: độ phủ/đồng bộ, provenance nhãn, gap/đỉnh PM2.5, rồi kiểm tra khả năng tạo future holdout.

## Kết luận nhanh

- Chưa có file nguồn nào trong workspace bổ sung được giờ OpenAQ còn thiếu; không điền nhãn quan trắc bằng OpenWeather/CAMS. Các gap vì vậy được giữ là missing.
- Split đã lưu source nhãn nhất quán: `pm25_train` khớp chính xác nguồn được đánh dấu trong `pm25_source`; `pm25_next_source` cũng khớp nguồn của giờ kế tiếp. Split `data_test_v2` không còn sentinel âm.
- Độ phủ OpenAQ test rất lệch giữa trạm: Nguyễn Văn Cừ 0%, Lưu Quang Vũ 8,0%, Minh Khai 23,9%, trong khi Nhân Chính/ĐHBK/OceanPark đạt 83,7–91,4%.
- Test mixed có 791 nhãn OpenAQ và 863 nhãn OpenWeather trên ngưỡng 55 µg/m³. Chỉ nhóm OpenAQ là số đo trạm; không gộp hai nguồn này thành bằng chứng về số sự kiện ô nhiễm thật.
- Không có dữ liệu sau 25/11/2026 trong các file hiện có; chưa thể chạy future holdout độc lập.

## 1. Độ phủ và đồng bộ theo trạm

| Trạm | Train: OpenAQ / giờ | Valid: OpenAQ / giờ | Test: OpenAQ / giờ |
|---|---:|---:|---:|
| Lưu Quang Vũ | 3.526 / 7.072 (49,9%) | 336 / 1.515 (22,2%) | 122 / 1.517 (8,0%) |
| Minh Khai | 1.069 / 7.072 (15,1%) | 313 / 1.515 (20,7%) | 363 / 1.517 (23,9%) |
| Nguyễn Văn Cừ | 5.798 / 7.072 (82,0%) | 0 / 1.515 (0%) | 0 / 1.517 (0%) |
| Nhân Chính | 6.709 / 7.072 (94,9%) | 1.469 / 1.515 (97,0%) | 1.374 / 1.517 (90,6%) |
| ĐHBK | 6.615 / 7.072 (93,5%) | 1.350 / 1.515 (89,1%) | 1.269 / 1.517 (83,7%) |
| OceanPark | 5.933 / 7.072 (83,9%) | 1.511 / 1.515 (99,7%) | 1.387 / 1.517 (91,4%) |

Test có đủ 1.517 dòng station-hour cho mỗi trạm, nhưng “có dòng” không có nghĩa là có OpenAQ: nhiều giờ được gắn nhãn OpenWeather/CAMS. 57 giờ sentinel ở Lưu Quang Vũ đã bị loại khỏi split trước khi tạo `data_test_v2`; train vì vậy còn 57 station-hour không có dòng, và loader phải tái lập lưới giờ khi tạo cửa sổ. Sentinel không còn trong các cột PM2.5 của split.

Gap OpenAQ dài nhất trong test là 1.517 giờ ở Nguyễn Văn Cừ (toàn bộ test), 213 giờ ở Lưu Quang Vũ, 108 giờ ở Minh Khai, 95 giờ ở Nhân Chính, 160 giờ ở ĐHBK và 95 giờ ở OceanPark. Các khoảng này không nên được lấp nhãn bằng nội suy. Cần điều tra kết nối/API/trạm ở Nguyễn Văn Cừ, Lưu Quang Vũ và Minh Khai; dữ liệu hiện có không cho biết nguyên nhân phía thiết bị.

Đồng bộ thời gian: không có duplicate station-hour; `hour` tạo lưới giờ nhất quán. Các giá trị `time_utc` không thiếu đều khớp chính xác `hour` sau đổi múi giờ UTC, nhưng trường này bị thiếu nhiều (test: 4.623/9.102 dòng; chỉ 11,2% hàng OpenWeather có giá trị). Dùng `hour` làm khóa đồng bộ hiện tại; cần lưu observation timestamp/ingest time và trạng thái missing một cách đầy đủ hơn nếu phải kiểm tra độ trễ nguồn.

### Có thể bổ sung OpenAQ từ các bảng raw khác không?

Đã so sánh `hourly_hanoi_extended.parquet` và `hourly_hanoi_new.parquet` với `hourly_hanoi.parquet` theo khóa `(hour, location_id)`:

- Không bảng nào thêm được station-hour PM2.5 hợp lệ mới, hoặc bổ sung PM2.5 vào khóa đang thiếu.
- Cả hai bảng thay thế có 2 giá trị khác với bảng chính tại 25/10/2026 00:00: Nhân Chính 18,2359 → 19,3218; ĐHBK 35,8227 → 36,5355 µg/m³. Hai bảng thay thế đồng ý với nhau, nhưng không có metadata phiên bản/aggregation đủ để quyết định giá trị nào đúng; không tự merge hay ghi đè.

Kết luận bước 1: không thể tăng độ phủ bằng những snapshot hiện có. Cần lấy lại quan trắc nguồn hoặc kiểm tra lịch sử API/aggregation; giữ 2 xung đột như cảnh báo dữ liệu cần giải quyết.

## 2. Provenance và cách chấm điểm

Kiểm tra trực tiếp trên split:

| Quy tắc nguồn | Dòng kiểm tra | Sai khác |
|---|---:|---:|
| `pm25_source=openaq` ↔ `pm25_train=pm25_openaq` | 39.144 | 0 |
| `pm25_source=openweather` ↔ `pm25_train=owm_pm25` | 20.781 | 0 |
| `pm25_source=cams_openmeteo` ↔ `pm25_train=cams_pm25` | 642 | 0 |
| `pm25_next_source` ↔ nguồn ở giờ kế tiếp | 60.558 | 0 |

Do đó provenance có trong parquet và nhất quán theo các phép kiểm tra trên. Tiếp tục dùng metric OpenAQ làm kết quả chính; metric mixed chỉ là độ khớp với nhãn tổng hợp, không phải độ chính xác đo tại trạm. Trong test, 4.515/9.102 target là OpenAQ, 4.510 là OpenWeather và 77 là CAMS.

Phân tầng test theo nguồn cho thấy N-BEATS MAE trên target >55 là 9,271 µg/m³ ở 791 nhãn OpenAQ, nhưng 4,446 µg/m³ ở 863 nhãn OpenWeather. Chênh lệch này nhấn mạnh vì sao metric gộp mixed có thể không đại diện cho sai số trên phép đo trạm; không nên coi nhãn OpenWeather/CAMS là nhãn ground truth.

Độ phủ cửa sổ cũng cần được báo cùng metric: cấu hình source-aware OpenAQ-input seq24 có 3.880 OpenAQ target khả dụng, thấp hơn 4.515 của lần chạy mixed đầu; seq48 còn 3.741. Phần giảm đến từ yêu cầu chuỗi PM lịch sử quan sát được, không phải do bỏ các target OpenAQ có chất lượng thấp. Không nên tăng độ phủ bằng cách điền target.

## 3. Gap, đỉnh ô nhiễm và ứng viên kiểm tra chất lượng

Trên 4.515 target OpenAQ test, có 791 target >55 µg/m³ và 108 target >100 µg/m³. N-BEATS có MAE 9,271 µg/m³ trong nhóm >55, bias −2,720 µg/m³ và dự báo thấp hơn thực tế ở 61,4% trường hợp. Persistence cùng tập có MAE 12,261. Đây là điểm cần ưu tiên cho cảnh báo đỉnh; chưa nên xử lý bằng cách cắt/winsorize nhãn.

Theo trạm, số target OpenAQ >55 trong test: Lưu Quang Vũ 0, Minh Khai 46, Nguyễn Văn Cừ 0, Nhân Chính 150, ĐHBK 276, OceanPark 319. Đỉnh dữ liệu train là 681,85 µg/m³ ở Minh Khai ngày 16/05/2026 12:00. Cùng ngày có các giá trị lân cận 110,10; 207,50; 123,71; 33,43; 12,55; các nguồn OWM/CAMS tại giờ cực đại lần lượt là 8,27/23,4. Đây là ứng viên cần đối chiếu dữ liệu mẫu thô/cờ QC của cảm biến; một giờ lệch nguồn chưa đủ để tự kết luận là lỗi hay xóa khỏi train.

Input PM-only dùng forward-fill nhân quả tối đa 2 giờ cùng cờ quan sát; không forward-fill target. Giữ chính sách này cho đến khi audit theo thời gian/nguồn chứng minh một quy tắc khác an toàn. Không tăng giới hạn lấp gap để đổi lấy độ phủ khi chưa có đánh giá riêng.

## 4. Future holdout

Các file parquet hiện có đều kết thúc tại **25/11/2026 23:00 giờ Việt Nam**; không có dữ liệu sau cutoff. Kỳ test hiện tại đã được dùng trong các lần so sánh/ablation, nên không thể tái dùng nó làm future holdout mới. Bước này bị chặn bởi thiếu dữ liệu mới: cần thu thập một giai đoạn sau 25/11, đóng băng cấu hình trước khi đọc metric, rồi chấm OpenAQ-only và báo source coverage theo trạm.

## Artefact audit

- Độ phủ và nguồn theo trạm/split: [`station_source_coverage.csv`](./station_source_coverage.csv)
- Độ dài gap OpenAQ theo station-hour: [`openaq_gap_streaks.csv`](./openaq_gap_streaks.csv)
- Độ phủ OpenAQ theo tháng: [`monthly_openaq_coverage.csv`](./monthly_openaq_coverage.csv)
- Phân phối nhãn theo nguồn và trạm: [`label_distribution_by_source.csv`](./label_distribution_by_source.csv)
- Đỉnh >55/>100 theo nguồn: [`high_pollution_coverage_by_source.csv`](./high_pollution_coverage_by_source.csv)
- Provenance checks: [`label_provenance_checks.csv`](./label_provenance_checks.csv)
- Metric test theo nguồn, dải PM và mô hình: [`test_errors_by_source_and_band.csv`](./test_errors_by_source_and_band.csv)
- Độ phủ trường timestamp nguồn: [`time_metadata_coverage.csv`](./time_metadata_coverage.csv)
- Đối chiếu bảng raw khác và 2 giá trị xung đột: [`alternate_raw_source_comparison.csv`](./alternate_raw_source_comparison.csv), [`alternate_raw_conflicts.csv`](./alternate_raw_conflicts.csv)
- Mốc thời gian từng parquet: [`dataset_time_inventory.csv`](./dataset_time_inventory.csv)
- Chuỗi ±12 giờ quanh giá trị train cao nhất để kiểm tra thủ công: [`highest_training_pm25_context.csv`](./highest_training_pm25_context.csv)
