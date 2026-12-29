# Baseline B0 / B1 / B2 — PM2.5 t+1 Hà Nội

Sinh tự động bởi `scripts/train_baselines.py`. Công thức theo `docs/mo-hinh-va-quy-trinh-train.md` mục 3.1–3.3.
Đơn vị µg/m³. Skill = 1 − MAE / MAE_B0, tính trên **cùng các hàng** với B0.

| Baseline | Công thức |
| --- | --- |
| B0 Persistence | ŷ(t+1) = PM2.5(t) |
| B1 Seasonal | ŷ(t+1) = PM2.5(t−23), tức cùng giờ hôm qua của giờ t+1 |
| B2 MA 3h / 24h | ŷ(t+1) = trung bình PM2.5(t−k+1 … t), cửa sổ đủ k giờ (không dùng cửa sổ thiếu) |

## Kết quả chính — tập test, 3 trạm OpenAQ (Nhân Chính, ĐHBK, OceanPark)

Test: 2026-09-23 19:00:00+07:00 → 2026-11-25 23:00:00+07:00. Chỉ giữ giờ mà **input và nhãn đều là số đo OpenAQ thật**.

**Cùng một tập hàng cho mọi baseline** (hàng có đủ B0, B1, B2-3h, B2-24h):

| Model | n | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: | ---: |
| B0 Persistence | 3,430 | 7.52 | 10.75 | +0.0% |
| B1 Seasonal (t-23) | 3,430 | 15.21 | 20.79 | -102.3% |
| B2 MA 3h | 3,430 | 10.75 | 14.84 | -42.9% |
| B2 MA 24h | 3,430 | 13.15 | 17.51 | -74.9% |

**Mỗi baseline dùng mọi hàng mà nó tính được** (B0 trên cùng hàng với baseline đó):

| Model | n | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: | ---: |
| B0 Persistence | 3,987 | 8.17 | 11.51 | +0.0% |
| B1 Seasonal (t-23) | 3,883 | 15.05 | 20.59 | -85.0% |
| B2 MA 3h | 3,907 | 11.56 | 15.79 | -43.4% |
| B2 MA 24h | 3,430 | 13.15 | 17.51 | -74.9% |

## Phụ — 6 trạm, chỉ giờ OpenAQ thật (test)

| Model | n | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: | ---: |
| B0 Persistence | 3,430 | 7.52 | 10.75 | +0.0% |
| B1 Seasonal (t-23) | 3,430 | 15.21 | 20.79 | -102.3% |
| B2 MA 3h | 3,430 | 10.75 | 14.84 | -42.9% |
| B2 MA 24h | 3,430 | 13.15 | 17.51 | -74.9% |

B0 theo trạm (test, tập hàng chung):

| Trạm | n (test) | B0 MAE | B0 RMSE |
| --- | ---: | ---: | ---: |
| DHBK | 788 | 12.43 | 15.90 |
| Nhan Chinh | 1,304 | 5.59 | 7.15 |
| OceanPark | 1,338 | 6.50 | 9.89 |

Bảng này trùng bảng chính: ba trạm còn lại không còn hàng nào sau khi yêu cầu đủ 24 giờ OpenAQ liên tục cho B2-24h. Nguyễn Văn Cừ không có số đo OpenAQ nào trong khoảng test (trạm ngừng báo từ 2026-07-15), Lưu Quang Vũ và Minh Khai rất thưa.

## Ablation — chuỗi mixed `pm25_train` (không phải kết quả chính thức)

Nguồn nhãn trên tập test mixed: openaq 50%, openweather 50%, cams_openmeteo 1%. Chuỗi đã bù bằng mô hình OpenWeather/CAMS nên sai số thường đẹp hơn thực tế.

| Model | n | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: | ---: |
| B0 Persistence | 9,096 | 4.98 | 8.78 | +0.0% |
| B1 Seasonal (t-23) | 9,096 | 14.83 | 20.29 | -198.0% |
| B2 MA 3h | 9,096 | 7.27 | 11.74 | -46.0% |
| B2 MA 24h | 9,096 | 11.04 | 15.18 | -121.7% |

## Tham khảo — tập valid, 3 trạm OpenAQ

| Model | n | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: | ---: |
| B0 Persistence | 3,530 | 7.30 | 9.66 | +0.0% |
| B1 Seasonal (t-23) | 3,530 | 13.08 | 18.28 | -79.3% |
| B2 MA 3h | 3,530 | 10.27 | 13.24 | -40.7% |
| B2 MA 24h | 3,530 | 11.82 | 15.41 | -62.0% |

## Ghi chú dữ liệu

- Cột `pm25_lag1`, `pm25_lag24`, `pm25_next` trong file split được tính trên chuỗi **mixed** (`pm25_train`). Cột `pm25_roll_*` tính trên OpenAQ thô nhưng cho phép cửa sổ thiếu (`min_periods=1`). Script này **tính lại** mọi thứ từ chuỗi `pm25` OpenAQ thô để baseline chính đúng quy tắc “nhãn là OpenAQ”.
- B1 theo đúng tài liệu dùng PM2.5(t−23). Cột `pm25_lag24` của file split là PM2.5(t−24), khác 1 giờ, nên không dùng trực tiếp cho B1.
- Trạm Lưu Quang Vũ có 57 giá trị PM2.5 = −9999 (mã lỗi cảm biến) trong tập train. Script coi mọi giá trị âm là thiếu. Chúng không nằm trong valid/test.
- Lag/rolling được tính trên chuỗi ghép train+valid+test theo từng trạm, chỉ nhìn về quá khứ, nên không rò rỉ tương lai.
- Hàng thuộc split theo giờ t (giống file split gốc), nên giờ cuối của valid có nhãn rơi vào giờ đầu test.

## Tái lập

- Commit: `04f86fe`
- Dữ liệu (sha256, 12 ký tự đầu): train `517aa67ba5fe`, valid `c31ecd990819`, test `b4a883cd9a68`
- Mốc cắt: train đến 2026-07-22 15:00:00+07:00, valid đến 2026-09-23 18:00:00+07:00, test từ 2026-09-23 19:00:00+07:00
- Thư viện: python 3.13.5, pandas 3.0.2, numpy 2.4.4
- Không có yếu tố ngẫu nhiên.

Hình: `baselines_timeseries.png`. Chi tiết số: `metrics_test.csv`, `metrics_valid.csv`, `metrics_by_station.csv`, `metrics_by_hour.csv`, `metrics_by_season.csv`.
