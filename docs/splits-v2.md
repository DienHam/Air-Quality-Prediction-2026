# Split v2 — làm sạch sentinel và sửa B1

Nguồn: `data/interim/hourly_train_six.parquet`  
Script: `python scripts/rebuild_splits.py`  
Đầu ra: `data/interim/splits_v2/` và `data/interim/hourly_train_six_split_v2.parquet`

## Ba lỗi đã sửa

1. **Lag và nhãn trên chuỗi bù.** `pm25_lag1`, `pm25_lag24`, `pm25_lag168`, `pm25_next` được tính lại từ `pm25_train` sau khi đã làm sạch. `pm25_train` = OpenAQ hợp lệ → OpenWeather → CAMS.
2. **B1 lệch 1 giờ.** Cột mới `pm25_lag23` / `b1_seasonal` = PM2.5(t−23). Baseline B1 dùng cột này: \(\hat y_{t+1}=\mathrm{PM2.5}_{t-23}\). Feature “cách hiện tại 24 giờ” vẫn là `pm25_lag24`.
3. **57 giá trị −9999 tại Lưu Quang Vũ (11–13/01/2026).** Mọi PM2.5 ≤ −900 thành giá trị rỗng trước khi bù và trước `shift`. Các giờ OpenAQ sentinel **không được bù** OpenWeather/CAMS và **bị xóa khỏi cả train, valid, test**. Danh sách giờ đã xóa: `data/interim/splits_v2/dropped_openaq_sentinel_hours.csv`.

## Mốc cắt (giữ như split cũ)

| Tập | Giờ bắt đầu | Giờ kết thúc | Số dòng |
| --- | --- | --- | --- |
| Train | 2025-10-01 00:00 +07 | 2026-07-22 15:00 +07 | 42.375 (−57 giờ sentinel LQV) |
| Valid | 2026-07-22 16:00 +07 | 2026-09-23 18:00 +07 | 9.090 |
| Test | 2026-09-23 19:00 +07 | 2026-11-25 23:00 +07 | 9.102 |

## Dòng đủ cho mô hình v1

`model_v1_ok` = đủ `pm25_next`, `pm25_lag1`, `pm25_lag24`, `wind_speed_10m`.

| Tập | model_v1_ok | Chỉ OpenAQ ở t và t+1 |
| --- | --- | --- |
| Train | 42.205 | 29.074 |
| Valid | 9.090 | 4.872 |
| Test | 9.096 | 4.424 |

Metric chính thức chỉ tính trên giờ OpenAQ. Tập mixed dùng mọi `pm25_source`, nhưng phải tách báo cáo.

## File

```
data/interim/hourly_train_six_split_v2.parquet
data/interim/splits_v2/train.parquet
data/interim/splits_v2/valid.parquet
data/interim/splits_v2/test.parquet
data/interim/splits_v2/split_summary.json
```

Thư mục `data/` không đưa lên git. Chạy lại script trên máy có `hourly_train_six.parquet`.
