# MongoDB pipeline — lịch sử, crawl định kỳ, dữ liệu mô hình cho web

Branch: `feature/web-aq-dashboard` (từ `feature/mongodb-data-pipeline`)  
Không merge `main` trong bước này.

## Mục tiêu

1. Lưu số liệu giờ các ngày cũ (OpenAQ + ERA5 + CAMS + nguồn phụ) trong MongoDB.
2. Tự động crawl / upsert sau mỗi khoảng thời gian (mặc định 60 phút).
3. Lưu dự báo và metric của từng mô hình để heatmap, timeseries và so sánh trên web.

## Kiến trúc

```
OpenAQ S3/API ─┐
Open-Meteo ────┼─► crawl_scheduler ─► MongoDB ─► API đọc ─► Web viz
OpenWeather ───┘         │
                         ├─ observations_hourly
Model runners ───────────┼─ predictions_hourly
                         ├─ model_registry
                         └─ viz_snapshots
```

- File parquet/`data/` vẫn là lớp thí nghiệm local; MongoDB là lớp phục vụ sản phẩm web.
- Upsert theo khóa `(location_id, hour)` — chạy lại không tạo trùng.
- Nhãn chính thức vẫn chỉ lấy giờ `pm25_source = openaq`. Giờ bù model ghi rõ nguồn, không trộn khi chấm điểm.

## Collections

| Collection | Khóa chính logic | Vai trò |
| --- | --- | --- |
| `stations` | `location_id` | Metadata trạm, bbox Hà Nội |
| `observations_hourly` | `(location_id, hour)` | Lịch sử giờ đã chuẩn hóa |
| `crawl_runs` | `_id` | Nhật ký mỗi lần crawl |
| `model_registry` | `model_id` | Phiên bản mô hình + metric |
| `predictions_hourly` | `(model_id, location_id, target_hour)` | Dự báo t+1 cho viz |
| `viz_snapshots` | `(kind, key)` | Bundle sẵn cho frontend |

Chi tiết schema và index: `services/mongo/schema.py`.

## Chu kỳ crawl

| Tham số | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `CRAWL_INTERVAL_MINUTES` | `60` | Khoảng lặp scheduler |
| `CRAWL_LOOKBACK_HOURS` | `6` | Mỗi lần lấy lại N giờ gần nhất (chống trễ S3 ~72h) |
| `CRAWL_STATION_IDS` | 6 trạm six | Có thể thu hẹp 3 trạm train |

Luồng một lần chạy:

1. Ghi `crawl_runs` trạng thái `running`.
2. Lấy metadata trạm nếu thiếu.
3. Tải OpenAQ ngày thiếu / giờ mới; lấy weather + CAMS cùng cửa sổ.
4. Chuẩn hóa đơn vị, đổi ≤ −900 thành thiếu, **không** upsert giờ sentinel OpenAQ.
5. Upsert `observations_hourly`.
6. Đóng `crawl_runs` với thống kê.

OpenAQ archive S3 thường trễ ~72 giờ sau nửa đêm địa phương — scheduler giờ không kỳ vọng số “vừa đo xong” từ S3; API v3 / nguồn real-time dùng cho lớp hiện tại nếu cần.

## Dữ liệu mô hình cho web

Sau mỗi lần train/infer:

1. Upsert `model_registry` (tên, commit, metric test, feature list).
2. Ghi `predictions_hourly` theo từng trạm và `target_hour`.
3. (Tuỳ chọn) dựng `viz_snapshots`:
   - `station_timeseries`: 7 ngày PM2.5 quan sát + dự báo
   - `model_compare`: MAE/RMSE/skill theo mô hình
   - `city_latest`: điểm mới nhất theo trạm cho heatmap

Frontend chỉ đọc snapshot + query có index; không quét toàn bộ parquet.

## FastAPI + Vite dashboard

Chi tiết request/response: [`docs/api.md`](api.md).

| Endpoint | Mục đích |
| --- | --- |
| `GET /api/stations` | 6 trạm OpenAQ |
| `GET /api/observations` | Chuỗi PM thực tế |
| `GET /api/predictions` | Chuỗi `y_hat` theo model |
| `GET /api/models` | Registry + metric test |
| `GET /api/dashboard/latest` | PM hiện tại + t+1 theo model |
| `GET /api/dashboard/compare` | Bảng so sánh model |
| `GET /api/dashboard/timeseries` | Observed + predicted ghép cho chart |

Frontend nằm ở `web/` (port từ `dashboard_test`), proxy `/api/*` → FastAPI `:8000`.

## Chạy local

```bash
# 1) Mongo
docker compose -f docker-compose.mongo.yml up -d

# 2) Env
# MONGO_URI=mongodb://localhost:27017
# MONGO_DB=hanoi_aq

# 3) Index + import lịch sử + seed predictions
pip install -r requirements-mongo.txt
python -m services.mongo.ensure_indexes
python -m services.mongo.import_history --source data/interim/hourly_train_six_split_v2.parquet
python -m services.mongo.seed_predictions

# 4) API
uvicorn services.api.main:app --reload --port 8000

# 5) Web
cd web && npm install && npm run dev
# mở http://127.0.0.1:5173/ → #/app

# 6) Train compact live models (V1 recipe from other branches; weights not in git)
python -m services.mongo.train_live_models

# 7) Crawl quan sát + predict tới "now" rồi lặp mỗi 60 phút
python -m services.mongo.pipeline_scheduler --once --lookback-hours 48 --heavy
python -m services.mongo.pipeline_scheduler --interval-minutes 60 --lookback-hours 24 --heavy
```

Models phục vụ web theo giờ: `b0`, `b1`, `ridge_v1`, `lightgbm_v1`, `timesfm3`, `chronos2`.  
`lightgbm_v2` / `ensemble_v3` chỉ có metric registry (weights không commit trên branch gốc).

### Catch-up sau khi web/API down

Khi bật lại API hoặc mở dashboard:

1. FastAPI lifespan gọi `start_catchup_background` nếu `CATCHUP_ON_STARTUP=1`.
2. Web `Dashboard` gọi `POST /api/catchup` lúc load.
3. `pipeline_scheduler` cũng chạy catch-up trước vòng lặp 60 phút.

```bash
# Kiểm tra khoảng trống
python -m services.mongo.catchup --inspect-only
# Bù thủ công
python -m services.mongo.catchup --force
```

Biến môi trường: `CRAWL_INTERVAL_MINUTES`, `CRAWL_LOOKBACK_HOURS`, `PREDICT_MODELS`, `PREDICT_HEAVY`, `CATCHUP_ON_STARTUP`, `CATCHUP_MAX_HOURS=48`, `CATCHUP_STALE_MINUTES`.

## Bảo mật / git

- `.env` và Mongo volume không commit.
- Không lưu API key trong document.
- Raw CSV.gz vẫn có thể nằm `data/raw/` local; Mongo chỉ giữ bản đã chuẩn hóa.
- `web/node_modules/` không commit.
