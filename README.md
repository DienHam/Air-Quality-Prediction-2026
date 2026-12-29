# Dự báo PM2.5 Hà Nội (`t+1`)

Dashboard React/Vite cho 6 trạm OpenAQ tại Hà Nội, kèm pipeline crawl, huấn luyện và suy luận mô hình.

Mô hình chính trên web: **Ensemble V3** (`0.6053 × XGBoost_V3 + 0.3947 × CatBoost_V3`). Giao diện mặc định tiếng Việt, có chuyển English.

## Trạm

| Trạm | OpenAQ ID |
| --- | --- |
| Lưu Quang Vũ | 2161292 |
| Minh Khai | 2161306 |
| Nguyễn Văn Cừ | 4946811 |
| Nhân Chính | 4946812 |
| Đại học Bách khoa | 4946813 |
| Ocean Park | 6123215 |

Train chính thức dùng 3 trạm sạch: Nhân Chính, ĐH Bách khoa, Ocean Park.

## Chạy dashboard

Cần Node.js LTS và npm.

```bash
npm install
copy .env.example .env.local
```

Điền `GEMINI_API_KEY` trong `.env.local` nếu dùng chatbot, rồi:

```bash
npm run dev
```

Mở `http://localhost:5173/`. Hash routes: `#/` giới thiệu, `#/login`, `#/app` dashboard.

```bash
npm run lint
npm run build
npm run preview
```

## Dữ liệu và mô hình

1. Crawl / bù giờ thiếu: `scripts/recrawl_six_stations.py`, `scripts/backfill_openaq_api_recent.py`, `scripts/fill_missing_station_hours.py`
2. Xuất JSON web: `scripts/export_dashboard_data.py`, `scripts/export_dashboard_models.py`
3. Dự báo live từ trọng số đã lưu: `scripts/run_dashboard_live_forecasts.py`
4. Train cây: `scripts/train_xgboost.py`, `scripts/train_catboost.py`, `scripts/train_v2_lightgbm.py`
5. Train chuỗi / foundation: `scripts/train_sequence.py`, `scripts/foundation_ts/run_benchmark.py`

Trọng số V1–V3 nằm trong `models/`. LightGBM (`models/lgbm_v2.txt`) copy sau khi train hoặc chạy `scripts/restore_lgbm_v2.py`.

Khi một trạm thiếu số đo OpenAQ, dashboard lấy OpenWeather rồi CAMS. WAQI `iaqi.pm25` là AQI, không dùng làm µg/m³.

## MongoDB (tùy chọn)

Dashboard production đọc `public/data/*.json`. Mongo dùng cho pipeline local/Atlas:

```bash
docker compose -f docker-compose.mongo.yml up -d
pip install -r requirements-mongo.txt
python -m services.mongo.ensure_indexes
python -m services.mongo.pipeline_scheduler --interval-minutes 60
```

## Cấu trúc chính

- `src/` giao diện dashboard
- `api/chat.js` chatbot Vercel
- `scripts/` crawl, train, export
- `services/` Mongo crawl/predict
- `reports/` kết quả thí nghiệm theo từng nhóm mô hình
- `docs/` nguồn dữ liệu, split, API, Mongo

Không commit `.env`, `.env.local`, `catboost_info/`, `.vercel/`.
