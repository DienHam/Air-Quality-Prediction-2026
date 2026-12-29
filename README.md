# Dự báo PM2.5 Hà Nội (`t+1`)

Đồ án dự báo nồng độ PM2.5 giờ tiếp theo tại 6 trạm OpenAQ ở Hà Nội, đơn vị **µg/m³**. Kết quả dùng cho cảnh báo ngắn hạn.

Repo gồm dashboard React/Vite, pipeline crawl/bù dữ liệu, script train–đánh giá mô hình, và lớp MongoDB tùy chọn.

Mô hình mặc định trên web: **Ensemble V3** (`0.6053 × XGBoost_V3 + 0.3947 × CatBoost_V3`). Trên test OpenAQ-strict (`n = 4.424`): MAE **5.57**, RMSE **8.01**, skill so với persistence **+29.3%**.

Giao diện mặc định tiếng Việt, có nút chuyển English.

Production: [https://web-ten-zeta-49.vercel.app](https://web-ten-zeta-49.vercel.app)

## Trạm

| Trạm | OpenAQ ID | Vai trò |
| --- | --- | --- |
| Lưu Quang Vũ | 2161292 | Kiểm thử zero-shot |
| Minh Khai | 2161306 | Kiểm thử zero-shot |
| Nguyễn Văn Cừ | 4946811 | Kiểm thử zero-shot |
| Nhân Chính | 4946812 | Train 3 trạm sạch |
| Đại học Bách khoa | 4946813 | Train 3 trạm sạch |
| Ocean Park | 6123215 | Train 3 trạm sạch |

Múi giờ dữ liệu: `Asia/Ho_Chi_Minh`.

## Dashboard

Hash routes:

- `#/` trang giới thiệu
- `#/login` đăng nhập demo (tài khoản lưu trên trình duyệt) hoặc vào với tư cách khách
- `#/app` bảng theo dõi

Các trang trong dashboard: Tổng quan, Bản đồ, Trạm, Không khí, Dự báo, Mô hình, Lịch sử. Có chatbot Gemini, vị trí người dùng, bản đồ nhiệt MapLibre/Leaflet.

Dashboard đọc JSON tĩnh trong `public/data/`:

- `stations.json` metadata trạm và giờ chốt `asOf`
- `air.json` chuỗi giờ 30 ngày
- `models.json` metric test và dự báo `t+1`

Khi một trạm thiếu số đo OpenAQ, giờ hiển thị lấy OpenWeather, rồi CAMS. Cột nguồn trên trang Trạm ghi rõ nguồn từng giờ. WAQI `iaqi.pm25` là chỉ số AQI.

Trang Lịch sử và Dự báo chọn được mô hình. Picker web hiện các mô hình đã xuất metric, gồm Ensemble V3, cây V3, LightGBM, foundation models và chuỗi V4 (LSTM / N-BEATS / TFT).

## Yêu cầu

- Node.js LTS và npm
- Python 3.11+ nếu chạy crawl, train hoặc Mongo
- Git
- Docker nếu chạy Mongo local

```bash
node -v
npm -v
python --version
git --version
```

## Chạy dashboard

```bash
git clone https://github.com/DienHam/Air-Quality-Prediction-2026.git
cd Air-Quality-Prediction-2026
npm install
```

Sao chép biến môi trường:

```bash
copy .env.example .env
copy .env.example .env.local
```

Trên macOS/Linux dùng `cp` thay cho `copy`. Điền `GEMINI_API_KEY` trong `.env.local` nếu dùng chatbot. Key lấy tại [Google AI Studio](https://aistudio.google.com/apikey).

```bash
npm run dev
```

Mở [http://localhost:5173/](http://localhost:5173/).

```bash
npm run lint
npm run build
npm run preview
```

## Biến môi trường

Mẫu nằm trong `.env.example`. Giữ `.env` và `.env.local` trên máy local.

| Biến | Dùng cho |
| --- | --- |
| `GEMINI_API_KEY` | Chatbot local (`.env.local`) và Vercel |
| `GEMINI_MODEL` | Mặc định `gemini-3.5-flash-lite` |
| `OPENAQ_API_KEY` | Metadata và API OpenAQ v3 |
| `OPENWEATHER_API_KEY` | Bù giờ thiếu theo lat/lon trạm |
| `WAQI_TOKEN` | Bản đồ/AQI demo |
| `MONGO_URI`, `MONGO_DB` | Pipeline Mongo tùy chọn |

Google Air Quality và IQAir chỉ cần khi bật các nguồn đó.

## Cập nhật dữ liệu web

Cài dependency crawl:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Trên macOS/Linux: `source .venv/bin/activate`.

Chuỗi cập nhật dashboard:

```bash
python scripts/recrawl_six_stations.py
python scripts/backfill_openaq_api_recent.py
python scripts/fill_gaps_alt_sources.py
python scripts/fill_missing_station_hours.py
python scripts/export_dashboard_data.py
python scripts/run_dashboard_live_forecasts.py
python scripts/export_dashboard_models.py
```

- `recrawl_six_stations.py` lấy OpenAQ S3 + thời tiết/CAMS Open-Meteo
- `backfill_openaq_api_recent.py` bù giờ OpenAQ khi kho S3 còn chậm
- `fill_missing_station_hours.py` ghi `data/interim/hourly_dashboard.parquet` cho giờ hiển thị
- `export_dashboard_data.py` xuất `public/data/air.json` và `stations.json`
- `run_dashboard_live_forecasts.py` suy luận từ trọng số đã lưu
- `export_dashboard_models.py` xuất `public/data/models.json`

Nhãn train/chấm điểm chính vẫn là giờ OpenAQ. Giờ bù chỉ phục vụ hiển thị và đặc trưng live, luôn gắn nguồn.

## Huấn luyện mô hình

```bash
pip install -r requirements-ml.txt
pip install -r requirements-v1-v2-lgbm.txt
```

Pipeline cây chính thức:

```bash
python scripts/run_all.py
```

`run_all.py` chạy baseline, XGBoost, CatBoost và báo cáo ensemble. Các nhóm khác:

| Nhóm | Script | Báo cáo |
| --- | --- | --- |
| Baseline / V1 Ridge | `scripts/train_baselines.py` | `reports/models/`, `reports/baselines_v2/` |
| V1 Linear + LightGBM V2 | `scripts/run_v1_v2_lgbm.py` | `reports/v1_v2_lgbm/` |
| V3 clean | `scripts/clean_1_linear.py`, `clean_2_lgbm.py`, `clean_3_eval_test.py` | `reports/v3_clean/` |
| Chuỗi V4 | `scripts/train_sequence.py`, `eval_sequence.py` | `reports/models/` |
| Foundation models | `scripts/foundation_ts/run_benchmark.py` | `reports/foundation-ts/` |

Split thời gian dùng chung: train đến 2026-07-22, valid đến 2026-09-23, test đến 2026-11-25. Chi tiết: [`docs/splits-v2.md`](docs/splits-v2.md), [`docs/mo-hinh-va-quy-trinh-train.md`](docs/mo-hinh-va-quy-trinh-train.md), [`reports/branch-model-training.md`](reports/branch-model-training.md).

Trọng số XGBoost/CatBoost V1–V3 nằm trong `models/`. LightGBM `models/lgbm_v2.txt` được gitignore; khôi phục bằng:

```bash
python scripts/restore_lgbm_v2.py
```

## MongoDB (tùy chọn)

Dashboard production đọc `public/data/*.json`. Mongo dùng khi chạy crawl/predict định kỳ hoặc API local.

```bash
docker compose -f docker-compose.mongo.yml up -d
pip install -r requirements-mongo.txt
pip install -r requirements-jobs.txt
python -m services.mongo.ensure_indexes
python -m services.mongo.import_history
python scripts/start_serving.py --with-pipeline
```

API local: `http://127.0.0.1:8000`. Tài liệu: [`docs/mongodb-pipeline.md`](docs/mongodb-pipeline.md), [`docs/api.md`](docs/api.md), [`docs/atlas-schedulers.md`](docs/atlas-schedulers.md).

Foundation live (Chronos-2, TimesFM-3) cài thêm `requirements-foundation-live.txt`. TimesFM-3 có giấy phép phi thương mại.

## Deploy Vercel

Root directory là thư mục gốc repo. Biến cần trên Vercel: `GEMINI_API_KEY`.

```bash
npx vercel login
npx vercel --prod
```

Chi tiết: [`docs/vercel-deploy.md`](docs/vercel-deploy.md).

## Cấu trúc repo

```text
src/                 giao diện dashboard
api/chat.js          chatbot Vercel
server/chatCore.js   logic Gemini dùng chung local/Vercel
public/data/         JSON dashboard
scripts/             crawl, train, export, live infer
services/            Mongo crawl/predict và FastAPI
models/              trọng số V1–V3
data/interim/        bảng giờ đã crawl
reports/             metric và hình thí nghiệm
docs/                nguồn dữ liệu, split, API, Mongo
atlas/               trigger crawl/predict
```

## Tài liệu

- [`docs/nguon-du-lieu.md`](docs/nguon-du-lieu.md) — nguồn nhãn, đặc trưng, bản đồ
- [`docs/plan-crawl.md`](docs/plan-crawl.md) — kế hoạch crawl
- [`docs/nguon-bo-sung.md`](docs/nguon-bo-sung.md) — nguồn bù giờ thiếu
- [`docs/foundation-ts-benchmark.md`](docs/foundation-ts-benchmark.md) — foundation models
- [`docs/giai-thich-thuat-toan-v4.md`](docs/giai-thich-thuat-toan-v4.md) — LSTM / TFT / N-BEATS
- [`models/README.md`](models/README.md) — trọng số XGBoost & CatBoost

## File giữ local

`.env`, `.env.local`, `.venv/`, `node_modules/`, `dist/`, `data/raw/`, `catboost_info/`, `.vercel/`, `models/*.txt`, `models/lgbm_meta.json`.

## License

MIT. Xem [`LICENSE`](LICENSE).
