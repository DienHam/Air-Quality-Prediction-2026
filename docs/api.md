# API Reference — Hanoi Air Quality Dashboard

Base URL:

| Môi trường | Base |
| --- | --- |
| Local FastAPI | `http://127.0.0.1:8000` |
| Local Vite (proxy) | `http://127.0.0.1:5173` → proxy `/api` sang FastAPI |
| Vercel production | `https://web-ten-zeta-49.vercel.app` |

Timezone trả về: **Asia/Ho_Chi_Minh** (`+07:00`) cho các field giờ (naive Mongo wall-time được format ISO có offset).

Nguồn dữ liệu đọc: **MongoDB** (`MONGO_URI`, `MONGO_DB=hanoi_aq`).  
Crawl / predict live **không** chạy trong Vercel — chỉ trên worker local (`pipeline_scheduler`).

---

## Kiến trúc nhanh

```
Open-Meteo / OpenWeather / OpenAQ
        │
        ▼
pipeline_scheduler (local) ──► MongoDB Atlas
        │                         │
   crawl + predict                │
                                  ▼
                    FastAPI (local)  hoặc  Vercel serverless
                                  │
                                  ▼
                              Web (Vite)
```

| Nhóm endpoint | FastAPI local | Vercel serverless |
| --- | --- | --- |
| Health / stations / models / dashboard | Có | Dashboard production đọc `public/data/*.json` |
| `/api/observations`, `/api/predictions` | Có | Chưa có (dùng dashboard) |
| `POST /api/catchup` thật | Có (chạy crawl+predict) | Read-only / skip |
| `POST /api/chat` | Có (nếu mount) | Có (Gemini) |

---

## Auth

Hiện **không** yêu cầu API key cho các endpoint đọc dashboard.  
`POST /api/chat` dùng `GEMINI_API_KEY` phía server (không lộ ra browser).

---

## Endpoints

### `GET /api/health`

Ping Mongo + đếm collection (ước lượng trên Vercel).

**Response 200**

```json
{
  "ok": true,
  "stations": 6,
  "observations": 60915,
  "predictions": 28740,
  "models": 10,
  "runtime": "vercel"
}
```

FastAPI local thêm field catch-up: `catchup_needed`, `catchup_running`, `gap_hours`, `latest_observation`.

**Response 503** — không kết nối được Mongo.

---

### `GET /api/stations`

Danh sách trạm.

| Query | Type | Default | Mô tả |
| --- | --- | --- | --- |
| `active_only` | bool | `true` (FastAPI) | Chỉ trạm `active` |

**Response 200** — mảng object:

```json
[
  {
    "location_id": 4946813,
    "name": "DHBK",
    "lat": 21.0052,
    "lon": 105.8418,
    "lng": 105.8418,
    "active": true,
    "in_train": true,
    "provider": "Hanoi Air Quality Monitoring Network"
  }
]
```

---

### `GET /api/models`

Registry mô hình + metric offline (nếu đã seed).

| Query | Type | Default |
| --- | --- | --- |
| `active_only` | bool | `false` |

**Response 200** — mảng:

```json
[
  {
    "model_id": "timesfm3",
    "display_name": "TimesFM-3",
    "family": "foundation",
    "is_active": true,
    "metrics": {
      "mae": 5.7092,
      "rmse": 8.2774,
      "skill_vs_b0": 0.275,
      "test_openaq_strict": { "mae": 5.7092, "rmse": 8.2774, "skill_vs_b0": 0.275, "n": 4424 }
    }
  }
]
```

`model_id` dùng cho dashboard: `b0`, `b1`, `ridge_v1`, `lightgbm_v1`, `timesfm3`, `chronos2`, …

---

### `GET /api/dashboard/latest`

Điểm mới nhất theo trạm + dự báo giờ tới của một model (heatmap / city average).

| Query | Type | Default |
| --- | --- | --- |
| `model_id` | string | `lightgbm_v1` (FastAPI) / theo client |

**Response 200**

```json
{
  "model_id": "timesfm3",
  "generated_at": "2026-12-09T14:00:00+07:00",
  "city": { "avg25": 18.1, "avgNext": 19.6, "n_stations": 6 },
  "stations": [
    {
      "id": 4946813,
      "location_id": 4946813,
      "name": "DHBK",
      "lat": 21.0052,
      "lng": 105.8418,
      "hour": "2026-12-09T05:00:00+07:00",
      "pm25": 23.54,
      "pm10": 31.9,
      "pm25_source": "openweather",
      "nextHourPM25": 24.19,
      "prediction_target_hour": "2026-12-09T06:00:00+07:00",
      "in_train": true
    }
  ]
}
```

---

### `GET /api/dashboard/timeseries`

Chuỗi quan sát + predict ghép theo giờ cho một trạm.

| Query | Type | Default | Mô tả |
| --- | --- | --- | --- |
| `location_id` | int | **bắt buộc** | ID trạm OpenAQ |
| `model_id` | string | `lightgbm_v1` | Model predict |
| `hours` | int | `168` | Cửa sổ giờ (clamp hợp lý) |

**Response 200**

```json
{
  "station": { "location_id": 4946813, "name": "DHBK" },
  "model_id": "lightgbm_v1",
  "hours": 48,
  "points": [
    {
      "hour": "2026-12-09T05:00:00+07:00",
      "observed": 23.54,
      "pm10": 31.9,
      "source": "openweather",
      "predicted": 24.19,
      "predicted_for": "2026-12-09T06:00:00+07:00"
    }
  ],
  "n_predictions": 48
}
```

Điểm forecast (chưa có quan sát) có thể kèm `isForecast: true`.

---

### `GET /api/dashboard/compare`

So sánh metric các model (từ `viz_snapshots` hoặc fallback `model_registry`).

**Response 200**

```json
{
  "kind": "model_compare",
  "key": "registry",
  "payload": {
    "metrics": [
      { "model_id": "timesfm3", "display_name": "TimesFM-3", "family": "foundation", "mae": 5.71, "rmse": 8.28, "skill_vs_b0": 0.275, "n": 4424 }
    ]
  },
  "generated_at": "2026-12-09T14:00:00+07:00"
}
```

---

### `GET /api/observations` *(FastAPI only)*

Chuỗi quan sát thô theo trạm.

| Query | Type | Default |
| --- | --- | --- |
| `location_id` | int | bắt buộc |
| `from` | ISO datetime | optional |
| `to` | ISO datetime | optional |
| `limit` | int | `2000` (max 10000) |

**Response 200:** `{ "station": {...}, "points": [ { hour, pm25, pm25_openaq, pm10, source, temperature_2m, wind_speed_10m } ] }`

---

### `GET /api/predictions` *(FastAPI only)*

Chuỗi dự báo theo model.

| Query | Type | Default |
| --- | --- | --- |
| `model_id` | string | bắt buộc |
| `location_id` | int | optional |
| `from` / `to` | ISO | filter `target_hour` |
| `limit` | int | `2000` |

**Response 200:** mảng document `predictions_hourly` (có `y_hat`, `hour`, `target_hour`, …).

---

### `GET /api/catchup`

Trạng thái khoảng trống dữ liệu / catch-up.

**FastAPI:** trả `inspect_gap` (needed, gap_hours, latest_observation, running, …).  
**Vercel:** read-only — `needed: false`, `runtime: "vercel"`, `max_hours: 48`, kèm `latest_observation` nếu đọc được Mongo.

---

### `POST /api/catchup`

| Query | Type | Default | Mô tả |
| --- | --- | --- | --- |
| `force` | bool | `false` | Bắt buộc chạy dù gap nhỏ |
| `background` | bool | `true` | Chạy nền (FastAPI) |

**FastAPI:** kích hoạt crawl + predict bù (max `CATCHUP_MAX_HOURS=48`).  
**Vercel:** `{ "status": "skipped", "reason": "vercel_readonly", ... }` — phải chạy worker:

```bash
python -m services.mongo.pipeline_scheduler --interval-minutes 60 --lookback-hours 24 --heavy
# hoặc một lần
python -m services.mongo.catchup --force
```

---

### `POST /api/chat`

Chatbot (Gemini). Body JSON tùy `server/chatCore.js` (thường có `messages` / context dashboard).

| Env | Bắt buộc |
| --- | --- |
| `GEMINI_API_KEY` | Có |
| `GEMINI_MODEL` | Không |

Rate-limit best-effort trên Vercel: ~30 req/phút/IP.

---

## Mã lỗi thường gặp

| HTTP | Khi nào |
| --- | --- |
| 400 | Thiếu `location_id` / JSON chat lỗi |
| 405 | Sai method (chat chỉ POST) |
| 429 | Rate limit chat |
| 503 | Mongo không reach (URI local trên Vercel, IP Atlas chưa whitelist, TLS) |

---

## Biến môi trường API

| Key | Dùng cho |
| --- | --- |
| `MONGO_URI` | Atlas `mongodb+srv://...` (Vercel + local serving) |
| `MONGO_DB` | `hanoi_aq` |
| `CATCHUP_MAX_HOURS` | `48` |
| `CATCHUP_ON_STARTUP` | FastAPI/worker auto catch-up |
| `PREDICT_MODELS` | `b0,b1,ridge_v1,lightgbm_v1,timesfm3,chronos2` |
| `PREDICT_HEAVY` | `1` = chạy TimesFM/Chronos live |
| `GEMINI_API_KEY` | Chat |

Chi tiết deploy: `docs/vercel-deploy.md`.  
Pipeline crawl/predict: `docs/mongodb-pipeline.md`.

---

## Ví dụ curl

```bash
curl -s https://web-ten-zeta-49.vercel.app/api/health
curl -s "https://web-ten-zeta-49.vercel.app/api/dashboard/latest?model_id=timesfm3"
curl -s "https://web-ten-zeta-49.vercel.app/api/dashboard/timeseries?location_id=4946813&model_id=lightgbm_v1&hours=48"

# Local FastAPI
curl -s "http://127.0.0.1:8000/api/observations?location_id=4946813&limit=24"
curl -s -X POST "http://127.0.0.1:8000/api/catchup?force=true&background=true"
```

Chatbot production: `POST /api/chat` (`api/chat.js`).
