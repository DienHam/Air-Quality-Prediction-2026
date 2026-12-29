# Atlas schedulers — crawl + prediction

Atlas App Services **Scheduled Triggers** only run JavaScript. Heavy crawl/infer stays on a Python worker; Triggers call it over HTTPS.

```
Atlas Trigger crawl_hourly  ──POST /jobs/crawl──►  Python worker ──► MongoDB Atlas
Atlas Trigger predict_hourly ─POST /jobs/predict►  Python worker ──► predictions_hourly
                                              ├─ lightgbm_v2
                                              ├─ chronos2 (zero-shot)
                                              └─ timesfm3 (zero-shot)
```

Stub files: [`atlas/`](../atlas/).

## Prerequisites

1. MongoDB Atlas cluster; set `MONGO_URI=mongodb+srv://...` and `MONGO_DB=hanoi_aq`.
2. Indexes + optional history import (see [`docs/mongodb-pipeline.md`](mongodb-pipeline.md)):

```bash
pip install -r requirements-mongo.txt -r requirements-jobs.txt
# Optional Chronos-2 + TimesFM-3 (HF weights; TimesFM-3 non-commercial):
pip install -r requirements-foundation-live.txt
python -m services.mongo.ensure_indexes
# optional:
# python -m services.mongo.import_history --source data/interim/hourly_train_six_split.parquet
```

3. Locked LightGBM V2 artifacts (one-time, after train on `feature/v1-linear-v2-lightgbm`):

```text
models/lgbm_v2.txt
models/lgbm_meta.json   # copy from reports/v1_v2_lgbm/lgbm_meta.json or models/lgbm_meta.example.json shape
```

Chronos-2 / TimesFM-3 need **no local train artifact** — first predict downloads HF checkpoints. Need ~168h `pm25_train` history per station in Mongo (import history or long crawl).

4. Worker env (see [`.env.example`](../.env.example)):

```env
MONGO_URI=mongodb+srv://...
MONGO_DB=hanoi_aq
JOBS_SHARED_SECRET=long-random-string
OPENWEATHER_API_KEY=   # optional for crawl fill
PREDICT_MODEL_IDS=lightgbm_v2,chronos2,timesfm3
PREDICT_MODEL_PATH=models/lgbm_v2.txt
PREDICT_META_PATH=models/lgbm_meta.json
PREDICT_LOOKBACK_HOURS=200
FOUNDATION_CONTEXT_LENGTH=168
FOUNDATION_DEVICE=cpu
```

LightGBM-only worker: `PREDICT_MODEL_IDS=lightgbm_v2`.

## Run the worker

```bash
uvicorn services.jobs.app:app --host 0.0.0.0 --port 8080
```

Smoke test (worker must be reachable; use ngrok/cloudflared for Atlas):

```bash
curl -s http://127.0.0.1:8080/health
curl -s -X POST http://127.0.0.1:8080/jobs/crawl \
  -H "Authorization: Bearer $JOBS_SHARED_SECRET"
curl -s -X POST http://127.0.0.1:8080/jobs/predict \
  -H "Authorization: Bearer $JOBS_SHARED_SECRET"
```

Or without HTTP:

```bash
python -m services.mongo.crawl_scheduler --once
python -m services.mongo.infer_dispatch
# LightGBM only:
python -m services.mongo.infer_hourly
```

## Enable Atlas App Services

1. Create an **App Services** app linked to the Atlas cluster.
2. **Values** (mark secret as secret):
   - `JOBS_BASE_URL` — public HTTPS base of the worker (no trailing slash), e.g. `https://aq-worker.example.com`
   - `JOBS_SHARED_SECRET` — same as worker `.env`
3. Create functions from:
   - [`atlas/functions/invokeCrawl.js`](../atlas/functions/invokeCrawl.js)
   - [`atlas/functions/invokePredict.js`](../atlas/functions/invokePredict.js)
4. Create **Scheduled Triggers** (or import JSON from [`atlas/triggers/`](../atlas/triggers/)):

| Trigger | Cron (UTC) | Function |
| --- | --- | --- |
| `crawl_hourly` | `0 * * * *` | `invokeCrawl` |
| `predict_hourly` | `10 * * * *` | `invokePredict` |

5. Enable both triggers. Confirm runs in App Services logs and `crawl_runs` / `predictions_hourly` in Mongo.

Predict is offset **10 minutes** after crawl so weather/CAMS upserts land before feature build.

## Notes

- OpenAQ S3 history remains ~72h delayed; hourly crawl prioritizes Open-Meteo weather/CAMS (+ optional OWM). Official OpenAQ labels still come from bulk import/backfill.
- `/jobs/predict` soft-fails per model: missing LightGBM file or HF package yields `status=partial` with `errors[]`; other models still upsert.
- Predictions are keyed by `model_id` (`lightgbm_v2`, `chronos2`, `timesfm3`) in `predictions_hourly`.
- TimesFM-3.0 weights are **non-commercial** — confirm license before production.
- Do not put API keys in Atlas function source — only Values/Secrets and worker `.env`.
- Local APScheduler (`python -m services.mongo.crawl_scheduler` without `--once`) is optional when Atlas Triggers are the clock; avoid running both against the same DB unless you accept duplicate upserts.
