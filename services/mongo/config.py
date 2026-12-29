"""Mongo and crawl settings from environment / .env."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_dotenv()

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.environ.get("MONGO_DB", "hanoi_aq")
CRAWL_INTERVAL_MINUTES = int(os.environ.get("CRAWL_INTERVAL_MINUTES", "60"))
CRAWL_LOOKBACK_HOURS = int(os.environ.get("CRAWL_LOOKBACK_HOURS", "6"))
CRAWL_STATION_IDS = [
    int(x)
    for x in os.environ.get(
        "CRAWL_STATION_IDS",
        "2161292,2161306,4946811,4946812,4946813,6123215",
    ).split(",")
    if x.strip()
]
SENTINEL_MAX = -900.0

# After each crawl, write t+1 predictions for these model_ids into predictions_hourly.
PREDICT_MODELS = [
    x.strip()
    for x in os.environ.get(
        "PREDICT_MODELS",
        "b0,b1,ridge_v1,lightgbm_v1,timesfm3,chronos2",
    ).split(",")
    if x.strip()
]
PREDICT_CONTEXT_HOURS = int(os.environ.get("PREDICT_CONTEXT_HOURS", "168"))
# 1 = also run heavy zero-shot models (timesfm3/chronos2) when listed in PREDICT_MODELS
PREDICT_HEAVY = os.environ.get("PREDICT_HEAVY", "1").strip() in {"1", "true", "True", "yes"}

# Hourly infer (Atlas predict trigger → worker)
PREDICT_MODEL_ID = os.environ.get("PREDICT_MODEL_ID", "lightgbm_v2")
PREDICT_MODEL_IDS = [
    x.strip()
    for x in os.environ.get("PREDICT_MODEL_IDS", "lightgbm_v2,chronos2,timesfm3").split(",")
    if x.strip()
]
PREDICT_MODEL_PATH = Path(
    os.environ.get("PREDICT_MODEL_PATH", str(ROOT / "models" / "lgbm_v2.txt"))
)
PREDICT_META_PATH = Path(
    os.environ.get("PREDICT_META_PATH", str(ROOT / "models" / "lgbm_meta.json"))
)
PREDICT_LOOKBACK_HOURS = int(os.environ.get("PREDICT_LOOKBACK_HOURS", "200"))
PREDICT_META_KEY = os.environ.get("PREDICT_META_KEY", "LightGBM_V2")
FOUNDATION_CONTEXT_LENGTH = int(os.environ.get("FOUNDATION_CONTEXT_LENGTH", "168"))
FOUNDATION_DEVICE = os.environ.get("FOUNDATION_DEVICE", "cpu")
FOUNDATION_BATCH_SIZE = int(os.environ.get("FOUNDATION_BATCH_SIZE", "8"))
JOBS_SHARED_SECRET = os.environ.get("JOBS_SHARED_SECRET", "")
