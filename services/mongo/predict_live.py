"""Write live t+1 predictions into MongoDB from recent observations.

Runnable models:
  - b0 / b1 baselines
  - ridge_v1 / lightgbm_v1 (trained via train_live_models.py from V1 recipe)
  - timesfm3 / chronos2 zero-shot when PREDICT_HEAVY=1
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .client import get_db, ping
from .config import (
    CRAWL_LOOKBACK_HOURS,
    CRAWL_STATION_IDS,
    PREDICT_CONTEXT_HOURS,
    PREDICT_HEAVY,
    PREDICT_MODELS,
    ROOT,
)
from .schema import OBSERVATIONS, PREDICTIONS, STATIONS, VIZ_SNAPSHOTS
from .store_predictions import upsert_model, upsert_predictions

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
MODELS_DIR = ROOT / "models"
FEATURES = ["pm25_now", "pm25_lag1", "pm25_lag24", "wind_speed_10m"]

MODEL_META = {
    "b0": ("B0 Persistence", "baseline"),
    "b1": ("B1 Seasonal (t-23)", "baseline"),
    "timesfm3": ("TimesFM-3", "foundation"),
    "chronos2": ("Chronos-2", "foundation"),
    "ridge_v1": ("Ridge V1 (live)", "tree"),
    "lightgbm_v1": ("LightGBM V1 (live)", "tree"),
    "lightgbm_v2": ("LightGBM V2", "tree"),
    "ensemble_v3": ("Ensemble V3 (XGB+Cat)", "tree"),
}


def _station_ids(db) -> list[int]:
    ids = [int(x) for x in CRAWL_STATION_IDS]
    if ids:
        return ids
    return [int(s["location_id"]) for s in db[STATIONS].find({}, {"location_id": 1})]


def _load_series(db, location_id: int, hours: int) -> pd.DataFrame:
    end = datetime.now(TZ).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=max(hours + 48, 24 * 40))
    rows = list(
        db[OBSERVATIONS]
        .find(
            {"location_id": location_id, "hour": {"$gte": start}},
            {
                "_id": 0,
                "hour": 1,
                "pm25_train": 1,
                "pollutants.pm25": 1,
                "pm25_source": 1,
                "weather.wind_speed_10m": 1,
            },
        )
        .sort("hour", 1)
    )
    if not rows:
        return pd.DataFrame(columns=["hour", "pm25", "wind_speed_10m"])
    frame = pd.DataFrame(rows)
    frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert(TZ)
    pm = frame["pm25_train"]
    if "pollutants" in frame.columns:
        openaq = frame["pollutants"].apply(lambda x: (x or {}).get("pm25") if isinstance(x, dict) else None)
        pm = pm.fillna(openaq)
    frame["pm25"] = pd.to_numeric(pm, errors="coerce")
    wind = frame["weather"].apply(lambda x: (x or {}).get("wind_speed_10m") if isinstance(x, dict) else None) if "weather" in frame.columns else None
    frame["wind_speed_10m"] = pd.to_numeric(wind, errors="coerce") if wind is not None else np.nan
    return frame.dropna(subset=["pm25"]).sort_values("hour").reset_index(drop=True)


def _window_hours(series: pd.DataFrame, lookback: int) -> list[pd.Timestamp]:
    by_hour = {
        pd.Timestamp(h).tz_convert(TZ).floor("h"): True
        for h in series["hour"]
    }
    hours_sorted = sorted(by_hour)
    if not hours_sorted:
        return []
    recent = hours_sorted[-max(lookback, 1) :]
    archive_tip: list[pd.Timestamp] = []
    for i in range(len(hours_sorted) - 1, 0, -1):
        if (hours_sorted[i] - hours_sorted[i - 1]) > pd.Timedelta(hours=6):
            archive_tip = hours_sorted[max(0, i - max(lookback, 1)) : i]
            break
    return sorted(set(recent) | set(archive_tip))


def _baseline_frame(series: pd.DataFrame, lookback: int) -> dict[str, pd.DataFrame]:
    if series.empty:
        return {"b0": pd.DataFrame(), "b1": pd.DataFrame()}
    by_hour = {
        pd.Timestamp(h).tz_convert(TZ).floor("h"): float(v)
        for h, v in zip(series["hour"], series["pm25"])
        if v is not None and np.isfinite(v)
    }
    b0_rows, b1_rows = [], []
    for hour in _window_hours(series, lookback):
        pm25 = by_hour.get(hour)
        if pm25 is None:
            continue
        target = hour + pd.Timedelta(hours=1)
        b0_rows.append({"location_id": None, "hour": hour, "target_hour": target, "y_hat": float(pm25), "horizon_h": 1})
        seasonal = by_hour.get(hour - pd.Timedelta(hours=23))
        if seasonal is not None and np.isfinite(seasonal):
            b1_rows.append({"location_id": None, "hour": hour, "target_hour": target, "y_hat": float(seasonal), "horizon_h": 1})
    return {"b0": pd.DataFrame(b0_rows), "b1": pd.DataFrame(b1_rows)}


def _feature_rows(series: pd.DataFrame, lookback: int) -> pd.DataFrame:
    frame = series.copy()
    frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert(TZ).dt.floor("h")
    frame["pm25_now"] = frame["pm25"]
    frame["pm25_lag1"] = frame["pm25"].shift(1)
    frame["pm25_lag24"] = frame["pm25"].shift(24)
    keep = set(_window_hours(series, lookback))
    out = frame.loc[frame["hour"].isin(keep)].dropna(subset=FEATURES).copy()
    out["target_hour"] = out["hour"] + pd.Timedelta(hours=1)
    return out


@lru_cache(maxsize=1)
def _load_ridge():
    path = MODELS_DIR / "ridge_v1_live.joblib"
    if not path.exists():
        return None
    return joblib.load(path)


@lru_cache(maxsize=1)
def _load_lgbm():
    path = MODELS_DIR / "lgbm_v1_live.txt"
    if not path.exists():
        return None
    return lgb.Booster(model_file=str(path))


@lru_cache(maxsize=1)
def _load_timesfm():
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=1,
        device="cpu",
    )
    return TimesFM3Evaluator(config)


@lru_cache(maxsize=1)
def _load_chronos():
    from chronos import Chronos2Pipeline

    return Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")


def _predict_timesfm3(values: np.ndarray, context: int) -> float | None:
    try:
        evaluator = _load_timesfm()
        hist = values[-context:]
        if len(hist) < 24:
            return None
        outputs = list(
            evaluator.predict_batch(
                [hist.astype(np.float32)],
                horizon=1,
                return_quantiles=False,
                use_symmetric_averaging=False,
            )
        )
        forecast = np.asarray(outputs[0].forecast).reshape(-1)
        return float(forecast[0])
    except Exception:
        return None


def _predict_chronos2(values: np.ndarray, context: int) -> float | None:
    try:
        import torch

        pipeline = _load_chronos()
        hist = values[-context:]
        if len(hist) < 24:
            return None
        x = torch.full((1, 1, context), float("nan"), dtype=torch.float32)
        x[0, 0, -len(hist) :] = torch.tensor(hist, dtype=torch.float32)
        quantiles, mean = pipeline.predict_quantiles(x, prediction_length=1)
        arr = mean if mean is not None else quantiles[..., quantiles.shape[-1] // 2]
        return float(np.asarray(arr).reshape(-1)[-1])
    except Exception:
        return None


def _score_tree(model_id: str, feat_frame: pd.DataFrame) -> pd.DataFrame:
    if feat_frame.empty:
        return pd.DataFrame()
    if model_id == "ridge_v1":
        bundle = _load_ridge()
        if bundle is None:
            return pd.DataFrame()
        resid = bundle["pipeline"].predict(feat_frame[FEATURES])
    elif model_id == "lightgbm_v1":
        booster = _load_lgbm()
        if booster is None:
            return pd.DataFrame()
        resid = booster.predict(feat_frame[FEATURES])
    else:
        return pd.DataFrame()
    out = feat_frame[["hour", "target_hour", "pm25_now"]].copy()
    out["y_hat"] = out["pm25_now"].to_numpy(float) + np.asarray(resid, dtype=float)
    out["horizon_h"] = 1
    out["location_id"] = None
    return out[["location_id", "hour", "target_hour", "y_hat", "horizon_h"]]


def _ensure_registry(models: list[str]) -> None:
    now = datetime.now(timezone.utc)
    for model_id in models:
        display, family = MODEL_META.get(model_id, (model_id, "unknown"))
        upsert_model(
            {
                "model_id": model_id,
                "display_name": display,
                "family": family,
                "is_active": True,
                "created_at": now,
            }
        )


def write_city_latest(model_id: str = "b0") -> None:
    db = get_db()
    stations = list(db[STATIONS].find({"active": {"$ne": False}}, {"_id": 0}))
    payload = []
    for station in stations:
        lid = int(station["location_id"])
        obs = db[OBSERVATIONS].find_one({"location_id": lid}, sort=[("hour", -1)])
        pred = None
        if obs and obs.get("hour") is not None:
            pred = db[PREDICTIONS].find_one(
                {"model_id": model_id, "location_id": lid, "hour": obs["hour"]},
            )
        if pred is None:
            pred = db[PREDICTIONS].find_one(
                {"model_id": model_id, "location_id": lid},
                sort=[("target_hour", -1)],
            )
        payload.append(
            {
                "location_id": lid,
                "name": station.get("name"),
                "lat": station.get("lat"),
                "lon": station.get("lon"),
                "pm25": None if obs is None else obs.get("pm25_train"),
                "hour": None if obs is None else obs.get("hour"),
                "y_hat": None if pred is None else pred.get("y_hat"),
                "target_hour": None if pred is None else pred.get("target_hour"),
            }
        )
    doc = {
        "kind": "city_latest",
        "key": "current",
        "payload": {"model_id": model_id, "stations": payload},
        "generated_at": datetime.now(timezone.utc),
    }
    db[VIZ_SNAPSHOTS].update_one({"kind": doc["kind"], "key": doc["key"]}, {"$set": doc}, upsert=True)


def run_predict_once(
    models: list[str] | None = None,
    lookback_hours: int | None = None,
    heavy: bool | None = None,
) -> dict:
    ping()
    db = get_db()
    models = list(models or PREDICT_MODELS)
    lookback_hours = int(lookback_hours or max(CRAWL_LOOKBACK_HOURS, 24))
    heavy = PREDICT_HEAVY if heavy is None else heavy
    _ensure_registry(models)

    run_id = f"live-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
    counts: dict[str, int] = {}
    errors: list[dict] = []

    for location_id in _station_ids(db):
        try:
            series = _load_series(db, location_id, max(PREDICT_CONTEXT_HOURS, lookback_hours + 48))
            if series.empty:
                continue

            baselines = _baseline_frame(series, lookback_hours)
            for model_id in ("b0", "b1"):
                if model_id not in models:
                    continue
                frame = baselines[model_id].copy()
                if frame.empty:
                    counts[model_id] = counts.get(model_id, 0)
                    continue
                frame["location_id"] = location_id
                counts[model_id] = counts.get(model_id, 0) + upsert_predictions(frame, model_id, run_id=run_id)

            feat_frame = _feature_rows(series, lookback_hours)
            for model_id in ("ridge_v1", "lightgbm_v1"):
                if model_id not in models:
                    continue
                scored = _score_tree(model_id, feat_frame)
                if scored.empty:
                    errors.append({"location_id": location_id, "model": model_id, "error": "artifact_missing_or_empty"})
                    continue
                scored["location_id"] = location_id
                counts[model_id] = counts.get(model_id, 0) + upsert_predictions(scored, model_id, run_id=run_id)

            if heavy:
                values = series["pm25"].to_numpy(dtype=float)
                # Score the last few hours only (heavy models).
                tail = series.tail(min(3, len(series)))
                for hour, hist_end in zip(tail["hour"], range(len(series) - len(tail) + 1, len(series) + 1)):
                    hist = values[:hist_end]
                    target = pd.Timestamp(hour).tz_convert(TZ).floor("h") + pd.Timedelta(hours=1)
                    issue = pd.Timestamp(hour).tz_convert(TZ).floor("h")
                    for model_id, fn in (("timesfm3", _predict_timesfm3), ("chronos2", _predict_chronos2)):
                        if model_id not in models:
                            continue
                        y_hat = fn(hist, PREDICT_CONTEXT_HOURS)
                        if y_hat is None or not np.isfinite(y_hat):
                            errors.append({"location_id": location_id, "model": model_id, "error": "predict_failed"})
                            continue
                        frame = pd.DataFrame(
                            [
                                {
                                    "location_id": location_id,
                                    "hour": issue,
                                    "target_hour": target,
                                    "y_hat": float(y_hat),
                                    "horizon_h": 1,
                                }
                            ]
                        )
                        counts[model_id] = counts.get(model_id, 0) + upsert_predictions(frame, model_id, run_id=run_id)
        except Exception as exc:
            errors.append({"location_id": location_id, "error": str(exc)})

    preferred = next((m for m in ("timesfm3", "lightgbm_v1", "b0") if m in models), models[0] if models else "b0")
    write_city_latest(preferred)
    out = {
        "status": "ok" if not errors else "partial",
        "run_id": run_id,
        "models": models,
        "heavy": heavy,
        "predictions_upserted": counts,
        "errors": errors,
    }
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default=",".join(PREDICT_MODELS), help="Comma-separated model ids")
    parser.add_argument("--lookback-hours", type=int, default=None)
    parser.add_argument("--heavy", action="store_true", help="Enable timesfm3/chronos2 live inference")
    args = parser.parse_args()
    run_predict_once(
        models=[m.strip() for m in args.models.split(",") if m.strip()],
        lookback_hours=args.lookback_hours,
        heavy=True if args.heavy else None,
    )


if __name__ == "__main__":
    main()
