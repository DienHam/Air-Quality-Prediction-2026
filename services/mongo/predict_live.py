"""Write live t+1 predictions into MongoDB from recent observations.

Default models (fast):
  - b0: persistence PM(t)
  - b1: seasonal PM(t-23)

Optional heavy models (PREDICT_HEAVY=1 and listed in PREDICT_MODELS):
  - timesfm3 / chronos2 zero-shot on the last PREDICT_CONTEXT_HOURS
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .client import get_db, ping
from .config import (
    CRAWL_LOOKBACK_HOURS,
    CRAWL_STATION_IDS,
    PREDICT_CONTEXT_HOURS,
    PREDICT_HEAVY,
    PREDICT_MODELS,
)
from .schema import OBSERVATIONS, STATIONS, VIZ_SNAPSHOTS
from .store_predictions import upsert_model, upsert_predictions

TZ = ZoneInfo("Asia/Ho_Chi_Minh")


def _station_ids(db) -> list[int]:
    ids = [int(x) for x in CRAWL_STATION_IDS]
    if ids:
        return ids
    return [int(s["location_id"]) for s in db[STATIONS].find({}, {"location_id": 1})]


def _load_series(db, location_id: int, hours: int) -> pd.DataFrame:
    # Pull a long tail so seasonal lag-23 still resolves across archive + recent crawl gaps.
    end = datetime.now(TZ).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=max(hours + 48, 24 * 40))
    rows = list(
        db[OBSERVATIONS]
        .find(
            {"location_id": location_id, "hour": {"$gte": start}},
            {"_id": 0, "hour": 1, "pm25_train": 1, "pollutants.pm25": 1, "pm25_source": 1},
        )
        .sort("hour", 1)
    )
    if not rows:
        return pd.DataFrame(columns=["hour", "pm25"])
    frame = pd.DataFrame(rows)
    frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert(TZ)
    pm = frame["pm25_train"]
    if "pollutants" in frame.columns:
        openaq = frame["pollutants"].apply(lambda x: (x or {}).get("pm25") if isinstance(x, dict) else None)
        pm = pm.fillna(openaq)
    frame["pm25"] = pd.to_numeric(pm, errors="coerce")
    return frame.dropna(subset=["pm25"]).sort_values("hour").reset_index(drop=True)


def _baseline_frame(series: pd.DataFrame, lookback: int) -> dict[str, pd.DataFrame]:
    if series.empty:
        return {"b0": pd.DataFrame(), "b1": pd.DataFrame()}
    by_hour = {
        pd.Timestamp(h).tz_convert(TZ).floor("h"): float(v)
        for h, v in zip(series["hour"], series["pm25"])
        if v is not None and np.isfinite(v)
    }
    # Predict on the newest contiguous block AND the latest archive tip so lag-23 works.
    hours_sorted = sorted(by_hour)
    recent = hours_sorted[-max(lookback, 1) :]
    # Also include the last lookback hours before any multi-day gap (>6h).
    archive_tip: list[pd.Timestamp] = []
    for i in range(len(hours_sorted) - 1, 0, -1):
        if (hours_sorted[i] - hours_sorted[i - 1]) > pd.Timedelta(hours=6):
            archive_tip = hours_sorted[max(0, i - max(lookback, 1)) : i]
            break
    window_hours = sorted(set(recent) | set(archive_tip))

    b0_rows = []
    b1_rows = []
    for hour in window_hours:
        pm25 = by_hour[hour]
        target = hour + pd.Timedelta(hours=1)
        b0_rows.append(
            {
                "location_id": None,  # filled by caller
                "hour": hour,
                "target_hour": target,
                "y_hat": float(pm25),
                "horizon_h": 1,
            }
        )
        lag = hour - pd.Timedelta(hours=23)
        seasonal = by_hour.get(lag)
        if seasonal is not None and np.isfinite(seasonal):
            b1_rows.append(
                {
                    "location_id": None,
                    "hour": hour,
                    "target_hour": target,
                    "y_hat": float(seasonal),
                    "horizon_h": 1,
                }
            )
    return {"b0": pd.DataFrame(b0_rows), "b1": pd.DataFrame(b1_rows)}


def _predict_timesfm3(values: np.ndarray, context: int) -> float | None:
    try:
        import torch
        from timesfm import timesfm3
    except Exception:
        return None
    hist = values[-context:]
    if len(hist) < 24:
        return None
    device = "cpu"
    evaluator = timesfm3.TimesFM3Evaluator(
        timesfm3.ModelConfig.from_pretrained("google/timesfm-3.0-pytorch"),
        device=device,
    )
    # API: predict_batch expects list/array of histories
    out = evaluator.predict_batch([hist.astype(np.float32)], horizon=1)
    if isinstance(out, dict):
        point = out.get("point") or out.get("mean") or out.get("predictions")
        arr = np.asarray(point)
    else:
        arr = np.asarray(out)
    return float(arr.reshape(-1)[-1])


def _predict_chronos2(values: np.ndarray, context: int) -> float | None:
    try:
        import torch
        from chronos import Chronos2Pipeline
    except Exception:
        return None
    hist = values[-context:]
    if len(hist) < 24:
        return None
    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    # Chronos-2 expects (n_series, n_variates, history_length)
    x = torch.full((1, 1, context), float("nan"), dtype=torch.float32)
    x[0, 0, -len(hist) :] = torch.tensor(hist, dtype=torch.float32)
    quantiles, mean = pipeline.predict_quantiles(x, prediction_length=1)
    arr = mean if mean is not None else quantiles[..., quantiles.shape[-1] // 2]
    return float(np.asarray(arr).reshape(-1)[-1])


def _ensure_registry(models: list[str]) -> None:
    meta = {
        "b0": ("B0 Persistence", "baseline"),
        "b1": ("B1 Seasonal (t-23)", "baseline"),
        "timesfm3": ("TimesFM-3", "foundation"),
        "chronos2": ("Chronos-2", "foundation"),
    }
    now = datetime.now(timezone.utc)
    for model_id in models:
        display, family = meta.get(model_id, (model_id, "unknown"))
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
        from .schema import PREDICTIONS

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
    lookback_hours = int(lookback_hours or max(CRAWL_LOOKBACK_HOURS, 6))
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

            values = series["pm25"].to_numpy(dtype=float)
            hour = series["hour"].iloc[-1]
            target = hour + pd.Timedelta(hours=1)
            for model_id, fn in (("timesfm3", _predict_timesfm3), ("chronos2", _predict_chronos2)):
                if model_id not in models:
                    continue
                if not heavy:
                    continue
                y_hat = fn(values, PREDICT_CONTEXT_HOURS)
                if y_hat is None or not np.isfinite(y_hat):
                    errors.append({"location_id": location_id, "model": model_id, "error": "predict_failed"})
                    continue
                frame = pd.DataFrame(
                    [
                        {
                            "location_id": location_id,
                            "hour": hour,
                            "target_hour": target,
                            "y_hat": float(y_hat),
                            "horizon_h": 1,
                        }
                    ]
                )
                counts[model_id] = counts.get(model_id, 0) + upsert_predictions(frame, model_id, run_id=run_id)
        except Exception as exc:
            errors.append({"location_id": location_id, "error": str(exc)})

    default_model = "timesfm3" if "timesfm3" in models else (models[0] if models else "b0")
    write_city_latest(default_model)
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
