"""Dispatch hourly live predict across LightGBM V2, Chronos-2, TimesFM-3.

Env: PREDICT_MODEL_IDS=lightgbm_v2,chronos2,timesfm3
Each model upserts its own model_id into predictions_hourly.
Failures are collected so one missing HF package does not block others.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from .client import get_db, ping
from .config import PREDICT_MODEL_IDS, PREDICT_MODEL_ID
from .foundation_live import predict_chronos2, predict_timesfm3
from .infer_hourly import (
    engineer_features,
    latest_rows,
    load_observations,
    load_station_frame,
    run_once as run_lightgbm_once,
)
from .store_predictions import upsert_model, upsert_predictions

MODEL_ALIASES = {
    "lightgbm_v2": "lightgbm_v2",
    "lgbm_v2": "lightgbm_v2",
    "lgbm": "lightgbm_v2",
    "chronos2": "chronos2",
    "chronos-2": "chronos2",
    "chronos": "chronos2",
    "timesfm3": "timesfm3",
    "timesfm-3": "timesfm3",
    "timesfm": "timesfm3",
}


def _normalize_ids(raw: list[str] | None = None) -> list[str]:
    ids = raw if raw is not None else list(PREDICT_MODEL_IDS)
    if not ids:
        ids = [PREDICT_MODEL_ID or "lightgbm_v2"]
    out: list[str] = []
    for item in ids:
        key = MODEL_ALIASES.get(item.strip().lower(), item.strip().lower())
        if key and key not in out:
            out.append(key)
    return out


def _foundation_history(raw: pd.DataFrame) -> pd.DataFrame:
    hist = raw.copy()
    hist["pm25_train"] = pd.to_numeric(hist["pm25_train"], errors="coerce")
    hist.loc[hist["pm25_train"] < 0, "pm25_train"] = pd.NA
    return hist


def _as_of_rows(raw: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    featured = engineer_features(raw, stations)
    rows = latest_rows(featured)
    if rows.empty:
        # fallback: latest hour with any pm25_train
        usable = raw.dropna(subset=["pm25_train"]).copy()
        usable = usable[usable["pm25_train"] >= 0]
        if usable.empty:
            return usable
        idx = usable.groupby("location_id")["hour"].idxmax()
        return usable.loc[idx][["location_id", "hour"]].copy()
    return rows[["location_id", "hour"]].copy()


def run_foundation_once(model_key: str) -> dict:
    ping()
    db = get_db()
    stations = load_station_frame(db)
    raw = load_observations(db)
    if raw.empty:
        return {"status": "empty", "model_id": model_key, "predictions_upserted": 0, "reason": "no observations"}

    as_of = _as_of_rows(raw, stations)
    if as_of.empty:
        return {"status": "empty", "model_id": model_key, "predictions_upserted": 0, "reason": "no usable context"}

    history = _foundation_history(raw)
    if model_key == "chronos2":
        preds = predict_chronos2(history, as_of)
        family = "chronos"
        artifact = "amazon/chronos-2"
    elif model_key == "timesfm3":
        preds = predict_timesfm3(history, as_of)
        family = "timesfm"
        artifact = "google/timesfm-3.0-pytorch"
    else:
        raise ValueError(f"Unknown foundation model: {model_key}")

    upsert_model(
        {
            "model_id": model_key,
            "family": family,
            "created_at": datetime.now(timezone.utc),
            "artifact": artifact,
            "mode": "zero-shot-live",
            "horizon": 1,
        }
    )
    n = upsert_predictions(preds, model_id=model_key, run_id=datetime.now(timezone.utc).isoformat())
    return {
        "status": "ok",
        "model_id": model_key,
        "stations": int(len(preds)),
        "predictions_upserted": n,
        "as_of": str(pd.Timestamp(as_of["hour"].max())),
    }


def run_once(model_ids: list[str] | None = None) -> dict:
    """Run all requested live models; soft-fail per model."""
    ping()
    ids = _normalize_ids(model_ids)
    results: list[dict] = []
    errors: list[dict] = []

    for model_id in ids:
        try:
            if model_id == "lightgbm_v2":
                result = run_lightgbm_once()
            elif model_id in {"chronos2", "timesfm3"}:
                result = run_foundation_once(model_id)
            else:
                raise ValueError(f"Unsupported PREDICT model_id: {model_id}")
            results.append(result)
        except Exception as exc:
            errors.append({"model_id": model_id, "error": str(exc)})

    if not results and errors:
        status = "error"
    elif errors:
        status = "partial"
    elif results and all(r.get("status") == "empty" for r in results):
        status = "empty"
    else:
        status = "ok"

    out = {
        "status": status,
        "models": results,
        "errors": errors,
        "requested": ids,
    }
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)
    if status == "error":
        raise RuntimeError(json.dumps(out, ensure_ascii=False, default=str))
    return out


def main() -> None:
    run_once()


if __name__ == "__main__":
    main()
