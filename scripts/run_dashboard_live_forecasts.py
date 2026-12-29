"""Rolling t+1 forecasts on the latest crawl window for the static dashboard.

Loads saved model weights. Does not refit tree models.
Writes reports/live/dashboard_live_preds.parquet with one row per
(model_id, location_id, hour) where hour is the as-of hour t and y_hat is
the forecast for t+1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from live_local_features import prepare_local_hourly_features
from official_v3.common_data import prepare_hourly_features
from saved_model_infer import load_lgbm_meta, predict_lgbm, predict_official_trees, predict_v4_trees
from services.mongo.config import FOUNDATION_BATCH_SIZE, FOUNDATION_CONTEXT_LENGTH, FOUNDATION_DEVICE
from services.mongo.foundation_live import predict_chronos2, predict_timesfm3

INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "reports" / "live" / "dashboard_live_preds.parquet"
TZ = "Asia/Ho_Chi_Minh"
LOOKBACK_HOURS = 168
DASHBOARD_TREE_MODELS = [
    "xgboost_v3",
    "catboost_v3",
    "ensemble_v3",
    "lightgbm_v2",
    "xgboost_v4",
    "catboost_v4",
    "ensemble_v4",
]


def load_history() -> pd.DataFrame:
    path = INTERIM / "hourly_train_six.parquet"
    if not path.exists():
        path = INTERIM / "hourly_hanoi.parquet"
    hours = pd.read_parquet(path)
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert(TZ)
    hours["location_id"] = hours["location_id"].astype(int)
    if "pm25_train" not in hours.columns:
        hours["pm25_train"] = hours["pm25"]
    return hours.sort_values(["location_id", "hour"]).reset_index(drop=True)


def as_of_grid(history: pd.DataFrame, lookback: int) -> pd.DataFrame:
    observed = history.dropna(subset=["pm25"])
    end = observed["hour"].max() if not observed.empty else history["hour"].max()
    start = end - pd.Timedelta(hours=lookback - 1)
    rows = history[(history["hour"] >= start) & (history["hour"] <= end) & history["pm25_train"].notna()]
    return rows[["location_id", "hour"]].drop_duplicates().sort_values(["hour", "location_id"])


def predict_b0(history: pd.DataFrame, as_of: pd.DataFrame) -> pd.DataFrame:
    lookup = history.set_index(["location_id", "hour"])["pm25_train"]
    rows = []
    for row in as_of.itertuples(index=False):
        key = (int(row.location_id), pd.Timestamp(row.hour))
        value = lookup.get(key)
        if value is None or pd.isna(value):
            continue
        rows.append(
            {
                "model_id": "b0",
                "location_id": int(row.location_id),
                "hour": pd.Timestamp(row.hour),
                "y_hat": max(0.0, float(value)),
            }
        )
    return pd.DataFrame(rows)


def _live_slice(featured: pd.DataFrame, as_of: pd.DataFrame) -> pd.DataFrame:
    live = featured.merge(as_of, on=["location_id", "hour"], how="inner")
    return live[live["pm25_now"].notna()].copy().reset_index(drop=True)


def _pack(live: pd.DataFrame, model_id: str, values) -> pd.DataFrame:
    part = live[["location_id", "hour"]].copy()
    part["model_id"] = model_id
    part["y_hat"] = values
    return part[["model_id", "location_id", "hour", "y_hat"]]


def predict_saved_trees(history: pd.DataFrame, as_of: pd.DataFrame) -> tuple[list[pd.DataFrame], dict]:
    errors = {}
    frames = []

    try:
        official = prepare_hourly_features(history)
        live_v3 = _live_slice(official, as_of)
        if live_v3.empty:
            raise RuntimeError("no official V3 live rows")
        preds = predict_official_trees(live_v3)
        for model_id in ["xgboost_v3", "catboost_v3", "ensemble_v3"]:
            frames.append(_pack(live_v3, model_id, preds[model_id]))
    except Exception as exc:  # noqa: BLE001
        errors["official_v3"] = str(exc)

    try:
        local = prepare_local_hourly_features(history)
        live_local = _live_slice(local, as_of)
        if live_local.empty:
            raise RuntimeError("no local live rows")
        try:
            meta = load_lgbm_meta()
            frames.append(_pack(live_local, "lightgbm_v2", predict_lgbm(live_local, meta)))
        except Exception as exc:  # noqa: BLE001
            errors["lightgbm_v2"] = str(exc)
        try:
            from common_data import get_feature_sets

            v4 = predict_v4_trees(live_local, get_feature_sets()["V3"])
            for model_id, values in v4.items():
                frames.append(_pack(live_local, model_id, values))
        except Exception as exc:  # noqa: BLE001
            errors["ensemble_v4"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        errors["local_features"] = str(exc)

    return frames, errors


def tag(frame: pd.DataFrame, model_id: str) -> pd.DataFrame:
    out = frame.copy()
    out["model_id"] = model_id
    out["hour"] = pd.to_datetime(out["hour"], utc=True).dt.tz_convert(TZ)
    return out[["model_id", "location_id", "hour", "y_hat"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback", type=int, default=LOOKBACK_HOURS)
    parser.add_argument("--skip-foundation", action="store_true")
    args = parser.parse_args()

    history = load_history()
    as_of = as_of_grid(history, args.lookback)
    print(json.dumps({"as_of_rows": int(len(as_of)), "hour_max": str(as_of["hour"].max())}), flush=True)

    frames = [predict_b0(history, as_of)]
    tree_frames, tree_errors = predict_saved_trees(history, as_of)
    frames.extend(tree_frames)
    errors = dict(tree_errors)
    if not args.skip_foundation:
        try:
            print("chronos2", flush=True)
            frames.append(
                tag(
                    predict_chronos2(
                        history,
                        as_of,
                        context_length=FOUNDATION_CONTEXT_LENGTH,
                        device=FOUNDATION_DEVICE,
                        batch_size=FOUNDATION_BATCH_SIZE,
                    ),
                    "chronos2",
                )
            )
        except Exception as exc:  # noqa: BLE001
            errors["chronos2"] = str(exc)
            print(f"chronos2 failed: {exc}", flush=True)
        try:
            print("timesfm3", flush=True)
            frames.append(
                tag(
                    predict_timesfm3(
                        history,
                        as_of,
                        context_length=FOUNDATION_CONTEXT_LENGTH,
                        device=FOUNDATION_DEVICE,
                        batch_size=FOUNDATION_BATCH_SIZE,
                    ),
                    "timesfm3",
                )
            )
        except Exception as exc:  # noqa: BLE001
            errors["timesfm3"] = str(exc)
            print(f"timesfm3 failed: {exc}", flush=True)

    preds = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(OUT, index=False)
    summary = {
        "rows": int(len(preds)),
        "models": sorted(preds["model_id"].unique().tolist()),
        "hour_min": str(preds["hour"].min()),
        "hour_max": str(preds["hour"].max()),
        "loaded_weights": True,
        "errors": errors,
        "out": str(OUT),
    }
    (OUT.parent / "dashboard_live_preds.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
