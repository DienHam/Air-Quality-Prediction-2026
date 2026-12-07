"""Seed model_registry, predictions_hourly, and viz_snapshots for the web dashboard.

Joins foundation-ts pred CSVs (y_true,y_pred,b0) with OpenAQ-strict eval row order
from splits_v2 so each prediction gets location_id / hour / target_hour.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .client import get_db, ping
from .config import ROOT
from .schema import MODEL_REGISTRY, OBSERVATIONS, PREDICTIONS, STATIONS, VIZ_SNAPSHOTS
from .store_predictions import upsert_model, upsert_predictions, write_model_compare_snapshot

REPORTS = ROOT / "reports" / "foundation-ts"
SPLITS = ROOT / "data" / "interim" / "splits_v2"

# Official metrics from full-test OpenAQ-strict runs (n=4424) + tree-branch reports.
KNOWN_MODELS = [
    {
        "model_id": "b0",
        "display_name": "B0 Persistence",
        "family": "baseline",
        "preds": "preds_b0_test.csv",
        "mae": 7.8748,
        "rmse": 11.1910,
        "skill_vs_b0": 0.0,
        "n": 4424,
    },
    {
        "model_id": "b1",
        "display_name": "B1 Seasonal (t-23)",
        "family": "baseline",
        "preds": "preds_b1_test.csv",
        "mae": 15.4173,
        "rmse": 21.2664,
        "skill_vs_b0": -0.9578,
        "n": 4424,
    },
    {
        "model_id": "timesfm3",
        "display_name": "TimesFM-3",
        "family": "foundation",
        "preds": "preds_timesfm3_test.csv",
        "mae": 5.7092,
        "rmse": 8.2774,
        "skill_vs_b0": 0.2750,
        "n": 4424,
    },
    {
        "model_id": "chronos2",
        "display_name": "Chronos-2",
        "family": "foundation",
        "preds": "preds_chronos2_test.csv",
        "mae": 5.8125,
        "rmse": 8.4095,
        "skill_vs_b0": 0.2619,
        "n": 4424,
    },
    {
        "model_id": "patchtst",
        "display_name": "PatchTST",
        "family": "foundation",
        "preds": "preds_patchtst_test.csv",
        "mae": 6.1996,
        "rmse": 8.8037,
        "skill_vs_b0": 0.2127,
        "n": 4424,
    },
    {
        "model_id": "dlinear",
        "display_name": "DLinear",
        "family": "foundation",
        "preds": "preds_dlinear_test.csv",
        "mae": 16.9532,
        "rmse": 22.3415,
        "skill_vs_b0": -1.1528,
        "n": 4424,
    },
    # Tree models: registry metrics only (prediction parquet may be absent locally).
    {
        "model_id": "lightgbm_v2",
        "display_name": "LightGBM V2",
        "family": "tree",
        "preds": None,
        "mae": 6.1246,
        "rmse": 8.8713,
        "skill_vs_b0": 0.2223,
        "n": 4424,
    },
    {
        "model_id": "ensemble_v3",
        "display_name": "Ensemble V3 (XGB+Cat)",
        "family": "tree",
        "preds": None,
        "mae": 5.9608,
        "rmse": 8.5842,
        "skill_vs_b0": 0.2430,
        "n": 4424,
    },
]


def _openaq_strict_mask(frame: pd.DataFrame) -> pd.Series:
    # Must match scripts.foundation_ts.data.openaq_mask + evaluation_rows sort.
    next_source = (
        frame["pm25_next_source"]
        if "pm25_next_source" in frame.columns
        else pd.Series("openaq", index=frame.index)
    )
    return (
        (frame["pm25_source"] == "openaq")
        & (next_source == "openaq")
        & frame["pm25_train"].notna()
        & (frame["pm25_train"] >= 0)
        & frame["pm25_next"].notna()
        & (frame["pm25_next"] >= 0)
    )


def load_eval_rows() -> pd.DataFrame:
    path = SPLITS / "test.parquet"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    frame = pd.read_parquet(path)
    hour = pd.to_datetime(frame["hour"], utc=True)
    frame["hour"] = hour.dt.tz_convert("Asia/Ho_Chi_Minh")
    frame = frame.loc[_openaq_strict_mask(frame)].copy()
    # Same order as foundation benchmark preds_*.csv
    frame = frame.sort_values(["hour", "location_id"]).reset_index(drop=True)
    frame["target_hour"] = frame["hour"] + pd.Timedelta(hours=1)
    return frame[["location_id", "hour", "target_hour"]].reset_index(drop=True)


def attach_meta(preds_path: Path, eval_rows: pd.DataFrame) -> pd.DataFrame:
    preds = pd.read_csv(preds_path)
    if len(preds) == 0:
        raise ValueError(f"{preds_path.name}: empty")
    if len(preds) != len(eval_rows):
        # Allow prefix alignments from partial smoke runs (first N eval rows).
        if len(preds) < len(eval_rows):
            print(
                json.dumps(
                    {
                        "warn": "pred_prefix",
                        "file": preds_path.name,
                        "preds": len(preds),
                        "eval": len(eval_rows),
                    }
                )
            )
            meta = eval_rows.head(len(preds)).copy()
        else:
            raise ValueError(
                f"{preds_path.name}: row count {len(preds)} > eval rows {len(eval_rows)}"
            )
    else:
        meta = eval_rows.copy()
    out = meta
    y_pred = preds["y_pred"] if "y_pred" in preds.columns else preds["pred"]
    y_true = preds["y_true"] if "y_true" in preds.columns else preds.get("truth")
    out["y_hat"] = y_pred.astype(float).values
    if y_true is not None:
        out["y_true"] = y_true.astype(float).values
    out["horizon_h"] = 1
    return out


def write_city_latest_snapshot(model_id: str = "timesfm3") -> None:
    db = get_db()
    stations = list(db[STATIONS].find({}, {"_id": 0}))
    payload_stations = []
    for station in stations:
        lid = int(station["location_id"])
        obs = db[OBSERVATIONS].find_one({"location_id": lid}, sort=[("hour", -1)])
        pred = db[PREDICTIONS].find_one(
            {"model_id": model_id, "location_id": lid},
            sort=[("target_hour", -1)],
        )
        payload_stations.append(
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
        "payload": {"model_id": model_id, "stations": payload_stations},
        "generated_at": datetime.now(timezone.utc),
    }
    db[VIZ_SNAPSHOTS].update_one({"kind": doc["kind"], "key": doc["key"]}, {"$set": doc}, upsert=True)


def write_station_timeseries_snapshots(model_id: str = "timesfm3", hours: int = 168) -> int:
    db = get_db()
    n = 0
    for station in db[STATIONS].find({}, {"location_id": 1, "name": 1}):
        lid = int(station["location_id"])
        last = db[OBSERVATIONS].find_one({"location_id": lid}, sort=[("hour", -1)], projection={"hour": 1})
        if not last:
            continue
        end = last["hour"]
        start = pd.Timestamp(end) - pd.Timedelta(hours=hours)
        obs = list(
            db[OBSERVATIONS]
            .find(
                {"location_id": lid, "hour": {"$gte": start.to_pydatetime()}},
                {"_id": 0, "hour": 1, "pm25_train": 1, "pm25_source": 1},
            )
            .sort("hour", 1)
        )
        preds = list(
            db[PREDICTIONS]
            .find(
                {"model_id": model_id, "location_id": lid, "hour": {"$gte": start.to_pydatetime()}},
                {"_id": 0, "hour": 1, "target_hour": 1, "y_hat": 1},
            )
            .sort("hour", 1)
        )
        doc = {
            "kind": "station_timeseries",
            "key": f"{lid}:{model_id}",
            "payload": {
                "location_id": lid,
                "name": station.get("name"),
                "model_id": model_id,
                "observations": obs,
                "predictions": preds,
            },
            "generated_at": datetime.now(timezone.utc),
        }
        db[VIZ_SNAPSHOTS].update_one({"kind": doc["kind"], "key": doc["key"]}, {"$set": doc}, upsert=True)
        n += 1
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", default=str(REPORTS))
    parser.add_argument("--skip-predictions", action="store_true")
    args = parser.parse_args()

    ping()
    reports_dir = Path(args.reports_dir)
    eval_rows = load_eval_rows()
    print(json.dumps({"eval_rows": len(eval_rows)}))

    compare_metrics = []
    seeded = {}
    for spec in KNOWN_MODELS:
        model_doc = {
            "model_id": spec["model_id"],
            "display_name": spec["display_name"],
            "family": spec["family"],
            "is_active": True,
            "created_at": datetime.now(timezone.utc),
            "metrics": {
                "mae": spec["mae"],
                "rmse": spec["rmse"],
                "skill_vs_b0": spec["skill_vs_b0"],
                "test_openaq_strict": {
                    "mae": spec["mae"],
                    "rmse": spec["rmse"],
                    "skill_vs_b0": spec["skill_vs_b0"],
                    "n": spec["n"],
                },
            },
        }
        upsert_model(model_doc)
        n_preds = 0
        if not args.skip_predictions and spec.get("preds"):
            path = reports_dir / spec["preds"]
            if path.exists():
                try:
                    frame = attach_meta(path, eval_rows)
                    n_preds = upsert_predictions(frame, spec["model_id"], run_id="seed-full-test")
                except Exception as exc:
                    print(json.dumps({"warn": "skip_preds", "model": spec["model_id"], "error": str(exc)}))
            else:
                print(json.dumps({"warn": "missing_preds", "path": str(path)}))
        seeded[spec["model_id"]] = n_preds
        compare_metrics.append(
            {
                "model_id": spec["model_id"],
                "display_name": spec["display_name"],
                "family": spec["family"],
                "mae": spec["mae"],
                "rmse": spec["rmse"],
                "skill_vs_b0": spec["skill_vs_b0"],
                "n": spec["n"],
            }
        )

    key = write_model_compare_snapshot(compare_metrics, key="latest")
    write_city_latest_snapshot("timesfm3")
    n_ts = write_station_timeseries_snapshots("timesfm3")
    print(
        json.dumps(
            {
                "models": len(KNOWN_MODELS),
                "predictions": seeded,
                "snapshot_key": key,
                "station_timeseries": n_ts,
                "registry_count": get_db()[MODEL_REGISTRY].count_documents({}),
                "prediction_count": get_db()[PREDICTIONS].count_documents({}),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
