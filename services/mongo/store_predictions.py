"""Upsert model registry entries and hourly predictions for web viz."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pymongo import UpdateOne

from .client import get_db, ping
from .schema import MODEL_REGISTRY, PREDICTIONS, VIZ_SNAPSHOTS


def upsert_model(doc: dict) -> None:
    db = get_db()
    doc = {**doc, "updated_at": datetime.now(timezone.utc)}
    db[MODEL_REGISTRY].update_one({"model_id": doc["model_id"]}, {"$set": doc}, upsert=True)


def upsert_predictions(frame: pd.DataFrame, model_id: str, run_id: str | None = None) -> int:
    """Expect columns: location_id, hour, target_hour, y_hat; optional y_true, horizon_h."""
    db = get_db()
    ops = []
    now = datetime.now(timezone.utc)
    for row in frame.itertuples(index=False):
        hour = pd.Timestamp(row.hour)
        target = pd.Timestamp(row.target_hour)
        horizon = int(getattr(row, "horizon_h", 1) or 1)
        doc = {
            "model_id": model_id,
            "location_id": int(row.location_id),
            "hour": hour.to_pydatetime(),
            "target_hour": target.to_pydatetime(),
            "horizon_h": horizon,
            "y_hat": float(row.y_hat),
            "y_true": None if pd.isna(getattr(row, "y_true", None)) else float(row.y_true),
            "run_id": run_id,
            "created_at": now,
        }
        ops.append(
            UpdateOne(
                {
                    "model_id": model_id,
                    "location_id": doc["location_id"],
                    "target_hour": doc["target_hour"],
                },
                {"$set": doc},
                upsert=True,
            )
        )
    if not ops:
        return 0
    result = db[PREDICTIONS].bulk_write(ops, ordered=False)
    return int(result.upserted_count + result.modified_count)


def write_model_compare_snapshot(metrics: list[dict], key: str | None = None) -> str:
    db = get_db()
    key = key or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    doc = {
        "kind": "model_compare",
        "key": key,
        "payload": {"metrics": metrics},
        "generated_at": datetime.now(timezone.utc),
    }
    db[VIZ_SNAPSHOTS].update_one({"kind": doc["kind"], "key": doc["key"]}, {"$set": doc}, upsert=True)
    return key


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--family", default="unknown")
    parser.add_argument("--preds-csv", help="CSV with location_id,hour,target_hour,y_hat[,y_true]")
    parser.add_argument("--mae", type=float, default=None)
    parser.add_argument("--rmse", type=float, default=None)
    parser.add_argument("--skill-vs-b0", type=float, default=None)
    args = parser.parse_args()

    ping()
    model_doc = {
        "model_id": args.model_id,
        "family": args.family,
        "created_at": datetime.now(timezone.utc),
        "metrics": {
            "mae": args.mae,
            "rmse": args.rmse,
            "skill_vs_b0": args.skill_vs_b0,
        },
    }
    upsert_model(model_doc)
    n = 0
    if args.preds_csv:
        frame = pd.read_csv(args.preds_csv)
        n = upsert_predictions(frame, args.model_id)
    key = write_model_compare_snapshot(
        [{"model_id": args.model_id, **{k: v for k, v in model_doc["metrics"].items() if v is not None}}]
    )
    print(json.dumps({"model_id": args.model_id, "predictions_upserted": n, "snapshot_key": key}))


if __name__ == "__main__":
    main()
