"""Import historical hourly parquet into observations_hourly + stations."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pymongo import UpdateOne

from .client import get_db, ping
from .config import ROOT, SENTINEL_MAX
from .schema import OBSERVATIONS, STATIONS

DEFAULT_SOURCE = ROOT / "data" / "interim" / "hourly_train_six_split_v2.parquet"
SPLITS_V2 = ROOT / "data" / "interim" / "splits_v2"
STATIONS_CSV = ROOT / "data" / "interim" / "stations_train_six.csv"
BATCH = 1000


def _load_frame(path: Path) -> pd.DataFrame:
    if path.is_dir():
        parts = []
        for name in ("train.parquet", "valid.parquet", "test.parquet"):
            piece = path / name
            if piece.exists():
                parts.append(pd.read_parquet(piece))
        if not parts:
            raise SystemExit(f"no split parquet under {path}")
        return pd.concat(parts, ignore_index=True)
    return pd.read_parquet(path)


def _clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and value <= SENTINEL_MAX:
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def station_docs(frame: pd.DataFrame) -> list[dict]:
    if STATIONS_CSV.exists():
        meta = pd.read_csv(STATIONS_CSV)
    else:
        meta = (
            frame.groupby("location_id", as_index=False)
            .agg(name=("station_name", "first") if "station_name" in frame.columns else ("location_id", "first"))
        )
        if "name" not in meta.columns:
            meta["name"] = meta["location_id"].astype(str)
    docs = []
    now = datetime.now(timezone.utc)
    for row in meta.itertuples(index=False):
        docs.append(
            {
                "location_id": int(row.location_id),
                "name": getattr(row, "name", str(row.location_id)),
                "lat": _clean(getattr(row, "lat", None)),
                "lon": _clean(getattr(row, "lon", None)),
                "provider": _clean(getattr(row, "provider", None)),
                "is_monitor": bool(getattr(row, "is_monitor", False)),
                "license_name": _clean(getattr(row, "license_name", None)),
                "in_train": bool(getattr(row, "in_train", False)),
                "in_train_mixed": bool(getattr(row, "in_train_mixed", True)),
                "active": True,
                "updated_at": now,
            }
        )
    return docs


def observation_doc(row: pd.Series) -> dict | None:
    pm25 = _clean(row.get("pm25_openaq", row.get("pm25")))
    pm25_train = _clean(row.get("pm25_train", pm25))
    source = row.get("pm25_source")
    if source is not None and pd.isna(source):
        source = None
    # Skip rows that were OpenAQ sentinels (no usable openaq and no filled train after drop policy)
    if pm25 is None and (pm25_train is None or source is None):
        # still allow weather-only rows if pm25_train exists from OWM/CAMS
        if pm25_train is None:
            return None
    hour = pd.Timestamp(row["hour"])
    if hour.tzinfo is None:
        hour = hour.tz_localize("Asia/Ho_Chi_Minh")
    else:
        hour = hour.tz_convert("Asia/Ho_Chi_Minh")
    return {
        "location_id": int(row["location_id"]),
        "hour": hour.to_pydatetime(),
        "pollutants": {
            "pm25": pm25,
            "pm10": _clean(row.get("pm10")),
            "no2": _clean(row.get("no2")),
            "o3": _clean(row.get("o3")),
            "so2": _clean(row.get("so2")),
            "co": _clean(row.get("co")),
        },
        "weather": {
            "temperature_2m": _clean(row.get("temperature_2m")),
            "relative_humidity_2m": _clean(row.get("relative_humidity_2m")),
            "surface_pressure": _clean(row.get("surface_pressure")),
            "wind_speed_10m": _clean(row.get("wind_speed_10m")),
            "wind_u": _clean(row.get("wind_u")),
            "wind_v": _clean(row.get("wind_v")),
            "precipitation": _clean(row.get("precipitation")),
            "boundary_layer_height": _clean(row.get("boundary_layer_height")),
        },
        "cams": {
            "pm25": _clean(row.get("cams_pm25")),
            "pm10": _clean(row.get("cams_pm10")),
            "no2": _clean(row.get("cams_no2")),
            "o3": _clean(row.get("cams_o3")),
            "dust": _clean(row.get("cams_dust")),
            "aod": _clean(row.get("cams_aod")),
        },
        "pm25_train": pm25_train,
        "pm25_source": source,
        "split": _clean(row.get("split")),
        "quality": {"openaq_sentinel": False},
        "ingested_at": datetime.now(timezone.utc),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    path = Path(args.source)
    if not path.exists() and SPLITS_V2.exists():
        path = SPLITS_V2
    if not path.exists():
        raise SystemExit(f"missing source parquet: {path}")

    ping()
    db = get_db()
    frame = _load_frame(path)
    if args.limit:
        frame = frame.head(args.limit)

    stations = station_docs(frame)
    for doc in stations:
        db[STATIONS].update_one({"location_id": doc["location_id"]}, {"$set": doc}, upsert=True)

    ops: list[UpdateOne] = []
    upserted = 0
    skipped = 0
    for _, row in frame.iterrows():
        doc = observation_doc(row)
        if doc is None:
            skipped += 1
            continue
        ops.append(
            UpdateOne(
                {"location_id": doc["location_id"], "hour": doc["hour"]},
                {"$set": doc},
                upsert=True,
            )
        )
        if len(ops) >= BATCH:
            result = db[OBSERVATIONS].bulk_write(ops, ordered=False)
            upserted += result.upserted_count + result.modified_count
            ops = []
    if ops:
        result = db[OBSERVATIONS].bulk_write(ops, ordered=False)
        upserted += result.upserted_count + result.modified_count

    print(
        json.dumps(
            {
                "stations": len(stations),
                "rows_read": int(len(frame)),
                "upsert_ops": upserted,
                "skipped": skipped,
                "collection": OBSERVATIONS,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
