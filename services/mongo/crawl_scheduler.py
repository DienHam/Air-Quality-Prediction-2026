"""Scheduled incremental crawl into MongoDB.

Each run:
1. opens a crawl_runs document
2. refreshes weather + CAMS (Open-Meteo) for CRAWL_LOOKBACK_HOURS
3. optionally refreshes OpenWeather air pollution if OPENWEATHER_API_KEY is set
4. upserts observations_hourly
5. closes the crawl_runs document

OpenAQ S3 bulk history stays in scripts/crawl_hanoi_year.py / import_history.
This scheduler keeps the serving DB fresh for the web layer.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from apscheduler.schedulers.blocking import BlockingScheduler
from pymongo import UpdateOne

from .client import get_db, ping
from .config import (
    CRAWL_INTERVAL_MINUTES,
    CRAWL_LOOKBACK_HOURS,
    CRAWL_STATION_IDS,
    ROOT,
    SENTINEL_MAX,
)
from .schema import CRAWL_RUNS, OBSERVATIONS, STATIONS

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
WEATHER_FIELDS = (
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "boundary_layer_height",
)
CAMS_MAP = {
    "pm2_5": "pm25",
    "pm10": "pm10",
    "nitrogen_dioxide": "no2",
    "ozone": "o3",
    "dust": "dust",
    "aerosol_optical_depth": "aod",
}


def _env(name: str) -> str:
    value = os.environ.get(name, "")
    if value:
        return value
    env_path = ROOT / ".env"
    if not env_path.exists():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _clean(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)) and value <= SENTINEL_MAX:
        return None
    return float(value) if isinstance(value, (int, float)) else value


def load_stations(db) -> list[dict]:
    cursor = db[STATIONS].find({"location_id": {"$in": CRAWL_STATION_IDS}})
    stations = list(cursor)
    if stations:
        return stations
    # Fallback seed if DB empty
    return [
        {"location_id": 4946812, "name": "Nhan Chinh", "lat": 21.0031, "lon": 105.7947},
        {"location_id": 4946813, "name": "DHBK", "lat": 21.0052, "lon": 105.8418},
        {"location_id": 6123215, "name": "OceanPark", "lat": 20.9933, "lon": 105.9441},
        {"location_id": 2161292, "name": "Luu Quang Vu", "lat": 21.0152, "lon": 105.7999},
        {"location_id": 2161306, "name": "Minh Khai", "lat": 21.05, "lon": 105.74},
        {"location_id": 4946811, "name": "Nguyen Van Cu", "lat": 21.0491, "lon": 105.8831},
    ]


def fetch_weather(lat: float, lon: float, start: datetime, end: datetime) -> pd.DataFrame:
    """Prefer forecast API for recent hours (archive lags); fall back to archive."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(WEATHER_FIELDS),
        "timezone": "Asia/Ho_Chi_Minh",
        "past_days": max(1, (end.astimezone(TZ).date() - start.astimezone(TZ).date()).days + 1),
        "forecast_days": 1,
    }
    try:
        data = requests.get("https://api.open-meteo.com/v1/forecast", params=params, timeout=120).json()
        hourly = data.get("hourly") or {}
        frame = pd.DataFrame(hourly)
    except Exception:
        frame = pd.DataFrame()
    if frame.empty:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(WEATHER_FIELDS),
            "timezone": "Asia/Ho_Chi_Minh",
            "start_date": start.astimezone(TZ).date().isoformat(),
            "end_date": end.astimezone(TZ).date().isoformat(),
        }
        data = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=120).json()
        hourly = data.get("hourly") or {}
        frame = pd.DataFrame(hourly)
    if frame.empty:
        return frame
    frame["hour"] = pd.to_datetime(frame["time"]).dt.tz_localize(TZ)
    return frame


def fetch_cams(lat: float, lon: float, start: datetime, end: datetime) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(CAMS_MAP.keys()),
        "domains": "cams_global",
        "timezone": "Asia/Ho_Chi_Minh",
        "start_date": start.astimezone(TZ).date().isoformat(),
        "end_date": end.astimezone(TZ).date().isoformat(),
    }
    data = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params=params, timeout=120).json()
    hourly = data.get("hourly") or {}
    frame = pd.DataFrame(hourly)
    if frame.empty:
        return frame
    frame = frame.rename(columns=CAMS_MAP)
    frame["hour"] = pd.to_datetime(frame["time"]).dt.tz_localize(TZ)
    return frame


def fetch_owm_history(lat: float, lon: float, start: datetime, end: datetime, api_key: str) -> pd.DataFrame:
    params = {
        "lat": lat,
        "lon": lon,
        "start": int(start.astimezone(timezone.utc).timestamp()),
        "end": int(end.astimezone(timezone.utc).timestamp()),
        "appid": api_key,
    }
    data = requests.get(
        "https://api.openweathermap.org/data/2.5/air_pollution/history",
        params=params,
        timeout=120,
    ).json()
    rows = []
    for item in data.get("list", []):
        components = item.get("components") or {}
        rows.append(
            {
                "hour": pd.to_datetime(item["dt"], unit="s", utc=True).tz_convert(TZ),
                "owm_pm25": components.get("pm2_5"),
                "owm_pm10": components.get("pm10"),
                "owm_no2": components.get("no2"),
                "owm_o3": components.get("o3"),
            }
        )
    return pd.DataFrame(rows)


def upsert_station_window(db, station: dict, start: datetime, end: datetime, run_id) -> int:
    lat, lon = float(station["lat"]), float(station["lon"])
    weather = fetch_weather(lat, lon, start, end)
    cams = fetch_cams(lat, lon, start, end)
    owm_key = _env("OPENWEATHER_API_KEY")
    owm = fetch_owm_history(lat, lon, start, end, owm_key) if owm_key else pd.DataFrame()

    if weather.empty:
        return 0
    merged = weather.copy()
    if not cams.empty:
        merged = merged.merge(cams.drop(columns=["time"], errors="ignore"), on="hour", how="left", suffixes=("", "_cams"))
    if not owm.empty:
        merged = merged.merge(owm, on="hour", how="left")

    mask = (merged["hour"] >= start.astimezone(TZ)) & (merged["hour"] <= end.astimezone(TZ))
    merged = merged.loc[mask]
    ops = []
    now = datetime.now(timezone.utc)
    for row in merged.itertuples(index=False):
        owm_pm25 = _clean(getattr(row, "owm_pm25", None))
        cams_pm25 = _clean(getattr(row, "pm25", None))
        # Incremental crawl does not invent OpenAQ labels; keep source model-only until OpenAQ join.
        pm25_train = owm_pm25 if owm_pm25 is not None else cams_pm25
        source = "openweather" if owm_pm25 is not None else ("cams_openmeteo" if cams_pm25 is not None else None)
        doc = {
            "location_id": int(station["location_id"]),
            "hour": row.hour.to_pydatetime(),
            "weather": {
                "temperature_2m": _clean(getattr(row, "temperature_2m", None)),
                "relative_humidity_2m": _clean(getattr(row, "relative_humidity_2m", None)),
                "surface_pressure": _clean(getattr(row, "surface_pressure", None)),
                "wind_speed_10m": _clean(getattr(row, "wind_speed_10m", None)),
                "precipitation": _clean(getattr(row, "precipitation", None)),
                "boundary_layer_height": _clean(getattr(row, "boundary_layer_height", None)),
            },
            "cams": {
                "pm25": cams_pm25,
                "pm10": _clean(getattr(row, "pm10", None)),
                "no2": _clean(getattr(row, "no2", None)),
                "o3": _clean(getattr(row, "o3", None)),
                "dust": _clean(getattr(row, "dust", None)),
                "aod": _clean(getattr(row, "aod", None)),
            },
            "owm": {
                "pm25": owm_pm25,
                "pm10": _clean(getattr(row, "owm_pm10", None)),
                "no2": _clean(getattr(row, "owm_no2", None)),
                "o3": _clean(getattr(row, "owm_o3", None)),
            },
            "updated_at": now,
            "crawl_run_id": run_id,
        }
        # Always refresh weather/CAMS/OWM. Only insert PM labels when the hour is new
        # so historical OpenAQ values are never overwritten by model fill.
        ops.append(
            UpdateOne(
                {"location_id": doc["location_id"], "hour": doc["hour"]},
                {
                    "$set": doc,
                    "$setOnInsert": {
                        "pollutants": {
                            "pm25": owm_pm25 if owm_pm25 is not None else cams_pm25,
                            "pm10": _clean(getattr(row, "pm10", None)),
                        },
                        "pm25_train": pm25_train,
                        "pm25_source": source,
                        "quality": {"openaq_sentinel": False},
                        "ingested_at": now,
                    },
                },
                upsert=True,
            )
        )
    if not ops:
        return 0
    result = db[OBSERVATIONS].bulk_write(ops, ordered=False)
    return int(result.upserted_count + result.modified_count)


def run_once(lookback_hours: int | None = None) -> dict:
    ping()
    db = get_db()
    end = datetime.now(TZ).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=int(lookback_hours or CRAWL_LOOKBACK_HOURS))
    run = {
        "started_at": datetime.now(timezone.utc),
        "status": "running",
        "trigger": "schedule",
        "window": {"start": start.isoformat(), "end": end.isoformat()},
        "station_ids": CRAWL_STATION_IDS,
    }
    run_id = db[CRAWL_RUNS].insert_one(run).inserted_id
    stations = load_stations(db)
    total = 0
    errors = []
    for station in stations:
        try:
            total += upsert_station_window(db, station, start, end, run_id)
            # seed station metadata if missing
            db[STATIONS].update_one(
                {"location_id": int(station["location_id"])},
                {
                    "$set": {
                        "location_id": int(station["location_id"]),
                        "name": station.get("name"),
                        "lat": station.get("lat"),
                        "lon": station.get("lon"),
                        "active": True,
                        "updated_at": datetime.now(timezone.utc),
                    }
                },
                upsert=True,
            )
        except Exception as exc:  # keep other stations going
            errors.append({"location_id": station.get("location_id"), "error": str(exc)})
        time.sleep(0.3)
    summary = {
        "finished_at": datetime.now(timezone.utc),
        "status": "ok" if not errors else "partial",
        "stats": {"upsert_ops": total, "stations": len(stations), "errors": errors},
    }
    db[CRAWL_RUNS].update_one({"_id": run_id}, {"$set": summary})
    out = {"run_id": str(run_id), **summary["stats"], "status": summary["status"]}
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Run a single crawl then exit")
    parser.add_argument("--lookback-hours", type=int, default=None, help="Override CRAWL_LOOKBACK_HOURS")
    args = parser.parse_args()
    if args.once:
        run_once(lookback_hours=args.lookback_hours)
        return
    scheduler = BlockingScheduler()
    scheduler.add_job(
        lambda: run_once(lookback_hours=args.lookback_hours),
        "interval",
        minutes=CRAWL_INTERVAL_MINUTES,
        id="hanoi_aq_crawl",
    )
    print(
        json.dumps(
            {
                "scheduler": "started",
                "interval_minutes": CRAWL_INTERVAL_MINUTES,
                "lookback_hours": args.lookback_hours or CRAWL_LOOKBACK_HOURS,
            }
        ),
        flush=True,
    )
    run_once(lookback_hours=args.lookback_hours)
    scheduler.start()


if __name__ == "__main__":
    main()
