"""Fill recent OpenAQ hours from API v3 when S3 archive still lags.

Only writes `pm25` / pollutant fields when the hourly table is missing a station
label. Does not overwrite existing OpenAQ S3 values.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
TZ = "Asia/Ho_Chi_Minh"
STATIONS = [2161292, 2161306, 4946811, 4946812, 4946813, 6123215]
LOOKBACK_DAYS = 10


def load_key() -> str:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENAQ_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("OPENAQ_API_KEY", "")


def api_get(url: str, key: str, params: dict | None = None) -> dict | None:
    headers = {"X-API-Key": key} if key else {}
    for attempt in range(5):
        response = requests.get(url, headers=headers, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(2**attempt)
            continue
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"OpenAQ rate-limited: {url}")


def sensor_from_choice(location_id: int) -> int | None:
    path = INTERIM / "sensor_choice.csv"
    if not path.exists():
        return None
    choice = pd.read_csv(path)
    hit = choice[(choice["location_id"] == location_id) & (choice["parameter"].astype(str).str.lower() == "pm25")]
    if hit.empty:
        return None
    return int(hit.iloc[0]["sensors_id"])


def pm25_sensor_id(location_id: int, key: str) -> int | None:
    payload = api_get(f"https://api.openaq.org/v3/locations/{location_id}", key)
    if payload:
        results = payload.get("results") or []
        if results:
            for sensor in results[0].get("sensors") or []:
                name = ((sensor.get("parameter") or {}).get("name") or "").lower()
                if name in {"pm25", "pm2.5"}:
                    return int(sensor["id"])
    return sensor_from_choice(location_id)


def fetch_measurements(sensor_id: int, key: str, start: datetime, end: datetime) -> list[dict]:
    rows = []
    page = 1
    while page <= 30:
        payload = api_get(
            f"https://api.openaq.org/v3/sensors/{sensor_id}/measurements",
            key,
            {
                "datetime_from": start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                "datetime_to": end.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                "limit": 1000,
                "page": page,
            },
        )
        if not payload:
            break
        batch = payload.get("results") or []
        rows.extend(batch)
        if len(batch) < 1000:
            break
        page += 1
        time.sleep(0.15)
    return rows


def measurements_to_hours(items: list[dict]) -> dict[pd.Timestamp, float]:
    buckets: dict[pd.Timestamp, list[float]] = {}
    for item in items:
        stamp = ((item.get("datetime") or {}).get("utc")) or ((item.get("period") or {}).get("datetimeFrom") or {}).get("utc")
        value = item.get("value")
        if stamp is None or value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number < 0:
            continue
        hour = pd.Timestamp(stamp).tz_convert(TZ).floor("h")
        buckets.setdefault(hour, []).append(number)
    return {hour: float(sum(vals) / len(vals)) for hour, vals in buckets.items() if vals}


def fetch_hours(sensor_id: int, key: str, start: datetime, end: datetime) -> list[dict]:
    rows = []
    page = 1
    while page <= 20:
        payload = api_get(
            f"https://api.openaq.org/v3/sensors/{sensor_id}/hours",
            key,
            {
                "datetime_from": start.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                "datetime_to": end.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
                "limit": 1000,
                "page": page,
            },
        )
        if not payload:
            break
        batch = payload.get("results") or []
        rows.extend(batch)
        if len(batch) < 1000:
            break
        page += 1
        time.sleep(0.15)
    return rows


def hour_value(item: dict) -> tuple[pd.Timestamp, float] | None:
    period = item.get("period") or {}
    stamp = ((period.get("datetimeFrom") or {}).get("utc")) or ((item.get("datetime") or {}).get("utc"))
    value = item.get("value")
    if stamp is None or value is None:
        summary = item.get("summary") or {}
        value = summary.get("avg", value)
    if stamp is None or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number < 0:
        return None
    hour = pd.Timestamp(stamp).tz_convert(TZ).floor("h")
    return hour, number


def main() -> None:
    key = load_key()
    if not key:
        raise SystemExit("OPENAQ_API_KEY missing")

    hours = pd.read_parquet(INTERIM / "hourly_hanoi.parquet")
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert(TZ)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=LOOKBACK_DAYS)

    filled = 0
    per_station = {}
    for lid in STATIONS:
        sensor_id = pm25_sensor_id(lid, key)
        if sensor_id is None:
            per_station[str(lid)] = {"sensor": None, "api_hours": 0, "filled": 0}
            continue
        try:
            api_rows = fetch_hours(sensor_id, key, start, end)
        except Exception as exc:  # noqa: BLE001
            per_station[str(lid)] = {"sensor": sensor_id, "api_hours": 0, "filled": 0, "error": str(exc)}
            print(json.dumps({"location_id": lid, **per_station[str(lid)]}, ensure_ascii=False), flush=True)
            continue
        n_fill = 0
        for item in api_rows:
            parsed = hour_value(item)
            if parsed is None:
                continue
            hour, value = parsed
            mask = (hours["location_id"] == lid) & (hours["hour"] == hour)
            if not mask.any():
                continue
            current = hours.loc[mask, "pm25"]
            if current.isna().all():
                hours.loc[mask, "pm25"] = value
                n_fill += 1
        meas_start = end - timedelta(days=2)
        meas = measurements_to_hours(fetch_measurements(sensor_id, key, meas_start, end))
        n_meas = 0
        for hour, value in meas.items():
            mask = (hours["location_id"] == lid) & (hours["hour"] == hour)
            if not mask.any():
                continue
            if hours.loc[mask, "pm25"].isna().all():
                hours.loc[mask, "pm25"] = value
                n_fill += 1
                n_meas += 1
        filled += n_fill
        per_station[str(lid)] = {
            "sensor": sensor_id,
            "api_hours": len(api_rows),
            "meas_hours": len(meas),
            "filled": n_fill,
            "filled_from_measurements": n_meas,
        }
        print(json.dumps({"location_id": lid, **per_station[str(lid)]}, ensure_ascii=False), flush=True)

    hours = hours.sort_values(["location_id", "hour"])
    hours["pm25_next"] = hours.groupby("location_id")["pm25"].shift(-1)
    hours.to_parquet(INTERIM / "hourly_hanoi.parquet", index=False)
    summary = {
        "filled": filled,
        "hour_max": str(hours["hour"].max()),
        "pm25_last": str(hours.dropna(subset=["pm25"])["hour"].max()),
        "stations": per_station,
    }
    print("DONE", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
