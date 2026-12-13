"""Recrawl 6 Hanoi stations: OpenAQ S3 + Open-Meteo weather/CAMS.

Window: 2025-10-01 00:00 -> today 23:00, Asia/Ho_Chi_Minh.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_OA = ROOT / "data" / "raw" / "openaq"
RAW_METEO = ROOT / "data" / "raw" / "openmeteo"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "recrawl"
S3 = "https://openaq-data-archive.s3.amazonaws.com"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
TZ = "Asia/Ho_Chi_Minh"
START = date(2025, 10, 1)
END = datetime.now().astimezone().date()
CENTER = (21.028, 105.854)

STATIONS = {
    2161306: {"name": "Minh Khai", "lat": 21.0500, "lon": 105.7400},
    2161292: {"name": "Luu Quang Vu", "lat": 21.0152, "lon": 105.7999},
    4946811: {"name": "Nguyen Van Cu", "lat": 21.0491, "lon": 105.8831},
    4946812: {"name": "Nhan Chinh", "lat": 21.0031, "lon": 105.7947},
    4946813: {"name": "DHBK", "lat": 21.0052, "lon": 105.8418},
    6123215: {"name": "OceanPark", "lat": 20.9933, "lon": 105.9441},
}

PPM_TO_UG = {
    "co": 28.01 / 24.45,
    "no2": 46.0055 / 24.45,
    "so2": 64.066 / 24.45,
    "o3": 47.998 / 24.45,
}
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
    "pm2_5": "cams_pm25",
    "pm10": "cams_pm10",
    "nitrogen_dioxide": "cams_no2",
    "ozone": "cams_o3",
    "dust": "cams_dust",
    "aerosol_optical_depth": "cams_aod",
}


def load_openaq_key() -> str:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("OPENAQ_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("OPENAQ_API_KEY", "")


def list_s3_keys(prefix: str) -> list[str]:
    keys = []
    token = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        response = None
        for attempt in range(5):
            try:
                response = requests.get(S3, params=params, timeout=60)
                response.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(2**attempt)
                response = None
        if response is None:
            raise RuntimeError(f"S3 list failed for {prefix}")
        root = ET.fromstring(response.text)
        keys.extend(node.text for node in root.findall("s:Contents/s:Key", S3_NS) if node.text)
        if root.findtext("s:IsTruncated", default="false", namespaces=S3_NS) != "true":
            break
        token = root.findtext("s:NextContinuationToken", default=None, namespaces=S3_NS)
        if not token:
            break
    return keys


def day_from_key(key: str) -> date | None:
    match = re.search(r"-(\d{8})\.csv\.gz$", key)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%Y%m%d").date()


def keys_in_window(location_id: int) -> list[str]:
    keys = []
    cursor = date(START.year, START.month, 1)
    last = date(END.year, END.month, 1)
    while cursor <= last:
        prefix = (
            f"records/csv.gz/locationid={location_id}/year={cursor.year}/"
            f"month={cursor.month:02d}/"
        )
        for key in list_s3_keys(prefix):
            day = day_from_key(key)
            if day is not None and START <= day <= END:
                keys.append(key)
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)
    return keys


def download_key(key: str) -> Path:
    dest = RAW_OA / key
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    response = None
    for attempt in range(5):
        try:
            response = requests.get(f"{S3}/{key}", timeout=60)
            if response.status_code == 404:
                return dest
            response.raise_for_status()
            break
        except requests.RequestException:
            time.sleep(2**attempt)
            response = None
    if response is None:
        raise RuntimeError(f"download failed for {key}")
    dest.write_bytes(response.content)
    return dest


def to_ugm3(parameter: str, units: str, value: float) -> float:
    unit = units.replace("µ", "u").replace("μ", "u").lower().replace(" ", "")
    if unit in {"ug/m3", "ug/m^3"}:
        return value
    if unit == "ppm" and parameter in PPM_TO_UG:
        return value * PPM_TO_UG[parameter]
    if unit == "ppb" and parameter in PPM_TO_UG:
        return value * PPM_TO_UG[parameter] / 1000
    return value


def hourly_from_file(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        frame = pd.read_csv(handle)
    if frame.empty:
        return frame
    cols = {c.lower(): c for c in frame.columns}
    dt_col = cols.get("datetimeutc") or cols.get("datetime") or cols.get("date.utc")
    param_col = cols.get("parameter") or cols.get("parametermeasured")
    value_col = cols.get("value")
    unit_col = cols.get("units") or cols.get("unit")
    loc_col = cols.get("locationid") or cols.get("location_id")
    sensor_col = cols.get("sensorsid") or cols.get("sensor_id") or cols.get("sensorid")
    if not all([dt_col, param_col, value_col]):
        return pd.DataFrame()
    frame = frame.rename(
        columns={
            dt_col: "datetime",
            param_col: "parameter",
            value_col: "value",
            **({unit_col: "units"} if unit_col else {}),
            **({loc_col: "location_id"} if loc_col else {}),
            **({sensor_col: "sensor_id"} if sensor_col else {}),
        }
    )
    if "units" not in frame.columns:
        frame["units"] = "µg/m³"
    if "location_id" not in frame.columns:
        match = re.search(r"locationid=(\d+)", path.as_posix())
        frame["location_id"] = int(match.group(1)) if match else math.nan
    frame["parameter"] = frame["parameter"].astype(str).str.lower()
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    frame = frame.dropna(subset=["value"])
    frame["value"] = [
        to_ugm3(p, u, v)
        for p, u, v in zip(frame["parameter"], frame["units"].astype(str), frame["value"])
    ]
    frame["hour"] = pd.to_datetime(frame["datetime"], utc=True).dt.tz_convert(TZ).dt.floor("h")
    group_cols = ["location_id", "hour", "parameter"]
    if "sensor_id" in frame.columns:
        group_cols.append("sensor_id")
    return frame.groupby(group_cols, as_index=False).agg(value=("value", "mean"), n=("value", "size"))


def choose_sensors(hourly: pd.DataFrame) -> pd.DataFrame:
    if hourly.empty or "sensor_id" not in hourly.columns:
        return hourly
    kept = []
    for (_, _), group in hourly.groupby(["location_id", "parameter"]):
        counts = group.groupby("sensor_id")["hour"].nunique().sort_values(ascending=False)
        kept.append(group[group["sensor_id"] == counts.index[0]])
    return pd.concat(kept, ignore_index=True) if kept else hourly


def request_json(url: str, params: dict | None = None) -> dict:
    last = None
    for attempt in range(5):
        response = requests.get(url, params=params, timeout=90)
        if response.status_code in {429} or response.status_code >= 500:
            time.sleep(2**attempt)
            last = response
            continue
        response.raise_for_status()
        return response.json()
    last.raise_for_status()
    raise RuntimeError(url)


def fetch_weather(meta: pd.DataFrame) -> pd.DataFrame:
    RAW_METEO.mkdir(parents=True, exist_ok=True)
    frames = []
    for row in meta.itertuples(index=False):
        params = {
            "latitude": row.lat,
            "longitude": row.lon,
            "start_date": START.isoformat(),
            "end_date": END.isoformat(),
            "hourly": ",".join(WEATHER_FIELDS),
            "timezone": TZ,
        }
        payload = request_json("https://archive-api.open-meteo.com/v1/archive", params)
        (RAW_METEO / f"weather_{row.location_id}.json").write_text(
            json.dumps({"location_id": row.location_id, "n": len((payload.get("hourly") or {}).get("time") or [])}),
            encoding="utf-8",
        )
        hourly = payload.get("hourly") or {}
        times = hourly.get("time") or []
        frame = pd.DataFrame({"hour": pd.to_datetime(times)})
        if frame.empty:
            continue
        frame["hour"] = frame["hour"].dt.tz_localize(TZ)
        for field in WEATHER_FIELDS:
            frame[field] = hourly.get(field)
        frame["location_id"] = int(row.location_id)
        # wind components
        rad = np.deg2rad(frame["wind_direction_10m"].astype(float))
        frame["wind_u"] = -frame["wind_speed_10m"].astype(float) * np.sin(rad)
        frame["wind_v"] = -frame["wind_speed_10m"].astype(float) * np.cos(rad)
        frames.append(frame.drop(columns=["wind_direction_10m"]))
        time.sleep(0.4)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_cams() -> pd.DataFrame:
    RAW_METEO.mkdir(parents=True, exist_ok=True)
    # Open-Meteo air-quality history: chunk by ~90 days to be safe
    chunks = []
    cursor = START
    while cursor <= END:
        chunk_end = min(cursor + timedelta(days=89), END)
        params = {
            "latitude": CENTER[0],
            "longitude": CENTER[1],
            "start_date": cursor.isoformat(),
            "end_date": chunk_end.isoformat(),
            "hourly": ",".join(CAMS_MAP.keys()),
            "domains": "cams_global",
            "timezone": TZ,
        }
        payload = request_json("https://air-quality-api.open-meteo.com/v1/air-quality", params)
        hourly = payload.get("hourly") or {}
        frame = pd.DataFrame({"hour": pd.to_datetime(hourly.get("time") or [])})
        if not frame.empty:
            frame["hour"] = frame["hour"].dt.tz_localize(TZ)
            for src, dst in CAMS_MAP.items():
                frame[dst] = hourly.get(src)
            chunks.append(frame)
        cursor = chunk_end + timedelta(days=1)
        time.sleep(0.4)
    cams = pd.concat(chunks, ignore_index=True).drop_duplicates("hour") if chunks else pd.DataFrame()
    (RAW_METEO / "cams_hanoi.json").write_text(
        json.dumps({"n": len(cams), "start": str(START), "end": str(END)}),
        encoding="utf-8",
    )
    return cams


def enrich_meta_from_api(meta: pd.DataFrame, api_key: str) -> pd.DataFrame:
    if not api_key:
        meta["provider"] = None
        meta["discovery"] = "manual"
        return meta
    headers = {"X-API-Key": api_key}
    rows = []
    for loc_id in meta["location_id"]:
        r = requests.get(f"https://api.openaq.org/v3/locations/{loc_id}", headers=headers, timeout=45)
        if not r.ok:
            rows.append({"location_id": int(loc_id)})
            continue
        body = r.json()
        loc = (body.get("results") or [body])[0]
        coords = loc.get("coordinates") or {}
        licenses = loc.get("licenses") or []
        lic = licenses[0] if licenses else {}
        rows.append(
            {
                "location_id": int(loc_id),
                "api_name": loc.get("name"),
                "lat": coords.get("latitude"),
                "lon": coords.get("longitude"),
                "provider": (loc.get("provider") or {}).get("name"),
                "provider_id": (loc.get("provider") or {}).get("id"),
                "is_monitor": loc.get("isMonitor"),
                "license_name": lic.get("name"),
                "datetime_last": loc.get("datetimeLast"),
                "discovery": "openaq-api",
            }
        )
        time.sleep(0.2)
    api_df = pd.DataFrame(rows)
    out = meta.merge(api_df, on="location_id", how="left", suffixes=("", "_api"))
    out["lat"] = out["lat_api"].combine_first(out["lat"])
    out["lon"] = out["lon_api"].combine_first(out["lon"])
    out["name"] = out["name"]
    return out.drop(columns=[c for c in out.columns if c.endswith("_api")], errors="ignore")


def add_calendar_and_lags(hours: pd.DataFrame) -> pd.DataFrame:
    hours = hours.sort_values(["location_id", "hour"]).copy()
    hours["hour_of_day"] = hours["hour"].dt.hour
    hours["day_of_week"] = hours["hour"].dt.dayofweek
    hours["month"] = hours["hour"].dt.month
    hours["is_dry_season"] = hours["month"].isin([11, 12, 1, 2, 3, 4]).astype(int)
    hours["hour_sin"] = np.sin(2 * np.pi * hours["hour_of_day"] / 24)
    hours["hour_cos"] = np.cos(2 * np.pi * hours["hour_of_day"] / 24)
    hours["dow_sin"] = np.sin(2 * np.pi * hours["day_of_week"] / 7)
    hours["dow_cos"] = np.cos(2 * np.pi * hours["day_of_week"] / 7)
    parts = []
    for _, g in hours.groupby("location_id", sort=False):
        g = g.copy()
        g["pm25_next"] = g["pm25"].shift(-1)
        g["pm25_lag1"] = g["pm25"].shift(1)
        g["pm25_lag24"] = g["pm25"].shift(24)
        g["pm25_lag168"] = g["pm25"].shift(168)
        g["pm25_roll_3h"] = g["pm25"].rolling(3, min_periods=1).mean()
        g["pm25_roll_24h"] = g["pm25"].rolling(24, min_periods=1).mean()
        g["pm25_roll_168h"] = g["pm25"].rolling(168, min_periods=1).mean()
        g["pm25_roll_24h_std"] = g["pm25"].rolling(24, min_periods=2).std()
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def gap_table(hours: pd.DataFrame) -> pd.DataFrame:
    rows = []
    expected = hours.groupby("location_id").size()
    for loc_id, g in hours.groupby("location_id"):
        pm = g["pm25"]
        nn = int(pm.notna().sum())
        miss = pm.isna().astype(int).tolist()
        gaps, cur = [], 0
        for v in miss:
            if v:
                cur += 1
            elif cur:
                gaps.append(cur)
                cur = 0
        if cur:
            gaps.append(cur)
        rows.append(
            {
                "location_id": int(loc_id),
                "pm25_hours": nn,
                "expected_hours": int(expected.loc[loc_id]),
                "pm25_coverage": nn / int(expected.loc[loc_id]),
                "n_gaps": len(gaps),
                "max_gap_hours": max(gaps) if gaps else 0,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    print(f"RECRAWL {START} -> {END} ({TZ})", flush=True)

    meta = pd.DataFrame(
        [
            {"location_id": lid, "name": info["name"], "lat": info["lat"], "lon": info["lon"]}
            for lid, info in STATIONS.items()
        ]
    )
    meta = enrich_meta_from_api(meta, load_openaq_key())

    all_keys = []
    for loc_id, info in STATIONS.items():
        keys = keys_in_window(loc_id)
        print(f"  {info['name']} ({loc_id}): {len(keys)} files", flush=True)
        all_keys.extend(keys)
    print(f"download {len(all_keys)} files", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(download_key, k) for k in all_keys]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 100 == 0 or done == len(all_keys):
                print(f"  downloaded {done}/{len(all_keys)}", flush=True)

    frames = []
    for key in all_keys:
        part = hourly_from_file(RAW_OA / key)
        if not part.empty:
            frames.append(part)
    print(f"parsed {len(frames)} files", flush=True)
    long = choose_sensors(pd.concat(frames, ignore_index=True)) if frames else pd.DataFrame()

    axis = pd.date_range(
        start=pd.Timestamp(START, tz=TZ),
        end=pd.Timestamp(datetime.combine(END, datetime.max.time()), tz=TZ).floor("h"),
        freq="h",
    )
    wide_parts = []
    if not long.empty:
        wide = (
            long.pivot_table(
                index=["location_id", "hour"],
                columns="parameter",
                values="value",
                aggfunc="mean",
            )
            .reset_index()
        )
        for loc_id in STATIONS:
            g = wide[wide["location_id"] == loc_id].set_index("hour").reindex(axis)
            g["location_id"] = loc_id
            wide_parts.append(g.rename_axis("hour").reset_index())
    else:
        for loc_id in STATIONS:
            g = pd.DataFrame({"hour": axis, "location_id": loc_id})
            wide_parts.append(g)
    hours = pd.concat(wide_parts, ignore_index=True)

    print("fetch weather + cams", flush=True)
    weather = fetch_weather(meta)
    cams = fetch_cams()
    if not weather.empty:
        hours = hours.merge(weather, on=["location_id", "hour"], how="left")
    if not cams.empty:
        hours = hours.merge(cams, on="hour", how="left")
    hours = add_calendar_and_lags(hours)

    gaps = gap_table(hours)
    meta = meta.merge(gaps, on="location_id", how="left")
    meta["in_train"] = meta["pm25_coverage"] >= 0.60
    meta["n_files"] = meta["location_id"].map(
        {lid: sum(1 for k in all_keys if f"locationid={lid}/" in k) for lid in STATIONS}
    )
    hours = hours.merge(meta[["location_id", "in_train"]], on="location_id", how="left")
    hours["source_pm"] = "openaq"
    hours["source_weather"] = "era5"
    hours["source_cams"] = "cams_global"
    hours["model_v1_ok"] = (
        hours[["pm25_next", "pm25_lag1", "pm25_lag24", "wind_speed_10m"]].notna().all(axis=1)
        & hours["in_train"]
    )

    meta.to_csv(INTERIM / "stations.csv", index=False)
    hours.to_parquet(INTERIM / "hourly_hanoi.parquet", index=False)

    summary = {
        "start": str(START),
        "end": str(END),
        "expected_hours_per_station": int(len(axis)),
        "stations": int(len(meta)),
        "train_stations": int(meta["in_train"].sum()),
        "rows": int(len(hours)),
        "model_v1_rows": int(hours["model_v1_ok"].sum()),
        "s3_files": len(all_keys),
        "coverage": meta[["location_id", "name", "pm25_coverage", "n_gaps", "max_gap_hours", "in_train", "n_files"]]
        .assign(pm25_coverage=lambda d: d["pm25_coverage"].round(4))
        .to_dict(orient="records"),
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
