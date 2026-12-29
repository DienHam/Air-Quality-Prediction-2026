"""Fill hours where a station has no OpenAQ PM2.5, using APIs already in .env.

Priority for display / live features:
1. OpenAQ station label (never overwritten)
2. OpenWeather Air Pollution at the station lat/lon
3. CAMS via Open-Meteo

WAQI iaqi.pm25 is an AQI index, not µg/m³, and the nearest WAQI feeds are stale,
so WAQI is recorded in the report and not used as a concentration fill.
Google Air Quality and IQAir keys are not configured.

Writes:
- data/interim/hourly_dashboard.parquet  (display series + source tags)
- patches data/interim/hourly_train_six.parquet pm25 / pm25_train for live scoring
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "dashboard_fill"
TZ = "Asia/Ho_Chi_Minh"
REFRESH_DAYS = 3
STATIONS = {
    2161306: "Minh Khai",
    2161292: "Luu Quang Vu",
    4946811: "Nguyen Van Cu",
    4946812: "Nhan Chinh",
    4946813: "DHBK",
    6123215: "OceanPark",
}


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def openweather_history(appid: str, lat: float, lon: float, start_ts: int, end_ts: int) -> pd.DataFrame:
    rows = []
    cursor = start_ts
    chunk = 24 * 3600
    while cursor < end_ts:
        stop = min(cursor + chunk, end_ts)
        payload = None
        for attempt in range(4):
            try:
                response = requests.get(
                    "https://api.openweathermap.org/data/2.5/air_pollution/history",
                    params={"lat": lat, "lon": lon, "start": cursor, "end": stop, "appid": appid},
                    timeout=25,
                )
                if response.status_code == 200:
                    payload = response.json()
                    break
            except requests.RequestException:
                payload = None
            time.sleep(1.5 * (attempt + 1))
        if payload:
            for item in payload.get("list") or []:
                components = item.get("components") or {}
                rows.append(
                    {
                        "time_utc": pd.to_datetime(item["dt"], unit="s", utc=True),
                        "owm_pm25": components.get("pm2_5"),
                        "owm_pm10": components.get("pm10"),
                    }
                )
        cursor = stop
        time.sleep(0.15)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["hour"] = frame["time_utc"].dt.tz_convert(TZ).dt.floor("h")
    return frame.drop_duplicates(["hour"], keep="last")


def cams_recent(lat: float, lon: float) -> pd.DataFrame:
    response = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": lat,
            "longitude": lon,
            "hourly": "pm2_5,pm10",
            "timezone": TZ,
            "past_days": REFRESH_DAYS,
            "forecast_days": 1,
        },
        timeout=40,
    )
    response.raise_for_status()
    hourly = response.json().get("hourly") or {}
    frame = pd.DataFrame(
        {
            "hour": pd.to_datetime(hourly.get("time") or []).tz_localize(TZ),
            "cams_pm25_live": hourly.get("pm2_5") or [],
            "cams_pm10_live": hourly.get("pm10") or [],
        }
    )
    return frame.dropna(subset=["hour"])


def load_owm_cache() -> pd.DataFrame:
    parts = []
    for name in ("hourly_train_six.parquet", "hourly_nontrain_alt_fill.parquet"):
        path = INTERIM / name
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        cols = [c for c in ["location_id", "hour", "owm_pm25", "owm_pm10"] if c in frame.columns]
        if "owm_pm25" not in cols:
            continue
        part = frame[cols].copy()
        part["hour"] = pd.to_datetime(part["hour"], utc=True).dt.tz_convert(TZ)
        part["location_id"] = part["location_id"].astype(int)
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=["location_id", "hour", "owm_pm25", "owm_pm10"])
    cached = pd.concat(parts, ignore_index=True)
    return cached.drop_duplicates(["location_id", "hour"], keep="last")


def fill_series(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["pm25_openaq"] = out["pm25"]
    out["pm10_openaq"] = out["pm10"] if "pm10" in out.columns else pd.NA
    out["pm25_filled"] = out["pm25_openaq"]
    out["pm10_filled"] = out["pm10_openaq"]
    out["pm25_fill_source"] = pd.NA
    out.loc[out["pm25_openaq"].notna(), "pm25_fill_source"] = "openaq"

    owm_fill = out["pm25_filled"].isna() & out["owm_pm25"].notna()
    out.loc[owm_fill, "pm25_filled"] = out.loc[owm_fill, "owm_pm25"]
    out.loc[owm_fill, "pm25_fill_source"] = "openweather"
    owm_pm10 = out["pm10_filled"].isna() & out["owm_pm10"].notna()
    out.loc[owm_pm10, "pm10_filled"] = out.loc[owm_pm10, "owm_pm10"]

    cams_pm25 = out["cams_pm25_live"].where(out["cams_pm25_live"].notna(), out["cams_pm25"])
    cams_pm10 = out["cams_pm10_live"].where(out["cams_pm10_live"].notna(), out.get("cams_pm10"))
    cams_fill = out["pm25_filled"].isna() & cams_pm25.notna()
    out.loc[cams_fill, "pm25_filled"] = cams_pm25[cams_fill]
    out.loc[cams_fill, "pm25_fill_source"] = "cams_openmeteo"
    cams_pm10_fill = out["pm10_filled"].isna() & cams_pm10.notna()
    out.loc[cams_pm10_fill, "pm10_filled"] = cams_pm10[cams_pm10_fill]
    return out


def patch_train_six(dashboard: pd.DataFrame) -> None:
    path = INTERIM / "hourly_train_six.parquet"
    if not path.exists():
        return
    train = pd.read_parquet(path)
    train["hour"] = pd.to_datetime(train["hour"], utc=True).dt.tz_convert(TZ)
    train["location_id"] = train["location_id"].astype(int)
    keep = dashboard[
        ["location_id", "hour", "pm25_openaq", "pm25_filled", "pm25_fill_source", "owm_pm25", "owm_pm10"]
    ].copy()
    train = train.drop(columns=["pm25_openaq", "pm25_train", "pm25_source", "owm_pm25", "owm_pm10"], errors="ignore")
    train = train.merge(keep, on=["location_id", "hour"], how="left")
    train["pm25"] = train["pm25_openaq"].where(train["pm25_openaq"].notna(), train["pm25"])
    train["pm25_train"] = train["pm25_filled"]
    train["pm25_source"] = train["pm25_fill_source"]
    train.to_parquet(path, index=False)


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    env = load_env()
    hours = pd.read_parquet(INTERIM / "hourly_hanoi.parquet")
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert(TZ)
    hours["location_id"] = hours["location_id"].astype(int)
    stations = pd.read_csv(INTERIM / "stations.csv")
    stations["location_id"] = stations["location_id"].astype(int)

    owm = load_owm_cache()
    owm_key = env.get("OPENWEATHER_API_KEY", "")
    cams_parts = []
    refresh_start = hours["hour"].max() - pd.Timedelta(days=REFRESH_DAYS)
    start_ts = int(refresh_start.tz_convert("UTC").timestamp())
    end_ts = int((hours["hour"].max() + pd.Timedelta(hours=1)).tz_convert("UTC").timestamp())

    for row in stations.itertuples(index=False):
        lid = int(row.location_id)
        name = STATIONS.get(lid, str(row.name))
        print(f"refresh {name}", flush=True)
        if owm_key:
            fresh = openweather_history(owm_key, float(row.lat), float(row.lon), start_ts, end_ts)
            if not fresh.empty:
                fresh["location_id"] = lid
                owm = pd.concat([owm, fresh[["location_id", "hour", "owm_pm25", "owm_pm10"]]], ignore_index=True)
                owm = owm.drop_duplicates(["location_id", "hour"], keep="last")
                print(f"  owm {len(fresh)} hours", flush=True)
        try:
            cams = cams_recent(float(row.lat), float(row.lon))
            cams["location_id"] = lid
            cams_parts.append(cams)
            print(f"  cams {len(cams)} hours", flush=True)
        except requests.RequestException as exc:
            print(f"  cams failed {exc}", flush=True)

    merged = hours.merge(owm, on=["location_id", "hour"], how="left")
    if cams_parts:
        merged = merged.merge(pd.concat(cams_parts, ignore_index=True), on=["location_id", "hour"], how="left")
    else:
        merged["cams_pm25_live"] = pd.NA
        merged["cams_pm10_live"] = pd.NA

    filled = fill_series(merged)
    filled.to_parquet(INTERIM / "hourly_dashboard.parquet", index=False)
    patch_train_six(filled)

    observed = filled.dropna(subset=["pm25_openaq"])
    as_of = observed["hour"].max() if not observed.empty else filled["hour"].max()
    report = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "asOf": as_of.isoformat(),
        "priority": ["openaq", "openweather", "cams_openmeteo"],
        "skipped": {
            "waqi": "iaqi.pm25 is AQI, nearest feeds stale",
            "google_air_quality": "GOOGLE_MAPS_API_KEY missing",
            "iqair": "IQAIR_API_KEY missing",
            "airgradient": "public endpoint requires token",
        },
        "stations": {},
    }
    print(f"asOf {as_of}", flush=True)
    for lid, name in STATIONS.items():
        g = filled[filled["location_id"] == lid]
        now = g[g["hour"] == as_of]
        last_openaq = g.dropna(subset=["pm25_openaq"])
        station_report = {
            "name": name,
            "openaq_last": None
            if last_openaq.empty
            else {
                "hour": last_openaq.iloc[-1]["hour"].isoformat(),
                "pm25": round(float(last_openaq.iloc[-1]["pm25_openaq"]), 2),
            },
            "asOf_pm25": None if now.empty or pd.isna(now.iloc[0]["pm25_filled"]) else round(float(now.iloc[0]["pm25_filled"]), 2),
            "asOf_source": None if now.empty or pd.isna(now.iloc[0]["pm25_fill_source"]) else str(now.iloc[0]["pm25_fill_source"]),
            "filled_hours": int(g["pm25_filled"].notna().sum()),
            "source_counts": g["pm25_fill_source"].value_counts(dropna=False).astype(int).to_dict(),
        }
        report["stations"][str(lid)] = station_report
        print(
            f"{name}: openaq_last={station_report['openaq_last']} "
            f"asOf={station_report['asOf_pm25']} source={station_report['asOf_source']}",
            flush=True,
        )

    (REPORTS / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE", INTERIM / "hourly_dashboard.parquet", flush=True)


if __name__ == "__main__":
    main()
