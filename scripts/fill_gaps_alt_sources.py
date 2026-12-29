"""Try alternative sources for hours where OpenAQ S3 has no PM2.5 on 3 non-train stations.

Sources (with keys already in .env where needed):
- OpenWeather Air Pollution history (point model at lat/lon)
- WAQI station feeds / map (live + limited; history API not free)
- Open-Meteo CAMS already in hourly table as cams_pm25 (model background)

Writes parallel columns / side tables — does NOT overwrite OpenAQ pm25 labels.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw" / "alt_fill"
REPORTS = ROOT / "reports" / "alt_fill"
TZ = "Asia/Ho_Chi_Minh"

TARGETS = {
    2161306: "Minh Khai",
    2161292: "Luu Quang Vu",
    4946811: "Nguyen Van Cu",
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


def save(name: str, payload) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def waqi_map(token: str, stations: pd.DataFrame) -> list[dict]:
    # pad bbox around all targets
    lat = stations["lat"]
    lon = stations["lon"]
    latlng = f"{lat.min()-0.15},{lon.min()-0.15},{lat.max()+0.15},{lon.max()+0.15}"
    r = requests.get(
        "https://api.waqi.info/map/bounds/",
        params={"token": token, "latlng": latlng},
        timeout=45,
    )
    body = r.json()
    save("waqi_map", body)
    return body.get("data") if isinstance(body.get("data"), list) else []


def waqi_feed(token: str, uid: int) -> dict:
    r = requests.get(
        f"https://api.waqi.info/feed/@{uid}/",
        params={"token": token},
        timeout=45,
    )
    return r.json()


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    from math import asin, cos, radians, sin, sqrt

    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(a))


def openweather_history(appid: str, lat: float, lon: float, start_ts: int, end_ts: int) -> list[dict]:
    # 7-day windows currently 504 on OpenWeather; 2-day chunks stay reliable.
    rows = []
    cursor = start_ts
    chunk = 1 * 24 * 3600
    while cursor < end_ts:
        stop = min(cursor + chunk, end_ts)
        payload = None
        last_error = None
        for attempt in range(4):
            try:
                r = requests.get(
                    "https://api.openweathermap.org/data/2.5/air_pollution/history",
                    params={"lat": lat, "lon": lon, "start": cursor, "end": stop, "appid": appid},
                    timeout=25,
                )
                if r.status_code == 200:
                    payload = r.json()
                    break
                last_error = {"_error": r.status_code, "text": r.text[:200], "start": cursor, "end": stop}
            except requests.RequestException as exc:
                last_error = {"_error": "request", "text": str(exc)[:200], "start": cursor, "end": stop}
            time.sleep(1.5 * (attempt + 1))
        if payload is None:
            rows.append(last_error or {"_error": "unknown", "start": cursor, "end": stop})
        else:
            rows.extend(payload.get("list") or [])
        cursor = stop
        time.sleep(0.2)
    return rows


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    env = load_env()
    hours = pd.read_parquet(INTERIM / "hourly_hanoi.parquet")
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert(TZ)
    stations = pd.read_csv(INTERIM / "stations.csv")
    stations = stations[stations["location_id"].isin(TARGETS)].copy()

    report: dict = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "note": "Alternative fills are tagged by source. Do not treat OpenWeather/CAMS as station labels for MAE.",
        "stations": {},
    }

    # --- WAQI: find nearest feeds ---
    waqi_token = env.get("WAQI_TOKEN", "")
    waqi_matches = {}
    if waqi_token:
        mapped = waqi_map(waqi_token, stations)
        # feeds often omit geo in map payload; query known HN uids + search
        candidates = []
        for item in mapped:
            uid = item.get("uid")
            name = (item.get("station") or {}).get("name")
            geo = (item.get("station") or {}).get("geo")
            feed = waqi_feed(waqi_token, int(uid)) if uid is not None else {}
            data = feed.get("data") if feed.get("status") == "ok" else None
            city = (data or {}).get("city") or {}
            geo2 = city.get("geo") or geo
            iaqi = (data or {}).get("iaqi") or {}
            candidates.append(
                {
                    "uid": uid,
                    "name": name or city.get("name"),
                    "aqi": item.get("aqi") if item.get("aqi") != "-" else (data or {}).get("aqi"),
                    "geo": geo2,
                    "pm25": (iaqi.get("pm25") or {}).get("v"),
                    "time": ((data or {}).get("time") or {}).get("iso"),
                }
            )
            time.sleep(0.2)
        save("waqi_candidates", candidates)

        for row in stations.itertuples(index=False):
            best = None
            best_d = 1e9
            for c in candidates:
                geo = c.get("geo")
                if not geo or len(geo) < 2:
                    continue
                d = haversine_km(row.lat, row.lon, float(geo[0]), float(geo[1]))
                if d < best_d:
                    best_d = d
                    best = {**c, "distance_km": round(d, 3)}
            waqi_matches[int(row.location_id)] = best
            # also try name search
            q = requests.get(
                "https://api.waqi.info/search/",
                params={"token": waqi_token, "keyword": row.name.split()[0]},
                timeout=45,
            ).json()
            save(f"waqi_search_{row.location_id}", q)
    else:
        report["waqi"] = "no_token"

    # --- OpenWeather history for full window at each point ---
    owm_key = env.get("OPENWEATHER_API_KEY", "")
    owm_frames = {}
    cached_alt = INTERIM / "hourly_nontrain_alt_fill.parquet"
    cached = pd.DataFrame()
    if cached_alt.exists():
        cached = pd.read_parquet(cached_alt)
        cached["hour"] = pd.to_datetime(cached["hour"], utc=True).dt.tz_convert(TZ)
    if owm_key:
        for row in stations.itertuples(index=False):
            g = hours[hours["location_id"] == row.location_id]
            start_ts = int(g["hour"].min().tz_convert("UTC").timestamp())
            end_ts = int(g["hour"].max().tz_convert("UTC").timestamp())
            prev = cached[cached["location_id"] == int(row.location_id)] if not cached.empty else pd.DataFrame()
            recent_start = int((g["hour"].max() - pd.Timedelta(days=4)).tz_convert("UTC").timestamp())
            start_ts = max(start_ts, recent_start)
            print(f"OpenWeather history {row.name} {start_ts}->{end_ts}", flush=True)
            raw_list = openweather_history(owm_key, float(row.lat), float(row.lon), start_ts, end_ts)
            save(f"openweather_raw_{row.location_id}", {"n": len(raw_list), "sample": raw_list[:2]})
            rows = []
            for item in raw_list:
                if "_error" in item:
                    continue
                components = item.get("components") or {}
                rows.append(
                    {
                        "location_id": int(row.location_id),
                        "time_utc": pd.to_datetime(item["dt"], unit="s", utc=True),
                        "owm_pm25": components.get("pm2_5"),
                        "owm_pm10": components.get("pm10"),
                        "owm_aqi": (item.get("main") or {}).get("aqi"),
                    }
                )
            frame = pd.DataFrame(rows)
            if not frame.empty:
                frame["hour"] = frame["time_utc"].dt.tz_convert(TZ).dt.floor("h")
                frame = frame.drop_duplicates(["location_id", "hour"], keep="last")
            if not prev.empty:
                keep_cols = [c for c in ["location_id", "hour", "owm_pm25", "owm_pm10", "owm_aqi"] if c in prev.columns]
                frame = pd.concat([prev[keep_cols], frame], ignore_index=True)
                frame = frame.drop_duplicates(["location_id", "hour"], keep="last")
            owm_frames[int(row.location_id)] = frame
            print(f"  got {len(frame)} hourly points", flush=True)
    else:
        report["openweather"] = "no_key"

    # --- Evaluate fill potential ---
    fill_rows = []
    merged_parts = []
    for lid, name in TARGETS.items():
        g = hours[hours["location_id"] == lid][
            ["hour", "location_id", "pm25", "cams_pm25"]
        ].copy()
        miss = g["pm25"].isna()
        owm = owm_frames.get(lid, pd.DataFrame())
        if not owm.empty:
            g = g.merge(owm[["hour", "owm_pm25", "owm_pm10", "owm_aqi"]], on="hour", how="left")
        else:
            g["owm_pm25"] = pd.NA
            g["owm_pm10"] = pd.NA
            g["owm_aqi"] = pd.NA

        # proposed fill: OpenAQ first, else OWM, else CAMS (explicit source)
        g["pm25_filled"] = g["pm25"]
        g["pm25_fill_source"] = "openaq"
        g.loc[g["pm25"].isna() & g["owm_pm25"].notna(), "pm25_filled"] = g["owm_pm25"]
        g.loc[g["pm25"].isna() & g["owm_pm25"].notna(), "pm25_fill_source"] = "openweather"
        still = g["pm25_filled"].isna()
        g.loc[still & g["cams_pm25"].notna(), "pm25_filled"] = g["cams_pm25"]
        g.loc[still & g["cams_pm25"].notna(), "pm25_fill_source"] = "cams_openmeteo"

        n = len(g)
        openaq_n = int(g["pm25"].notna().sum())
        owm_gap_n = int((miss & g["owm_pm25"].notna()).sum())
        cams_gap_n = int((miss & g["cams_pm25"].notna()).sum())
        filled_n = int(g["pm25_filled"].notna().sum())
        waqi = waqi_matches.get(lid)

        station_report = {
            "name": name,
            "hours": n,
            "openaq_coverage": round(openaq_n / n, 4),
            "missing_openaq": int(miss.sum()),
            "openweather_points": int(g["owm_pm25"].notna().sum()),
            "openweather_fills_gaps": owm_gap_n,
            "cams_fills_gaps": cams_gap_n,
            "coverage_if_owm_fill": round(
                (openaq_n + owm_gap_n) / n,
                4,
            ),
            "coverage_if_owm_then_cams": round(filled_n / n, 4),
            "meets_60_with_owm": (openaq_n + owm_gap_n) / n >= 0.60,
            "meets_60_with_owm_cams": filled_n / n >= 0.60,
            "waqi_nearest": waqi,
            "source_counts": g["pm25_fill_source"].value_counts(dropna=False).to_dict(),
        }
        report["stations"][str(lid)] = station_report
        fill_rows.append({"location_id": lid, **{k: v for k, v in station_report.items() if k != "waqi_nearest"}})
        merged_parts.append(g)
        print(
            f"{name}: openaq={station_report['openaq_coverage']:.1%} "
            f"owm_gap_fill={owm_gap_n} -> cov_owm={station_report['coverage_if_owm_fill']:.1%} "
            f"cov_owm+cams={station_report['coverage_if_owm_then_cams']:.1%} "
            f"waqi={waqi}",
            flush=True,
        )

    filled = pd.concat(merged_parts, ignore_index=True)
    filled.to_parquet(INTERIM / "hourly_nontrain_alt_fill.parquet", index=False)
    pd.DataFrame(fill_rows).to_csv(REPORTS / "coverage_alt_fill.csv", index=False)
    (REPORTS / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Bù khoảng trống 3 trạm ngoài train bằng nguồn khác",
        "",
        "OpenAQ S3 vẫn là cột `pm25` gốc. Các nguồn khác ghi vào `hourly_nontrain_alt_fill.parquet`.",
        "",
        "| Trạm | OpenAQ | OWM lấp gap | Coverage nếu +OWM | +CAMS nữa | ≥60% với OWM? | WAQI gần nhất |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for lid, name in TARGETS.items():
        s = report["stations"][str(lid)]
        w = s.get("waqi_nearest") or {}
        wtxt = (
            f"{w.get('name')} ({w.get('distance_km')} km, pm25={w.get('pm25')})"
            if w
            else "—"
        )
        lines.append(
            f"| {name} | {s['openaq_coverage']*100:.1f}% | {s['openweather_fills_gaps']} | "
            f"{s['coverage_if_owm_fill']*100:.1f}% | {s['coverage_if_owm_then_cams']*100:.1f}% | "
            f"{'yes' if s['meets_60_with_owm'] else 'no'} | {wtxt} |"
        )
    lines += [
        "",
        "## Lưu ý",
        "",
        "- **OpenWeather / CAMS** là giá trị mô hình tại điểm tọa độ, **không** phải số đo trạm → không nên đưa vào nhãn MAE như OpenAQ.",
        "- **WAQI** API miễn phí gần như chỉ live/current; không có archive giờ dài để lấp 2025–2026.",
        "- Nếu chỉ cần đặc trưng phụ hoặc demo dashboard, có thể dùng OWM/CAMS/WAQI; tập train chính vẫn 3 trạm OpenAQ đủ phủ.",
        "",
    ]
    (REPORTS / "alt-fill.md").write_text("\n".join(lines), encoding="utf-8")
    print("DONE", REPORTS / "alt-fill.md", flush=True)


if __name__ == "__main__":
    main()
