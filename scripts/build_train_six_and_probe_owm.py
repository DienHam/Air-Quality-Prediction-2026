"""Build 6-station train table (OpenAQ + OWM gap-fill) and probe OpenWeather around Hanoi."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "train_six"
TZ = "Asia/Ho_Chi_Minh"

# Extra Hanoi points to probe (not our OpenAQ 6). Mix of districts + known CEM/sensor sites from literature.
EXTRA_POINTS = [
    {"id": "owm_hoan_kiem", "name": "Hoan Kiem", "lat": 21.0285, "lon": 105.8542},
    {"id": "owm_ba_dinh", "name": "Ba Dinh", "lat": 21.0338, "lon": 105.8142},
    {"id": "owm_cau_giay", "name": "Cau Giay", "lat": 21.0362, "lon": 105.7906},
    {"id": "owm_ha_dong", "name": "Ha Dong", "lat": 20.9714, "lon": 105.7772},
    {"id": "owm_long_bien", "name": "Long Bien", "lat": 21.0453, "lon": 105.8797},
    {"id": "owm_pham_van_dong", "name": "Pham Van Dong", "lat": 21.0512, "lon": 105.7818},
    {"id": "owm_tay_mo", "name": "Tay Mo", "lat": 21.0126, "lon": 105.7467},
    {"id": "owm_my_dinh", "name": "My Dinh", "lat": 21.0196, "lon": 105.7676},
    {"id": "owm_hang_dau", "name": "Hang Dau", "lat": 21.0377, "lon": 105.8457},
    {"id": "owm_kim_lien", "name": "Kim Lien", "lat": 21.0069, "lon": 105.8365},
    {"id": "owm_thanh_cong", "name": "Thanh Cong", "lat": 21.0197, "lon": 105.8147},
    {"id": "owm_hoang_mai", "name": "Hoang Mai", "lat": 20.9883, "lon": 105.8549},
    {"id": "owm_soc_son", "name": "Soc Son", "lat": 21.2800, "lon": 105.8480},
    {"id": "owm_gia_lam", "name": "Gia Lam", "lat": 21.0480, "lon": 105.8860},
]


def load_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("OPENWEATHER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("OPENWEATHER_API_KEY", "")


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * r * asin(sqrt(a))


def owm_current(appid: str, lat: float, lon: float) -> dict:
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        params={"lat": lat, "lon": lon, "appid": appid},
        timeout=45,
    )
    r.raise_for_status()
    body = r.json()
    item = (body.get("list") or [{}])[0]
    comp = item.get("components") or {}
    return {
        "dt": item.get("dt"),
        "aqi": (item.get("main") or {}).get("aqi"),
        "pm2_5": comp.get("pm2_5"),
        "pm10": comp.get("pm10"),
        "no2": comp.get("no2"),
        "o3": comp.get("o3"),
        "coord": body.get("coord"),
    }


def owm_history_chunked(appid: str, lat: float, lon: float, start_ts: int, end_ts: int) -> pd.DataFrame:
    rows = []
    cursor = start_ts
    step = 1 * 24 * 3600
    while cursor < end_ts:
        stop = min(cursor + step, end_ts)
        payload = None
        last_status = None
        last_text = ""
        for attempt in range(4):
            try:
                r = requests.get(
                    "https://api.openweathermap.org/data/2.5/air_pollution/history",
                    params={"lat": lat, "lon": lon, "start": cursor, "end": stop, "appid": appid},
                    timeout=25,
                )
                last_status = r.status_code
                last_text = r.text[:160]
                if r.status_code == 200:
                    payload = r.json()
                    break
            except requests.RequestException as exc:
                last_status = "request"
                last_text = str(exc)[:160]
            time.sleep(1.5 * (attempt + 1))
        if payload is None:
            print(f"  OWM chunk failed {cursor}->{stop}: {last_status} {last_text}", flush=True)
        else:
            for item in payload.get("list") or []:
                comp = item.get("components") or {}
                rows.append(
                    {
                        "time_utc": pd.to_datetime(item["dt"], unit="s", utc=True),
                        "owm_pm25": comp.get("pm2_5"),
                        "owm_pm10": comp.get("pm10"),
                    }
                )
        cursor = stop
        time.sleep(0.2)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["hour"] = frame["time_utc"].dt.tz_convert(TZ).dt.floor("h")
    return frame.drop_duplicates("hour", keep="last")


def add_lags(hours: pd.DataFrame, value_col: str = "pm25_train") -> pd.DataFrame:
    parts = []
    for _, g in hours.sort_values(["location_id", "hour"]).groupby("location_id", sort=False):
        g = g.copy()
        g["pm25_next"] = g[value_col].shift(-1)
        g["pm25_lag1"] = g[value_col].shift(1)
        g["pm25_lag24"] = g[value_col].shift(24)
        g["pm25_lag168"] = g[value_col].shift(168)
        g["model_v1_ok"] = g[["pm25_next", "pm25_lag1", "pm25_lag24", "wind_speed_10m"]].notna().all(axis=1)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_train(appid: str) -> dict:
    hours = pd.read_parquet(INTERIM / "hourly_hanoi.parquet")
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert(TZ)
    stations = pd.read_csv(INTERIM / "stations.csv")
    alt = pd.read_parquet(INTERIM / "hourly_nontrain_alt_fill.parquet")
    alt["hour"] = pd.to_datetime(alt["hour"], utc=True).dt.tz_convert(TZ)

    # OWM already fetched for 3 non-train; fetch for 3 train stations too (gap fill consistency)
    train_ids = stations.loc[stations["in_train"], "location_id"].astype(int).tolist()
    start_ts = int(hours["hour"].min().tz_convert("UTC").timestamp())
    end_ts = int(hours["hour"].max().tz_convert("UTC").timestamp())
    cached_train = INTERIM / "hourly_train_six.parquet"
    cached = pd.DataFrame()
    if cached_train.exists():
        cached = pd.read_parquet(cached_train)
        cached["hour"] = pd.to_datetime(cached["hour"], utc=True).dt.tz_convert(TZ)
    owm_train_parts = []
    for row in stations[stations["location_id"].isin(train_ids)].itertuples(index=False):
        print(f"OWM history train station {row.name} ({row.location_id})", flush=True)
        station_start = int((hours["hour"].max() - pd.Timedelta(days=4)).tz_convert("UTC").timestamp())
        prev = cached[cached["location_id"] == int(row.location_id)] if not cached.empty and "owm_pm25" in cached.columns else pd.DataFrame()
        hist = owm_history_chunked(appid, float(row.lat), float(row.lon), station_start, end_ts)
        if not hist.empty:
            hist["location_id"] = int(row.location_id)
        if not prev.empty:
            keep = prev[["location_id", "hour", "owm_pm25", "owm_pm10"]].copy()
            hist = pd.concat([keep, hist], ignore_index=True) if not hist.empty else keep
            hist = hist.drop_duplicates(["location_id", "hour"], keep="last")
        owm_train_parts.append(hist)
        print(f"  {len(hist)} hours", flush=True)

    owm_all = alt[["location_id", "hour", "owm_pm25", "owm_pm10"]].copy()
    if owm_train_parts:
        owm_all = pd.concat([owm_all, pd.concat(owm_train_parts, ignore_index=True)], ignore_index=True)
    owm_all = owm_all.drop_duplicates(["location_id", "hour"], keep="last")

    merged = hours.merge(owm_all, on=["location_id", "hour"], how="left")
    merged["pm25_openaq"] = merged["pm25"]
    merged["pm25_train"] = merged["pm25_openaq"]
    merged["pm25_source"] = np.where(merged["pm25_openaq"].notna(), "openaq", pd.NA)
    fill = merged["pm25_train"].isna() & merged["owm_pm25"].notna()
    merged.loc[fill, "pm25_train"] = merged.loc[fill, "owm_pm25"]
    merged.loc[fill, "pm25_source"] = "openweather"
    still = merged["pm25_train"].isna() & merged["cams_pm25"].notna()
    merged.loc[still, "pm25_train"] = merged.loc[still, "cams_pm25"]
    merged.loc[still, "pm25_source"] = "cams_openmeteo"

    # Rebuild lags/label on pm25_train
    drop_lag_cols = [c for c in merged.columns if c.startswith("pm25_lag") or c in {"pm25_next", "model_v1_ok"}]
    merged = merged.drop(columns=drop_lag_cols, errors="ignore")
    merged = add_lags(merged)

    # All 6 participate in this mixed train set
    merged["in_train_mixed"] = True
    meta = stations.copy()
    cov = (
        merged.groupby("location_id")
        .agg(
            hours=("hour", "size"),
            openaq_n=("pm25_openaq", lambda s: int(s.notna().sum())),
            train_n=("pm25_train", lambda s: int(s.notna().sum())),
            owm_fill_n=("pm25_source", lambda s: int((s == "openweather").sum())),
            cams_fill_n=("pm25_source", lambda s: int((s == "cams_openmeteo").sum())),
        )
        .reset_index()
    )
    cov["openaq_coverage"] = (cov["openaq_n"] / cov["hours"]).round(4)
    cov["train_coverage"] = (cov["train_n"] / cov["hours"]).round(4)
    meta = meta.merge(cov, on="location_id", how="left")
    meta["in_train_mixed"] = meta["train_coverage"] >= 0.60

    INTERIM.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(INTERIM / "hourly_train_six.parquet", index=False)
    meta.to_csv(INTERIM / "stations_train_six.csv", index=False)

    summary = {
        "rows": int(len(merged)),
        "stations": int(meta["location_id"].nunique()),
        "stations_meeting_60": int(meta["in_train_mixed"].sum()),
        "model_v1_rows": int(merged["model_v1_ok"].sum()),
        "source_counts": merged["pm25_source"].value_counts(dropna=False).to_dict(),
        "coverage": meta[
            [
                "location_id",
                "name",
                "openaq_coverage",
                "train_coverage",
                "owm_fill_n",
                "cams_fill_n",
                "in_train_mixed",
            ]
        ].to_dict(orient="records"),
    }
    (REPORTS / "train_six_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def probe_owm_points(appid: str, stations: pd.DataFrame) -> dict:
    our = [
        {
            "id": f"openaq_{int(r.location_id)}",
            "name": r.name,
            "lat": float(r.lat),
            "lon": float(r.lon),
            "kind": "our_six",
        }
        for r in stations.itertuples(index=False)
    ]
    extras = [{**p, "kind": "probe_extra"} for p in EXTRA_POINTS]
    points = our + extras
    rows = []
    for p in points:
        cur = owm_current(appid, p["lat"], p["lon"])
        rows.append({**p, **cur})
        time.sleep(0.15)

    frame = pd.DataFrame(rows)
    # Nearest of our 6 for each extra point
    nearest = []
    for r in frame.itertuples(index=False):
        if r.kind != "probe_extra":
            continue
        best = None
        best_d = 1e9
        for s in our:
            d = haversine_km(r.lat, r.lon, s["lat"], s["lon"])
            if d < best_d:
                best_d = d
                best = s
        # compare pm25 to nearest our point's reading
        near_row = frame[frame["id"] == best["id"]].iloc[0]
        nearest.append(
            {
                "probe": r.name,
                "lat": r.lat,
                "lon": r.lon,
                "pm2_5": r.pm2_5,
                "nearest_our": best["name"],
                "distance_km": round(best_d, 3),
                "nearest_pm2_5": near_row["pm2_5"],
                "delta_pm25": None
                if r.pm2_5 is None or near_row["pm2_5"] is None
                else round(float(r.pm2_5) - float(near_row["pm2_5"]), 3),
                "identical_to_nearest": bool(r.pm2_5 == near_row["pm2_5"]),
            }
        )

    # Unique value clusters among all probed points
    clusters = (
        frame.groupby("pm2_5", dropna=False)["name"].apply(list).reset_index()
        if not frame.empty
        else pd.DataFrame()
    )

    # Geocoding: does OWM expose multiple Hanoi "stations"? Only city geocode.
    geo = requests.get(
        "https://api.openweathermap.org/geo/1.0/direct",
        params={"q": "Hanoi,VN", "limit": 5, "appid": appid},
        timeout=30,
    ).json()

    result = {
        "api_model": "OpenWeather Air Pollution is coordinate/grid based — no station list endpoint.",
        "geocode_hanoi": geo,
        "probed_points": frame.to_dict(orient="records"),
        "extra_vs_nearest_our_six": nearest,
        "unique_pm25_groups": clusters.to_dict(orient="records") if not clusters.empty else [],
        "n_unique_pm25_values": int(frame["pm2_5"].nunique(dropna=True)),
        "n_points": int(len(frame)),
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "openweather_hanoi_probe.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    frame.to_csv(REPORTS / "openweather_hanoi_points.csv", index=False)
    pd.DataFrame(nearest).to_csv(REPORTS / "openweather_extra_vs_ours.csv", index=False)
    return result


def main() -> None:
    appid = load_key()
    if not appid:
        raise SystemExit("OPENWEATHER_API_KEY missing")
    stations = pd.read_csv(INTERIM / "stations.csv")
    train_summary = build_train(appid)
    print("TRAIN", json.dumps(train_summary, ensure_ascii=False, indent=2), flush=True)
    probe = probe_owm_points(appid, stations)
    print(
        "OWM probe",
        json.dumps(
            {
                "n_points": probe["n_points"],
                "n_unique_pm25": probe["n_unique_pm25_values"],
                "extras": probe["extra_vs_nearest_our_six"],
                "note": probe["api_model"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    # markdown
    lines = [
        "# Train 6 trạm + probe OpenWeather Hà Nội",
        "",
        "## File train",
        "",
        "- `data/interim/hourly_train_six.parquet`",
        "- Nhãn: `pm25_train` = OpenAQ nếu có, không thì OpenWeather, còn lại CAMS",
        "- Cột nguồn: `pm25_source`",
        "",
        "| Trạm | OpenAQ | Train (sau bù) | Số giờ OWM | ≥60% |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in train_summary["coverage"]:
        lines.append(
            f"| {row['name']} | {row['openaq_coverage']*100:.1f}% | {row['train_coverage']*100:.1f}% | "
            f"{row['owm_fill_n']} | {'yes' if row['in_train_mixed'] else 'no'} |"
        )
    lines += [
        "",
        f"- Tổng dòng: **{train_summary['rows']}** · model_v1_ok: **{train_summary['model_v1_rows']}**",
        f"- Nguồn: `{train_summary['source_counts']}`",
        "",
        "## OpenWeather còn trạm nào khác?",
        "",
        "- API **không có danh sách trạm** — chỉ trả AQ theo `lat/lon` (lưới mô hình).",
        f"- Đã probe **{probe['n_points']}** điểm Hà Nội (6 OpenAQ + {len(EXTRA_POINTS)} điểm thêm).",
        f"- Số giá trị PM2.5 **khác nhau** cùng lúc: **{probe['n_unique_pm25_values']}** "
        "(nếu trùng hết với điểm gần → cùng ô lưới).",
        "",
        "| Điểm thêm | PM2.5 | Gần nhất trong 6 trạm | Khoảng cách | Δ PM2.5 | Trùng ô? |",
        "| --- | ---: | --- | ---: | ---: | --- |",
    ]
    for row in probe["extra_vs_nearest_our_six"]:
        lines.append(
            f"| {row['probe']} | {row['pm2_5']} | {row['nearest_our']} | {row['distance_km']} km | "
            f"{row['delta_pm25']} | {'yes' if row['identical_to_nearest'] else 'no'} |"
        )
    lines += [
        "",
        "Kết luận: không có “trạm OpenWeather” mới ngoài việc **gọi thêm tọa độ**. "
        "Muốn điểm khác (Hoàn Kiếm, Mỹ Đình, …) chỉ cần query lat/lon — vẫn là model, không phải cảm biến mới.",
        "",
    ]
    (REPORTS / "train-six.md").write_text("\n".join(lines), encoding="utf-8")
    # fix corrupted alt-fill.md while at it
    (ROOT / "reports" / "alt_fill" / "alt-fill.md").write_text(
        "# Bù gap 3 trạm ngoài train\n\nXem thêm `reports/train_six/train-six.md` sau khi gộp 6 trạm.\n",
        encoding="utf-8",
    )
    print("DONE", REPORTS / "train-six.md", flush=True)


if __name__ == "__main__":
    main()
