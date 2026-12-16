"""Backfill OpenAQ S3 for non-train Hanoi stations and compare old vs new coverage.

Old window comes from data/interim/hourly_hanoi.parquet (through crawl END).
New files are downloaded from S3 starting the day after END through today.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "openaq"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports" / "backfill"
S3 = "https://openaq-data-archive.s3.amazonaws.com"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
TZ = "Asia/Ho_Chi_Minh"
OLD_END = date(2026, 10, 24)  # last day in original crawl window
NEW_START = date(2026, 10, 25)

NONTRAIN = {
    2161306: "Minh Khai",
    2161292: "Luu Quang Vu",
    4946811: "Nguyen Van Cu",
}
# Also pull new days for train stations so combined table stays aligned.
TRAIN = {
    4946812: "Nhan Chinh",
    4946813: "DHBK",
    6123215: "OceanPark",
}
ALL = {**NONTRAIN, **TRAIN}
PPM_TO_UG = {"co": 28.01 / 24.45, "no2": 46.0055 / 24.45, "so2": 64.066 / 24.45, "o3": 47.998 / 24.45}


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


def keys_from(location_id: int, start: date, end: date) -> list[str]:
    keys = []
    cursor = date(start.year, start.month, 1)
    last = date(end.year, end.month, 1)
    while cursor <= last:
        prefix = (
            f"records/csv.gz/locationid={location_id}/year={cursor.year}/"
            f"month={cursor.month:02d}/"
        )
        for key in list_s3_keys(prefix):
            day = day_from_key(key)
            if day is not None and start <= day <= end:
                keys.append(key)
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)
    return keys


def download_key(key: str) -> Path:
    dest = RAW / key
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
    # OpenAQ archive columns vary slightly by vintage.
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
    frame["hour"] = (
        pd.to_datetime(frame["datetime"], utc=True)
        .dt.tz_convert(TZ)
        .dt.floor("h")
    )
    group_cols = ["location_id", "hour", "parameter"]
    if "sensor_id" in frame.columns:
        group_cols.append("sensor_id")
    out = (
        frame.groupby(group_cols, as_index=False)
        .agg(value=("value", "mean"), n=("value", "size"))
    )
    return out


def choose_sensors(hourly: pd.DataFrame) -> pd.DataFrame:
    if hourly.empty or "sensor_id" not in hourly.columns:
        return hourly
    kept = []
    for (loc, param), group in hourly.groupby(["location_id", "parameter"]):
        counts = group.groupby("sensor_id")["hour"].nunique().sort_values(ascending=False)
        best = counts.index[0]
        kept.append(group[group["sensor_id"] == best])
    return pd.concat(kept, ignore_index=True) if kept else hourly


def pivot_hours(hourly: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    if hourly.empty:
        return pd.DataFrame()
    wide = (
        hourly.pivot_table(
            index=["location_id", "hour"],
            columns="parameter",
            values="value",
            aggfunc="mean",
        )
        .reset_index()
    )
    frames = []
    axis = pd.date_range(
        start=pd.Timestamp(start, tz=TZ),
        end=pd.Timestamp(datetime.combine(end, datetime.max.time()), tz=TZ).floor("h"),
        freq="h",
    )
    for loc_id, group in wide.groupby("location_id"):
        g = group.set_index("hour").reindex(axis)
        g["location_id"] = loc_id
        g = g.rename_axis("hour").reset_index()
        frames.append(g)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def coverage_stats(frame: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    if frame.empty:
        return rows
    for loc_id, group in frame.groupby("location_id"):
        name = ALL.get(int(loc_id), str(loc_id))
        pm = group["pm25"] if "pm25" in group.columns else pd.Series(dtype=float)
        n = len(group)
        nn = int(pm.notna().sum())
        # gaps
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
        first = group.loc[pm.notna(), "hour"].min() if nn else None
        last = group.loc[pm.notna(), "hour"].max() if nn else None
        rows.append(
            {
                "segment": label,
                "location_id": int(loc_id),
                "station": name,
                "in_train_rule": int(loc_id) in TRAIN,
                "hours": n,
                "pm25_hours": nn,
                "coverage": round(nn / n, 4) if n else 0.0,
                "mean": round(float(pm.mean()), 2) if nn else None,
                "median": round(float(pm.median()), 2) if nn else None,
                "std": round(float(pm.std()), 2) if nn else None,
                "min": round(float(pm.min()), 2) if nn else None,
                "max": round(float(pm.max()), 2) if nn else None,
                "n_gaps": len(gaps),
                "max_gap_hours": max(gaps) if gaps else 0,
                "first_pm25": str(first) if first is not None else None,
                "last_pm25": str(last) if last is not None else None,
                "meets_60pct": bool(nn / n >= 0.60) if n else False,
            }
        )
    return rows


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    today = datetime.now().astimezone().date()
    # Archive lags ~2-3 days; list through today and accept missing days.
    new_end = today

    print(f"backfill NEW_START={NEW_START} new_end={new_end}", flush=True)
    all_keys = []
    key_meta = []
    for loc_id, name in ALL.items():
        keys = keys_from(loc_id, NEW_START, new_end)
        print(f"  {name} ({loc_id}): {len(keys)} s3 files", flush=True)
        for key in keys:
            all_keys.append(key)
            key_meta.append({"location_id": loc_id, "station": name, "key": key, "day": str(day_from_key(key))})

    print(f"download {len(all_keys)} files", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(download_key, key) for key in all_keys]
        for fut in as_completed(futs):
            fut.result()
            done += 1
            if done % 50 == 0 or done == len(all_keys):
                print(f"  downloaded {done}/{len(all_keys)}", flush=True)

    # Parse only new-window files for all 6 stations
    frames = []
    for meta in key_meta:
        path = RAW / meta["key"]
        part = hourly_from_file(path)
        if not part.empty:
            frames.append(part)
    print(f"parsed chunks {len(frames)}", flush=True)
    new_hourly_long = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not new_hourly_long.empty:
        new_hourly_long = choose_sensors(new_hourly_long)
    new_wide = pivot_hours(new_hourly_long, NEW_START, new_end) if not new_hourly_long.empty else pd.DataFrame()

    # Old segment from existing parquet
    old = pd.read_parquet(INTERIM / "hourly_hanoi.parquet")
    old["hour"] = pd.to_datetime(old["hour"], utc=True).dt.tz_convert(TZ)
    old_end_ts = pd.Timestamp(datetime.combine(OLD_END, datetime.max.time()), tz=TZ).floor("h")
    old = old[old["hour"] <= old_end_ts].copy()

    # Combined: old rows + new rows (prefer new if overlap)
    keep_cols = ["hour", "location_id", "pm25", "pm10", "no2", "o3", "so2", "co"]
    old_slim = old[[c for c in keep_cols if c in old.columns]].copy()
    if not new_wide.empty:
        new_slim = new_wide[[c for c in keep_cols if c in new_wide.columns]].copy()
        combined = (
            pd.concat([old_slim, new_slim], ignore_index=True)
            .drop_duplicates(["location_id", "hour"], keep="last")
            .sort_values(["location_id", "hour"])
        )
    else:
        combined = old_slim.sort_values(["location_id", "hour"])
        new_slim = pd.DataFrame(columns=keep_cols)

    # Restrict new_slim to full hourly axis for fair coverage
    if not new_wide.empty:
        new_for_stats = new_wide.copy()
    else:
        new_for_stats = pd.DataFrame(columns=keep_cols)

    stats = []
    stats += coverage_stats(old_slim, "old_to_2026-10-24")
    stats += coverage_stats(new_for_stats, f"new_{NEW_START}_to_{new_end}")
    stats += coverage_stats(combined, "combined")

    stats_df = pd.DataFrame(stats)
    # Focus table: non-train first
    order = list(NONTRAIN) + list(TRAIN)
    stats_df["sort"] = stats_df["location_id"].map({lid: i for i, lid in enumerate(order)})
    stats_df = stats_df.sort_values(["sort", "segment"]).drop(columns=["sort"])

    INTERIM.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(INTERIM / "hourly_hanoi_extended.parquet", index=False)
    if not new_for_stats.empty:
        new_for_stats.to_parquet(INTERIM / "hourly_hanoi_new.parquet", index=False)
    stats_df.to_csv(REPORTS / "station_old_vs_new.csv", index=False)
    pd.DataFrame(key_meta).to_csv(REPORTS / "new_s3_files.csv", index=False)

    summary = {
        "old_end": str(OLD_END),
        "new_start": str(NEW_START),
        "new_end": str(new_end),
        "new_files": len(all_keys),
        "nontrain_ids": list(NONTRAIN),
        "extended_rows": int(len(combined)),
        "stats": stats_df.to_dict(orient="records"),
    }
    (REPORTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown report
    lines = [
        "# Backfill 3 trạm ngoài train + thống kê cũ/mới",
        "",
        f"- Cũ: đến `{OLD_END}` (parquet gốc)",
        f"- Mới: `{NEW_START}` → `{new_end}` (S3 OpenAQ)",
        f"- File S3 mới tải: **{len(all_keys)}**",
        f"- Bảng giờ mở rộng: `data/interim/hourly_hanoi_extended.parquet` ({len(combined):,} dòng)",
        "",
        "## Độ phủ PM2.5 theo đoạn",
        "",
        "| Trạm | Đoạn | Coverage | Giờ có PM2.5 | Mean | Max gap (h) | ≥60% |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in stats_df.itertuples(index=False):
        mean = "--" if row.mean is None else f"{row.mean:.1f}"
        lines.append(
            f"| {row.station} | {row.segment} | {row.coverage*100:.1f}% | {row.pm25_hours}/{row.hours} | {mean} | {row.max_gap_hours} | {'yes' if row.meets_60pct else 'no'} |"
        )
    lines += [
        "",
        "## Kết luận nhanh (ngưỡng train ≥60%)",
        "",
    ]
    for lid, name in NONTRAIN.items():
        comb = stats_df[(stats_df.location_id == lid) & (stats_df.segment == "combined")]
        neu = stats_df[(stats_df.location_id == lid) & (stats_df.segment.str.startswith("new_"))]
        if comb.empty:
            continue
        c = comb.iloc[0]
        n = neu.iloc[0] if not neu.empty else None
        lines.append(
            f"- **{name}**: combined {c.coverage*100:.1f}% "
            + (f"(đoạn mới {n.coverage*100:.1f}%) " if n is not None else "")
            + f"→ {'đủ train' if c.meets_60pct else 'vẫn dưới 60%, chưa vào train'}."
        )
    (REPORTS / "old-vs-new.md").write_text("\n".join(lines), encoding="utf-8")
    print("DONE", json.dumps({"files": len(all_keys), "extended_rows": len(combined)}, ensure_ascii=False), flush=True)
    print(stats_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
