"""Export crawled Hanoi hours into static JSON for the Vite dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOURS_PATH = ROOT / "data" / "interim" / "hourly_hanoi.parquet"
DASHBOARD_PATH = ROOT / "data" / "interim" / "hourly_dashboard.parquet"
STATIONS_PATH = ROOT / "data" / "interim" / "stations.csv"
OUT = ROOT / "public" / "data"
# Keep enough history for 24H / 7D / 30D views, plus one forecast hour.
HISTORY_HOURS = 720

SHORT_NAMES = {
    4946812: "Nhan Chinh",
    4946813: "DHBK",
    6123215: "OceanPark",
    4946811: "Nguyen Van Cu",
    2161292: "Luu Quang Vu",
    2161306: "Minh Khai",
}


def clean_name(raw: str, location_id: int) -> str:
    if location_id in SHORT_NAMES:
        return SHORT_NAMES[location_id]
    text = str(raw or "").split("-")[0].strip()
    return text or str(location_id)


def main() -> None:
    if not HOURS_PATH.exists() or not STATIONS_PATH.exists():
        raise SystemExit("Missing data/interim/hourly_hanoi.parquet or stations.csv")

    stations = pd.read_csv(STATIONS_PATH)
    source_path = DASHBOARD_PATH if DASHBOARD_PATH.exists() else HOURS_PATH
    hours = pd.read_parquet(source_path)
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    hours = hours.sort_values(["location_id", "hour"])
    if "pm25_filled" in hours.columns:
        hours["pm25_openaq"] = hours["pm25"]
        hours["pm25"] = hours["pm25_filled"]
        if "pm10_filled" in hours.columns:
            hours["pm10"] = hours["pm10_filled"]
        if "pm25_fill_source" not in hours.columns:
            hours["pm25_fill_source"] = "openaq"
    else:
        hours["pm25_openaq"] = hours["pm25"]
        hours["pm25_fill_source"] = hours["pm25"].apply(lambda v: "openaq" if pd.notna(v) else None)

    observed = hours.dropna(subset=["pm25_openaq"])
    end_obs = observed["hour"].max() if not observed.empty else hours["hour"].max()
    # Keep one extra hour on the axis when the archive continues past the last OpenAQ label.
    end = min(hours["hour"].max(), end_obs + pd.Timedelta(hours=1))
    start = end - pd.Timedelta(hours=HISTORY_HOURS - 1)
    window = hours[(hours["hour"] >= start) & (hours["hour"] <= end)].copy()
    axis = pd.date_range(start=start, end=end, freq="h", tz="Asia/Ho_Chi_Minh")
    current_index = int(axis.get_indexer([end_obs])[0])
    if current_index < 0:
        current_index = max(0, len(axis) - 2)

    station_rows = []
    air = {}
    for row in stations.itertuples(index=False):
        lid = int(row.location_id)
        name = clean_name(getattr(row, "name", ""), lid)
        station_rows.append(
            {
                "id": lid,
                "name": name,
                "lat": float(row.lat),
                "lng": float(row.lon),
                "in_train": bool(row.in_train),
                "pm25_coverage": round(float(row.pm25_coverage), 4),
            }
        )
        g = window[window["location_id"] == lid].sort_values("hour")
        # Full hourly axis so all stations share the same times for cityAvg.
        indexed = g.set_index("hour")
        pm25 = indexed["pm25"].reindex(axis)
        pm10 = indexed["pm10"].reindex(axis) if "pm10" in indexed.columns else pd.Series(index=axis, dtype=float)
        sources = (
            indexed["pm25_fill_source"].reindex(axis)
            if "pm25_fill_source" in indexed.columns
            else pd.Series(index=axis, dtype=object)
        )
        nxt = indexed["pm25_next"].reindex(axis) if "pm25_next" in indexed.columns else pd.Series(index=axis, dtype=float)

        times = [t.isoformat() for t in axis]
        pm25_hist = [None if pd.isna(v) else round(float(v), 2) for v in pm25.tolist()]
        pm10_hist = [None if pd.isna(v) else round(float(v), 2) for v in pm10.tolist()]
        source_hist = [None if pd.isna(v) else str(v) for v in sources.tolist()]
        next_hour = pm25_hist[current_index + 1] if current_index + 1 < len(pm25_hist) else None
        if next_hour is None and current_index < len(nxt):
            forecast = nxt.iloc[current_index]
            next_hour = None if pd.isna(forecast) else round(float(forecast), 2)

        air[str(lid)] = {
            "times": times,
            "pm25History": pm25_hist,
            "pm10History": pm10_hist,
            "pm25SourceHistory": source_hist,
            "currentIndex": current_index,
            "pm25": pm25_hist[current_index],
            "pm10": pm10_hist[current_index],
            "pm25Source": source_hist[current_index],
            "nextHourPM25": next_hour,
        }

    # Prefer a train station with recent PM2.5 as default selection.
    default_id = next(
        (s["id"] for s in station_rows if s["in_train"] and air[str(s["id"])]["pm25"] is not None),
        next((s["id"] for s in station_rows if air[str(s["id"])]["pm25"] is not None), station_rows[0]["id"]),
    )

    OUT.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": "openaq labels + openweather/cams fill for missing station hours",
        "timezone": "Asia/Ho_Chi_Minh",
        "asOf": end_obs.isoformat(),
        "historyHours": HISTORY_HOURS,
        "defaultStationId": default_id,
        "stations": station_rows,
    }
    (OUT / "stations.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "air.json").write_text(json.dumps(air, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "stations": len(station_rows),
                "asOf": end_obs.isoformat(),
                "historyHours": HISTORY_HOURS,
                "out": str(OUT),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
