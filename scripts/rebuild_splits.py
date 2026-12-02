"""Rebuild train/valid/test after cleaning OpenAQ sentinels and fixing lags.

Fixes applied on data/interim/hourly_train_six.parquet:
1. Treat PM2.5 <= -900 as missing before fill and before any shift.
2. Rebuild pm25_train as OpenAQ -> OpenWeather -> CAMS, except OpenAQ sentinel hours.
3. Drop OpenAQ sentinel hours (Luu Quang Vu -9999 on 2026-01-11..13) from all splits.
4. Recompute pm25_lag1 / pm25_lag24 / pm25_lag168 / pm25_next from cleaned pm25_train.
5. Add pm25_lag23 for B1 seasonal persistence: yhat(t+1) = PM2.5(t-23).
6. Keep the same unique-hour cut points as the previous 70/15/15 split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "interim" / "hourly_train_six.parquet"
STATIONS = ROOT / "data" / "interim" / "stations_train_six.csv"
OUT_DIR = ROOT / "data" / "interim" / "splits_v2"
COMBINED = ROOT / "data" / "interim" / "hourly_train_six_split_v2.parquet"
SENTINEL_MAX = -900.0
LQV_LOCATION_ID = 2161292
V1_FEATURES = ("pm25_lag1", "pm25_lag24", "wind_speed_10m")
# Same cut points as data/interim/splits/split_summary.json on feature/v1-linear-v2-lightgbm
TRAIN_END = pd.Timestamp("2026-07-22 15:00:00", tz="Asia/Ho_Chi_Minh")
VALID_END = pd.Timestamp("2026-09-23 18:00:00", tz="Asia/Ho_Chi_Minh")


def clean_pm25(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.where(values > SENTINEL_MAX)


def assign_source(openaq: pd.Series, owm: pd.Series, cams: pd.Series) -> pd.Series:
    source = pd.Series(pd.NA, index=openaq.index, dtype="string")
    source = source.mask(openaq.notna(), "openaq")
    source = source.mask(openaq.isna() & owm.notna(), "openweather")
    source = source.mask(openaq.isna() & owm.isna() & cams.notna(), "cams_openmeteo")
    return source


def rolling_stats(grouped: pd.core.groupby.generic.SeriesGroupBy, values: pd.Series) -> dict[str, pd.Series]:
    return {
        "pm25_roll_3h": grouped.transform(lambda s: s.rolling(3, min_periods=3).mean()),
        "pm25_roll_24h": grouped.transform(lambda s: s.rolling(24, min_periods=24).mean()),
        "pm25_roll_168h": grouped.transform(lambda s: s.rolling(168, min_periods=168).mean()),
        "pm25_roll_24h_std": grouped.transform(lambda s: s.rolling(24, min_periods=24).std()),
    }


def split_label(hour: pd.Series) -> pd.Series:
    label = pd.Series("test", index=hour.index, dtype="string")
    label = label.mask(hour <= TRAIN_END, "train")
    label = label.mask((hour > TRAIN_END) & (hour <= VALID_END), "valid")
    return label


def split_stats(frame: pd.DataFrame) -> dict:
    rows = []
    for location_id, group in frame.groupby("location_id", sort=True):
        name = group["station_name"].iloc[0] if "station_name" in group.columns else str(location_id)
        rows.append(
            {
                "location_id": int(location_id),
                "station_name": name,
                "rows": int(len(group)),
                "openaq_hours": int((group["pm25_source"] == "openaq").sum()),
                "model_v1_ok": int(group["model_v1_ok"].sum()),
                "model_v1_ok_openaq": int(
                    (group["model_v1_ok"] & (group["pm25_source"] == "openaq") & (group["pm25_next_source"] == "openaq")).sum()
                ),
            }
        )
    return {
        "rows": int(len(frame)),
        "stations": int(frame["location_id"].nunique()),
        "unique_hours": int(frame["hour"].nunique()),
        "hour_start": str(frame["hour"].min()),
        "hour_end": str(frame["hour"].max()),
        "model_v1_ok": int(frame["model_v1_ok"].sum()),
        "model_v1_ok_openaq": int(
            (frame["model_v1_ok"] & (frame["pm25_source"] == "openaq") & (frame["pm25_next_source"] == "openaq")).sum()
        ),
        "sentinel_remaining": int((frame[["pm25_openaq", "pm25_train", "pm25_lag1", "pm25_lag23", "pm25_lag24", "pm25_next"]] <= SENTINEL_MAX).any(axis=1).sum()),
        "pm25_source": {str(k): int(v) for k, v in frame["pm25_source"].value_counts(dropna=False).items()},
        "rows_by_station": rows,
    }


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing source table: {SRC}")

    frame = pd.read_parquet(SRC)
    frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    frame = frame.sort_values(["location_id", "hour"]).reset_index(drop=True)

    raw_openaq = pd.to_numeric(frame["pm25_openaq"], errors="coerce")
    is_openaq_sentinel = raw_openaq <= SENTINEL_MAX
    before_sentinel = int(is_openaq_sentinel.sum())
    lqv_sentinel = int(((frame["location_id"] == LQV_LOCATION_ID) & is_openaq_sentinel).sum())

    openaq = clean_pm25(frame["pm25_openaq"])
    owm = clean_pm25(frame["owm_pm25"])
    cams = clean_pm25(frame["cams_pm25"])
    # Do not impute OpenAQ sentinel hours; they are dropped from every split below.
    train = openaq.combine_first(owm).combine_first(cams)
    train = train.mask(is_openaq_sentinel, np.nan)
    source = assign_source(openaq, owm, cams)
    source = source.mask(is_openaq_sentinel, pd.NA)

    frame["pm25"] = openaq
    frame["pm25_openaq"] = openaq
    frame["pm25_train"] = train
    frame["pm25_source"] = source
    frame["is_openaq_sentinel"] = is_openaq_sentinel

    grouped = frame.groupby("location_id", sort=False)["pm25_train"]
    frame["pm25_lag1"] = grouped.shift(1)
    frame["pm25_lag23"] = grouped.shift(23)
    frame["pm25_lag24"] = grouped.shift(24)
    frame["pm25_lag168"] = grouped.shift(168)
    frame["pm25_next"] = grouped.shift(-1)
    frame["pm25_next_source"] = frame.groupby("location_id", sort=False)["pm25_source"].shift(-1)
    frame["b1_seasonal"] = frame["pm25_lag23"]

    for name, series in rolling_stats(grouped, frame["pm25_train"]).items():
        frame[name] = series

    frame["model_v1_ok"] = frame[["pm25_next", *V1_FEATURES]].notna().all(axis=1)
    frame["split"] = split_label(frame["hour"])

    if STATIONS.exists():
        meta = pd.read_csv(STATIONS)[["location_id", "name", "in_train", "in_train_mixed"]]
        meta = meta.rename(columns={"name": "station_name"})
        frame = frame.drop(columns=[c for c in ("station_name", "in_train", "in_train_mixed") if c in frame.columns])
        frame = frame.merge(meta, on="location_id", how="left")

    # Drop OpenAQ sentinel hours from all splits after lag computation on the full hourly grid.
    dropped = frame.loc[frame["is_openaq_sentinel"], ["location_id", "hour", "split"]].copy()
    frame = frame.loc[~frame["is_openaq_sentinel"]].drop(columns=["is_openaq_sentinel"]).reset_index(drop=True)

    # Integrity checks (lags were computed on the full hourly grid before dropping sentinel rows)
    assert int((frame[["pm25_openaq", "pm25_train", "pm25_lag1", "pm25_lag23", "pm25_lag24", "pm25_next"]] <= SENTINEL_MAX).any(axis=1).sum()) == 0
    assert before_sentinel == len(dropped)
    assert lqv_sentinel == int((dropped["location_id"] == LQV_LOCATION_ID).sum())
    assert float(frame["pm25_train"].min()) >= 0
    both = frame["pm25_lag24"].notna() & frame["pm25_lag23"].notna()
    assert float(np.isclose(frame.loc[both, "pm25_lag24"], frame.loc[both, "pm25_lag23"]).mean()) < 0.05
    if len(dropped):
        key = frame.assign(_k=frame["location_id"].astype(str) + "|" + frame["hour"].astype(str))
        dropped_key = set(dropped["location_id"].astype(str) + "|" + dropped["hour"].astype(str))
        assert key["_k"].isin(dropped_key).sum() == 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(COMBINED, index=False)
    dropped.to_csv(OUT_DIR / "dropped_openaq_sentinel_hours.csv", index=False)
    summary = {
        "source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
        "method": "time_ordered_unique_hours_fixed_cuts",
        "fixes": [
            "OpenAQ / OWM / CAMS values <= -900 set to NA before fill",
            "OpenAQ sentinel hours not imputed and removed from train/valid/test",
            "pm25_train rebuilt as OpenAQ -> OpenWeather -> CAMS on remaining hours",
            "pm25_lag1, pm25_lag24, pm25_lag168, pm25_next recomputed from cleaned pm25_train",
            "pm25_lag23 / b1_seasonal added for B1: yhat(t+1) = PM2.5(t-23)",
            "rolling stats recomputed with min_periods equal to window",
        ],
        "sentinel_removed_from_openaq": before_sentinel,
        "sentinel_rows_dropped": int(len(dropped)),
        "sentinel_rows_dropped_lqv": lqv_sentinel,
        "dropped_list": "data/interim/splits_v2/dropped_openaq_sentinel_hours.csv",
        "ratios": {"train": 0.7, "valid": 0.15, "test": 0.15},
        "unique_hours_total": int(frame["hour"].nunique()),
        "unique_hours_by_split": {
            name: int(part["hour"].nunique()) for name, part in frame.groupby("split", sort=False)
        },
        "cut_points": {
            "train_end": str(TRAIN_END),
            "valid_end": str(VALID_END),
            "test_start": str(VALID_END + pd.Timedelta(hours=1)),
            "test_end": str(frame["hour"].max()),
        },
        "outputs": {
            "combined": str(COMBINED.relative_to(ROOT)).replace("\\", "/"),
            "train": "data/interim/splits_v2/train.parquet",
            "valid": "data/interim/splits_v2/valid.parquet",
            "test": "data/interim/splits_v2/test.parquet",
        },
        "splits": {},
    }

    for name in ("train", "valid", "test"):
        part = frame[frame["split"] == name].copy()
        part.to_parquet(OUT_DIR / f"{name}.parquet", index=False)
        summary["splits"][name] = split_stats(part)

    (OUT_DIR / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({
        "combined_rows": int(len(frame)),
        "sentinel_removed": before_sentinel,
        "sentinel_rows_dropped": int(len(dropped)),
        "sentinel_rows_dropped_lqv": lqv_sentinel,
        "dropped_by_split": dropped["split"].value_counts().to_dict() if len(dropped) else {},
        "train_rows": summary["splits"]["train"]["rows"],
        "valid_rows": summary["splits"]["valid"]["rows"],
        "test_rows": summary["splits"]["test"]["rows"],
        "model_v1_ok_openaq": {
            name: summary["splits"][name]["model_v1_ok_openaq"] for name in ("train", "valid", "test")
        },
        "out": str(OUT_DIR),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
