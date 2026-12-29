"""Local V2 / 82-feature V3 engineering for LightGBM V2 and Ensemble V4 live scoring."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATIONS_META_PATH = ROOT / "data" / "interim" / "stations_train_six.csv"
PURE_OPENAQ_STATIONS = [4946812, 4946813, 6123215]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def prepare_local_hourly_features(hourly: pd.DataFrame | Path | str) -> pd.DataFrame:
    raw = pd.read_parquet(hourly) if isinstance(hourly, (str, Path)) else hourly.copy()
    raw["hour"] = pd.to_datetime(raw["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    raw["location_id"] = raw["location_id"].astype(int)
    if "pm25_train" not in raw.columns:
        raw["pm25_train"] = raw["pm25"]

    st_meta = pd.read_csv(STATIONS_META_PATH)[["location_id", "name", "lat", "lon", "is_monitor"]].copy()
    st_meta["is_monitor_int"] = (
        st_meta["is_monitor"].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    )
    st_meta = st_meta.rename(columns={"name": "station_name"})

    station_ids = sorted(raw["location_id"].unique().tolist())
    full_hours = pd.date_range(raw["hour"].min(), raw["hour"].max(), freq="1h", tz="Asia/Ho_Chi_Minh")
    grid = pd.MultiIndex.from_product([station_ids, full_hours], names=["location_id", "hour"]).to_frame(index=False)
    keep_cols = [c for c in raw.columns if c not in {"lat", "lon", "station_name", "is_monitor_int"}]
    df = grid.merge(raw[keep_cols], on=["location_id", "hour"], how="left")
    df = df.merge(st_meta[["location_id", "station_name", "lat", "lon", "is_monitor_int"]], on="location_id", how="left")
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)

    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = df["hour"].dt.hour
        df["day_of_week"] = df["hour"].dt.dayofweek
        df["month"] = df["hour"].dt.month
        df["is_dry_season"] = df["month"].isin([11, 12, 1, 2, 3, 4]).astype(int)
        df["hour_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 24.0)
        df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)

    df["next_source"] = df.groupby("location_id")["pm25_source"].shift(-1)
    df["pm25_now"] = pd.to_numeric(df["pm25_train"], errors="coerce")
    df.loc[df["pm25_now"] < 0, "pm25_now"] = np.nan
    df["is_openaq_now"] = (df["pm25_source"] == "openaq").fillna(False).astype(int)

    g = df.groupby("location_id", sort=False)
    for k in [1, 2, 3, 6, 12, 24, 48, 168]:
        df[f"pm25_lag{k}_clean"] = g["pm25_now"].shift(k)

    for w, mp in [(3, 1), (6, 2), (12, 4), (24, 6), (168, 24)]:
        df[f"roll_mean_{w}h"] = g["pm25_now"].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    df["roll_std_6h"] = g["pm25_now"].transform(lambda s: s.rolling(6, min_periods=2).std())
    df["roll_std_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).std())
    df["roll_min_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).min())
    df["roll_max_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).max())
    for span in [3, 12, 24]:
        df[f"ewm_{span}h"] = g["pm25_now"].transform(lambda s: s.ewm(span=span, adjust=False, min_periods=1).mean())

    df["diff_1h"] = df["pm25_now"] - df["pm25_lag1_clean"]
    df["diff_2h"] = df["pm25_now"] - df["pm25_lag2_clean"]
    df["diff_3h"] = df["pm25_now"] - df["pm25_lag3_clean"]
    df["diff_24h"] = df["pm25_now"] - df["pm25_lag24_clean"]
    df["accel_1h"] = df["diff_1h"] - (df["pm25_lag1_clean"] - df["pm25_lag2_clean"])
    df["dev_from_6h"] = df["pm25_now"] - df["roll_mean_6h"]
    df["dev_from_24h"] = df["pm25_now"] - df["roll_mean_24h"]
    df["dev_from_168h"] = df["pm25_now"] - df["roll_mean_168h"]
    df["ratio_24h"] = df["pm25_now"] / (df["roll_mean_24h"] + 1.0)
    df["zscore_24h"] = (df["pm25_now"] - df["roll_mean_24h"]) / (df["roll_std_24h"] + 1.0)

    df["ventilation_index"] = df["wind_speed_10m"] * df["boundary_layer_height"]
    df["temp_diff_1h"] = df["temperature_2m"] - g["temperature_2m"].shift(1)
    df["rh_diff_1h"] = df["relative_humidity_2m"] - g["relative_humidity_2m"].shift(1)
    df["wind_diff_1h"] = df["wind_speed_10m"] - g["wind_speed_10m"].shift(1)
    df["blh_diff_1h"] = df["boundary_layer_height"] - g["boundary_layer_height"].shift(1)
    df["press_diff_3h"] = df["surface_pressure"] - g["surface_pressure"].shift(3)
    df["precip_roll_3h"] = g["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["precip_roll_6h"] = g["precipitation"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    df["cams_pm25_diff_1h"] = df["cams_pm25"] - g["cams_pm25"].shift(1)
    df["cams_pm25_diff_3h"] = df["cams_pm25"] - g["cams_pm25"].shift(3)
    df["pm25_minus_cams"] = df["pm25_now"] - df["cams_pm25"]

    df["is_weekend"] = (df["day_of_week"] >= 5).fillna(False).astype(int)
    df["hour_12h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_12h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_6h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["hour_6h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 6.0)

    piv = df.pivot(index="hour", columns="location_id", values="pm25_now")
    coords = st_meta.set_index("location_id")[["lat", "lon"]].to_dict("index")
    spatial_frames = []
    for sid in station_ids:
        others = [o for o in station_ids if o != sid]
        pure_others = [o for o in PURE_OPENAQ_STATIONS if o != sid]
        dists = {o: _haversine_km(coords[sid]["lat"], coords[sid]["lon"], coords[o]["lat"], coords[o]["lon"]) for o in others}
        nearest_sid = min(dists, key=dists.get)
        inv_w = pd.Series({o: 1.0 / max(dists[o], 0.5) for o in others})
        other_vals = piv[others]
        valid_mask = other_vals.notna().astype(float)
        w_sum = valid_mask.mul(inv_w, axis=1).sum(axis=1)
        idw = other_vals.fillna(0.0).mul(inv_w, axis=1).sum(axis=1) / w_sum.replace(0.0, np.nan)
        sf = pd.DataFrame(
            {
                "hour": piv.index,
                "location_id": sid,
                "others_mean_pm25": other_vals.mean(axis=1).to_numpy(),
                "others_median_pm25": other_vals.median(axis=1).to_numpy(),
                "others_std_pm25": other_vals.std(axis=1).to_numpy(),
                "pure_others_mean_pm25": piv[pure_others].mean(axis=1).to_numpy(),
                "nearest_st_pm25": piv[nearest_sid].to_numpy(),
                "idw_others_pm25": idw.to_numpy(),
            }
        )
        sf["idw_diff_1h"] = sf["idw_others_pm25"] - sf["idw_others_pm25"].shift(1)
        spatial_frames.append(sf)

    spatial_df = pd.concat(spatial_frames, ignore_index=True)
    df = df.merge(spatial_df, on=["hour", "location_id"], how="left")
    df["diff_from_idw"] = df["pm25_now"] - df["idw_others_pm25"]
    df["diff_from_others_mean"] = df["pm25_now"] - df["others_mean_pm25"]
    df["hour_of_day"] = df["hour_of_day"].astype(int)
    return df
