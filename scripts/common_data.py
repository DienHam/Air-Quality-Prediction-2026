"""
Data loading, cleaning, leakage-free feature engineering (V1 / V2 / V3),
and integrity checks for Hanoi PM2.5 t+1 forecasting.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "splits"
STATIONS_META_PATH = PROJECT_ROOT / "data" / "interim" / "stations_model_meta.csv"
if not STATIONS_META_PATH.exists():
    STATIONS_META_PATH = PROJECT_ROOT / "data" / "interim" / "stations_train_six.csv"
PURE_OPENAQ_STATIONS = [4946812, 4946813, 6123215]  # Nhan Chinh, DHBK, OceanPark


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def get_feature_sets() -> Dict[str, List[str]]:
    """Return strictly causal feature lists for V1, V2, and V3."""
    v1_doc_only_lag = ["pm25_lag1_clean", "pm25_lag24_clean", "wind_speed_10m"]
    v1_features = ["pm25_now", "pm25_lag1_clean", "pm25_lag24_clean", "wind_speed_10m"]

    v2_features = [
        # Autoregressive lags (strictly <= t, cleaned of -9999)
        "pm25_now",
        "pm25_lag1_clean",
        "pm25_lag2_clean",
        "pm25_lag3_clean",
        "pm25_lag6_clean",
        "pm25_lag12_clean",
        "pm25_lag24_clean",
        "pm25_lag48_clean",
        "pm25_lag168_clean",
        # Clean causal rolling & EWM statistics
        "roll_mean_3h",
        "roll_mean_6h",
        "roll_mean_12h",
        "roll_mean_24h",
        "roll_mean_168h",
        "roll_std_6h",
        "roll_std_24h",
        "roll_min_24h",
        "roll_max_24h",
        "ewm_3h",
        "ewm_12h",
        "ewm_24h",
        # Short-term dynamics & mean-reversion
        "diff_1h",
        "diff_2h",
        "diff_3h",
        "diff_24h",
        "accel_1h",
        "dev_from_6h",
        "dev_from_24h",
        "dev_from_168h",
        "ratio_24h",
        "zscore_24h",
        # ERA5 weather at t & purely causal weather deltas
        "temperature_2m",
        "relative_humidity_2m",
        "surface_pressure",
        "wind_speed_10m",
        "wind_u",
        "wind_v",
        "precipitation",
        "boundary_layer_height",
        "ventilation_index",
        "temp_diff_1h",
        "rh_diff_1h",
        "wind_diff_1h",
        "blh_diff_1h",
        "press_diff_3h",
        "precip_roll_3h",
        "precip_roll_6h",
        # CAMS Global background at t (excluding cams_pm10 since r=0.9984 with cams_pm25)
        "cams_pm25",
        "cams_no2",
        "cams_o3",
        "cams_dust",
        "cams_aod",
        "cams_pm25_diff_1h",
        "cams_pm25_diff_3h",
        "pm25_minus_cams",
        # Calendar & harmonic cycles (24h, 12h, 6h)
        "hour_of_day",
        "day_of_week",
        "month",
        "is_dry_season",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "hour_12h_sin",
        "hour_12h_cos",
        "hour_6h_sin",
        "hour_6h_cos",
        "dow_sin",
        "dow_cos",
        # Station identity & source indicator at time t
        "station_name",
        "lat",
        "lon",
        "is_monitor_int",
        "is_openaq_now",
    ]

    v3_spatial = [
        "others_mean_pm25",
        "others_median_pm25",
        "others_std_pm25",
        "pure_others_mean_pm25",
        "nearest_st_pm25",
        "idw_others_pm25",
        "diff_from_idw",
        "diff_from_others_mean",
        "idw_diff_1h",
    ]

    return {
        "V1_doc": v1_doc_only_lag,
        "V1": v1_features,
        "V2": v2_features,
        "V3": v2_features + v3_spatial,
    }


def load_and_prepare_data(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    drop_train_early_lag_na: bool = True,
    station_ids: List[int] | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Load train/valid/test parquet splits, clean sensor sentinel errors (-9999),
    engineer strictly causal V1/V2/V3 features, and run leakage assertions.
    """
    data_dir = Path(data_dir)
    train_raw = pd.read_parquet(data_dir / "train.parquet")
    valid_raw = pd.read_parquet(data_dir / "valid.parquet")
    test_raw = pd.read_parquet(data_dir / "test.parquet")

    # Merge station metadata (lat, lon, is_monitor)
    st_meta = pd.read_csv(STATIONS_META_PATH)[["location_id", "lat", "lon", "is_monitor"]]
    st_meta["is_monitor_int"] = (
        st_meta["is_monitor"].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    )

    df = pd.concat([train_raw, valid_raw, test_raw], ignore_index=True)
    # Filter before feature engineering so spatial features only see the kept stations.
    if station_ids is not None:
        df = df[df["location_id"].isin(station_ids)]
    df = df.merge(st_meta[["location_id", "lat", "lon", "is_monitor_int"]], on="location_id", how="left")
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)

    # 1. Track target's source (t+1) BEFORE any filtering
    df["next_source"] = df.groupby("location_id")["pm25_source"].shift(-1)

    # 2. Clean sentinel negative values (-9999.0 at Luu Quang Vu in Jan 2026)
    n_neg_now = int((df["pm25_train"] < 0).sum())
    n_neg_next = int((df["pm25_next"] < 0).sum())

    df["pm25_now"] = df["pm25_train"].where(df["pm25_train"] >= 0, np.nan)
    df["target_next"] = df["pm25_next"].where(df["pm25_next"] >= 0, np.nan)
    df["is_openaq_now"] = (df["pm25_source"] == "openaq").astype(int)

    # 3. Recompute purely causal autoregressive & rolling features per station on cleaned pm25_now
    g = df.groupby("location_id", sort=False)

    for k in [1, 2, 3, 6, 12, 24, 48, 168]:
        df[f"pm25_lag{k}_clean"] = g["pm25_now"].shift(k)

    # Causal right-closed rolling stats (uses [t-w+1 .. t] only)
    for w, mp in [(3, 1), (6, 2), (12, 4), (24, 6), (168, 24)]:
        df[f"roll_mean_{w}h"] = g["pm25_now"].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    df["roll_std_6h"] = g["pm25_now"].transform(lambda s: s.rolling(6, min_periods=2).std())
    df["roll_std_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).std())
    df["roll_min_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).min())
    df["roll_max_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).max())

    # Causal EWMs
    for span in [3, 12, 24]:
        df[f"ewm_{span}h"] = g["pm25_now"].transform(lambda s: s.ewm(span=span, adjust=False, min_periods=1).mean())

    # Momentum & mean-reversion features (strictly <= t)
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

    # Weather dynamics (ERA5 at t minus past)
    df["ventilation_index"] = df["wind_speed_10m"] * df["boundary_layer_height"]
    df["temp_diff_1h"] = df["temperature_2m"] - g["temperature_2m"].shift(1)
    df["rh_diff_1h"] = df["relative_humidity_2m"] - g["relative_humidity_2m"].shift(1)
    df["wind_diff_1h"] = df["wind_speed_10m"] - g["wind_speed_10m"].shift(1)
    df["blh_diff_1h"] = df["boundary_layer_height"] - g["boundary_layer_height"].shift(1)
    df["press_diff_3h"] = df["surface_pressure"] - g["surface_pressure"].shift(3)
    df["precip_roll_3h"] = g["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["precip_roll_6h"] = g["precipitation"].transform(lambda s: s.rolling(6, min_periods=1).sum())

    # CAMS dynamics (strictly <= t)
    df["cams_pm25_diff_1h"] = df["cams_pm25"] - g["cams_pm25"].shift(1)
    df["cams_pm25_diff_3h"] = df["cams_pm25"] - g["cams_pm25"].shift(3)
    df["pm25_minus_cams"] = df["pm25_now"] - df["cams_pm25"]

    # Calendar harmonics (12h and 6h cycles capture sub-daily oscillation e.g. DHBK)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_12h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_12h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_6h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["hour_6h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 6.0)

    # 4. V3 Spatial / Multi-Station features at the EXACT SAME hour t (no future leakage!)
    piv = df.pivot(index="hour", columns="location_id", values="pm25_now")
    station_ids = list(piv.columns)
    coords = st_meta.set_index("location_id")[["lat", "lon"]].to_dict("index")

    spatial_frames = []
    for sid in station_ids:
        others = [o for o in station_ids if o != sid]
        pure_others = [o for o in PURE_OPENAQ_STATIONS if o != sid]

        dists = {
            o: _haversine_km(coords[sid]["lat"], coords[sid]["lon"], coords[o]["lat"], coords[o]["lon"])
            for o in others
        }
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

    # 5. Split back strictly using original split column
    train_df = df[df["split"] == "train"].copy()
    valid_df = df[df["split"] == "valid"].copy()
    test_df = df[df["split"] == "test"].copy()

    # Drop invalid target or invalid pm25_now rows
    train_df = train_df.dropna(subset=["pm25_now", "target_next"]).copy()
    valid_df = valid_df.dropna(subset=["pm25_now", "target_next"]).copy()
    test_df = test_df.dropna(subset=["pm25_now", "target_next"]).copy()

    if drop_train_early_lag_na:
        # Drop the very first 24 hours of train where lag24 is missing (matches model_v1_ok)
        train_df = train_df.dropna(subset=["pm25_lag1_clean", "pm25_lag24_clean"]).copy()

    # Sort chronologically by (hour, location_id) — required for CatBoost has_time=True!
    train_df = train_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    valid_df = valid_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    test_df = test_df.sort_values(["hour", "location_id"]).reset_index(drop=True)

    # 6. Automated Leakage & Data Integrity Assertions
    assert train_df["hour"].max() < valid_df["hour"].min(), "Time leakage: train overlaps valid!"
    assert valid_df["hour"].max() < test_df["hour"].min(), "Time leakage: valid overlaps test!"
    for nm, sub in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        assert (sub["pm25_now"] >= 0).all(), f"Negative pm25_now found in {nm}!"
        assert (sub["target_next"] >= 0).all(), f"Negative target_next found in {nm}!"
        assert sub["target_next"].notna().all(), f"NaN target_next found in {nm}!"

    for fset_name, cols in get_feature_sets().items():
        for c in cols:
            assert "next" not in c.lower() and "target" not in c.lower(), f"Leakage feature {c} in {fset_name}!"
            assert c in train_df.columns, f"Missing feature {c}!"

    info = {
        "data_dir": str(data_dir),
        "cleaned_negative_pm25_now": n_neg_now,
        "cleaned_negative_pm25_next": n_neg_next,
        "rows": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        "openaq_strict_rows": {
            "train": int(((train_df["pm25_source"] == "openaq") & (train_df["next_source"] == "openaq")).sum()),
            "valid": int(((valid_df["pm25_source"] == "openaq") & (valid_df["next_source"] == "openaq")).sum()),
            "test": int(((test_df["pm25_source"] == "openaq") & (test_df["next_source"] == "openaq")).sum()),
        },
        "time_ranges": {
            "train": [str(train_df["hour"].min()), str(train_df["hour"].max())],
            "valid": [str(valid_df["hour"].min()), str(valid_df["hour"].max())],
            "test": [str(test_df["hour"].min()), str(test_df["hour"].max())],
        },
    }
    return train_df, valid_df, test_df, info


if __name__ == "__main__":
    tr, va, te, meta = load_and_prepare_data()
    print("=== Data Integrity Check PASSED ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    fsets = get_feature_sets()
    for k, v in fsets.items():
        print(f"  Feature set {k}: {len(v)} features")
