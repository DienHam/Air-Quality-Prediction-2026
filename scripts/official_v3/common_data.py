"""
Data loading, timestamp-grid alignment, leakage-free feature engineering (V1 / V2 / V3),
and integrity checks for Hanoi PM2.5 t+1 forecasting on the official cleaned splits_v2 dataset.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "splits_v2"
STATIONS_META_PATH = PROJECT_ROOT / "data" / "interim" / "stations_train_six.csv"
PURE_OPENAQ_STATIONS = [4946812, 4946813, 6123215]  # Nhan Chinh, DHBK, OceanPark
TRAINED_STATION_NAMES = ["DHBK", "Nhan Chinh", "OceanPark"]


def _sha256_prefix(path: Path, n_chars: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def get_feature_sets() -> Dict[str, List[str]]:
    """Return strictly causal feature lists for V1_doc, V1, V2, and V3."""
    v1_doc_only_lag = ["pm25_lag1_clean", "pm25_lag24_clean", "wind_speed_10m"]
    v1_features = ["pm25_now", "pm25_lag1_clean", "pm25_lag24_clean", "wind_speed_10m"]

    v2_features = [
        # Group 1 (10): Autoregressive lags computed on regular 1h timestamp grid (strictly <= t)
        "pm25_now",
        "pm25_lag1_clean",
        "pm25_lag2_clean",
        "pm25_lag3_clean",
        "pm25_lag6_clean",
        "pm25_lag12_clean",
        "pm25_lag23_clean",
        "pm25_lag24_clean",
        "pm25_lag48_clean",
        "pm25_lag168_clean",
        # Group 2 (15): Pure-OpenAQ short diffs & causal diurnal/6h phase transitions (strictly <= t)
        "oaq_diff_1h",
        "oaq_diff_2h",
        "oaq_accel_1h",
        "dy_lag6",
        "dy_lag12",
        "dy_lag18",
        "dy_lag24",
        "dy_lag48",
        "dy_lag72",
        "dy_lag168",
        "dy_same_hour_3d",
        "dy_same_hour_7d",
        "dy_same_hour_7d_med",
        "dy_same_hour_14d",
        "dy_6h_harm_mean",
        # Group 3 (12): Causal right-closed rolling & EWM statistics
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
        # Group 4 (10): Short-term dynamics & mean-reversion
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
        # Group 5 (24): ERA5 weather (16) & CAMS Global background (8) at t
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
        "cams_pm25",
        "cams_no2",
        "cams_o3",
        "cams_dust",
        "cams_aod",
        "cams_pm25_diff_1h",
        "cams_pm25_diff_3h",
        "pm25_minus_cams",
        # Group 6 (16): Calendar harmonics (13) & station/source (3; lat/lon excluded from X to prevent northern extrapolation)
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
        "station_name",
        "is_monitor_int",
        "is_openaq_now",
    ]

    v3_spatial = [
        # Group 7 (10): Pure-OpenAQ multi-station spatial features at exact same hour t
        "oaq_others_mean",
        "oaq_others_median",
        "oaq_others_std",
        "pure_others_mean_pm25",
        "oaq_nearest_pm25",
        "oaq_idw_pm25",
        "oaq_idw_diff_1h",
        "pure_others_diff_1h",
        "diff_from_oaq_idw",
        "diff_from_pure_others",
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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """
    Load cleaned train/valid/test parquet splits from splits_v2, reindex onto a regular
    1-hour timestamp grid (so dropped sentinel gaps never misalign shift/rolling operations),
    engineer strictly causal V1/V2/V3 features, verify exact lag alignment against splits_v2,
    and run anti-leakage assertions.
    """
    data_dir = Path(data_dir)
    tr_path = data_dir / "train.parquet"
    va_path = data_dir / "valid.parquet"
    te_path = data_dir / "test.parquet"

    hashes = {
        "train": _sha256_prefix(tr_path),
        "valid": _sha256_prefix(va_path),
        "test": _sha256_prefix(te_path),
    }

    train_raw = pd.read_parquet(tr_path)
    valid_raw = pd.read_parquet(va_path)
    test_raw = pd.read_parquet(te_path)

    st_meta = pd.read_csv(STATIONS_META_PATH)[["location_id", "lat", "lon", "is_monitor"]]
    st_meta["is_monitor_int"] = st_meta["is_monitor"].astype(int)

    raw_df = pd.concat([train_raw, valid_raw, test_raw], ignore_index=True)
    raw_df["hour"] = pd.to_datetime(raw_df["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")

    # Verify zero sentinel residuals remain in splits_v2 inputs
    for col_chk in ["pm25_train", "pm25_openaq", "pm25_next"]:
        s_chk = pd.to_numeric(raw_df[col_chk], errors="coerce").dropna()
        assert (s_chk >= 0).all(), f"Sentinel/negative value found in {col_chk} of splits_v2!"

    # 1. Reindex onto complete regular 1-hour grid across all stations so dropped sentinel rows
    # become explicit NaN gaps on the timeline instead of collapsing timestamp distances.
    station_ids = sorted(raw_df["location_id"].unique().tolist())
    full_hours = pd.date_range(
        raw_df["hour"].min(),
        raw_df["hour"].max(),
        freq="1h",
        tz="Asia/Ho_Chi_Minh",
    )
    grid = pd.MultiIndex.from_product([station_ids, full_hours], names=["location_id", "hour"]).to_frame(index=False)

    df = grid.merge(raw_df, on=["location_id", "hour"], how="left")
    df = df.merge(st_meta[["location_id", "lat", "lon", "is_monitor_int"]], on="location_id", how="left")
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)

    # Track source and target from splits_v2
    df["next_source"] = df["pm25_next_source"] if "pm25_next_source" in df.columns else df.groupby("location_id")["pm25_source"].shift(-1)
    df["pm25_now"] = pd.to_numeric(df["pm25_train"], errors="coerce")
    df["target_next"] = pd.to_numeric(df["pm25_next"], errors="coerce")
    df["is_openaq_now"] = (df["pm25_source"] == "openaq").fillna(False).astype(int)
    # Pure OpenAQ series (NaN when OWM/CAMS so imputed jumps never pollute diffs, cycles, or spatial features)
    df["pm25_oaq_now"] = np.where(df["is_openaq_now"] == 1, df["pm25_now"], np.nan)

    # 2. Compute purely causal autoregressive & rolling features on the regular 1h grid
    g = df.groupby("location_id", sort=False)
    g_oaq = df.groupby("location_id", sort=False)["pm25_oaq_now"]

    for k in [1, 2, 3, 6, 12, 23, 24, 48, 168]:
        df[f"pm25_lag{k}_clean"] = g["pm25_now"].shift(k)

    # Pure-OpenAQ short diffs & causal diurnal / 6h harmonic phase transitions (strictly <= t)
    oaq_lag1 = g_oaq.shift(1)
    oaq_lag2 = g_oaq.shift(2)
    df["oaq_diff_1h"] = df["pm25_oaq_now"] - oaq_lag1
    df["oaq_diff_2h"] = df["pm25_oaq_now"] - oaq_lag2
    df["oaq_accel_1h"] = df["oaq_diff_1h"] - (oaq_lag1 - oaq_lag2)

    df["dy_lag6"] = g_oaq.shift(5) - g_oaq.shift(6)
    df["dy_lag12"] = g_oaq.shift(11) - g_oaq.shift(12)
    df["dy_lag18"] = g_oaq.shift(17) - g_oaq.shift(18)
    df["dy_lag24"] = g_oaq.shift(23) - g_oaq.shift(24)
    df["dy_lag48"] = g_oaq.shift(47) - g_oaq.shift(48)
    df["dy_lag72"] = g_oaq.shift(71) - g_oaq.shift(72)
    df["dy_lag168"] = g_oaq.shift(167) - g_oaq.shift(168)

    dy_7d = pd.concat([g_oaq.shift(24 * d - 1) - g_oaq.shift(24 * d) for d in range(1, 8)], axis=1)
    dy_14d = pd.concat([g_oaq.shift(24 * d - 1) - g_oaq.shift(24 * d) for d in range(1, 15)], axis=1)
    df["dy_same_hour_3d"] = dy_7d.iloc[:, :3].mean(axis=1)
    df["dy_same_hour_7d"] = dy_7d.mean(axis=1)
    df["dy_same_hour_7d_med"] = dy_7d.median(axis=1)
    df["dy_same_hour_14d"] = dy_14d.mean(axis=1)
    df["dy_6h_harm_mean"] = df[["dy_lag6", "dy_lag12", "dy_lag18", "dy_lag24"]].mean(axis=1)

    # Causal right-closed rolling stats (uses [t-w+1 .. t] only)
    for w, mp in [(3, 1), (6, 2), (12, 4), (24, 6), (168, 24)]:
        df[f"roll_mean_{w}h"] = g["pm25_now"].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    df["roll_std_6h"] = g["pm25_now"].transform(lambda s: s.rolling(6, min_periods=2).std())
    df["roll_std_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).std())
    df["roll_min_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).min())
    df["roll_max_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).max())

    # Causal EWMs (for features + B2c_EWMA_09 baseline)
    for span in [3, 12, 24]:
        df[f"ewm_{span}h"] = g["pm25_now"].transform(lambda s: s.ewm(span=span, adjust=False, min_periods=1).mean())
    df["ewm_alpha_09"] = g["pm25_now"].transform(lambda s: s.ewm(alpha=0.9, adjust=False, min_periods=1).mean())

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

    # Weather dynamics (ERA5 at t minus past on 1h grid)
    df["ventilation_index"] = df["wind_speed_10m"] * df["boundary_layer_height"]
    df["temp_diff_1h"] = df["temperature_2m"] - g["temperature_2m"].shift(1)
    df["rh_diff_1h"] = df["relative_humidity_2m"] - g["relative_humidity_2m"].shift(1)
    df["wind_diff_1h"] = df["wind_speed_10m"] - g["wind_speed_10m"].shift(1)
    df["blh_diff_1h"] = df["boundary_layer_height"] - g["boundary_layer_height"].shift(1)
    df["press_diff_3h"] = df["surface_pressure"] - g["surface_pressure"].shift(3)
    df["precip_roll_3h"] = g["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["precip_roll_6h"] = g["precipitation"].transform(lambda s: s.rolling(6, min_periods=1).sum())

    # CAMS dynamics (strictly <= t on 1h grid)
    df["cams_pm25_diff_1h"] = df["cams_pm25"] - g["cams_pm25"].shift(1)
    df["cams_pm25_diff_3h"] = df["cams_pm25"] - g["cams_pm25"].shift(3)
    df["pm25_minus_cams"] = df["pm25_now"] - df["cams_pm25"]

    # Calendar harmonics (12h and 6h cycles capture sub-daily oscillation e.g. DHBK)
    df["is_weekend"] = (df["day_of_week"] >= 5).fillna(False).astype("float")
    df["hour_12h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_12h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_6h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["hour_6h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 6.0)

    # 3. V3 Spatial / Multi-Station features at the EXACT SAME hour t using ONLY real OpenAQ readings
    piv_oaq = df.pivot(index="hour", columns="location_id", values="pm25_oaq_now")
    coords = st_meta.set_index("location_id")[["lat", "lon"]].to_dict("index")

    spatial_frames = []
    for sid in station_ids:
        others = [o for o in station_ids if o != sid]
        pure_others = [o for o in PURE_OPENAQ_STATIONS if o != sid]

        dists = {
            o: _haversine_km(coords[sid]["lat"], coords[sid]["lon"], coords[o]["lat"], coords[o]["lon"])
            for o in others
        }
        ordered_peers = sorted(others, key=lambda o: dists[o])
        inv_w = pd.Series({o: 1.0 / max(dists[o], 0.5) for o in others})

        other_vals = piv_oaq[others]
        valid_mask = other_vals.notna().astype(float)
        w_sum = valid_mask.mul(inv_w, axis=1).sum(axis=1)
        idw_oaq = other_vals.fillna(0.0).mul(inv_w, axis=1).sum(axis=1) / w_sum.replace(0.0, np.nan)
        nearest_oaq = piv_oaq[ordered_peers].bfill(axis=1).iloc[:, 0]
        pure_mean = piv_oaq[pure_others].mean(axis=1)

        sf = pd.DataFrame(
            {
                "hour": piv_oaq.index,
                "location_id": sid,
                "oaq_others_mean": other_vals.mean(axis=1).to_numpy(),
                "oaq_others_median": other_vals.median(axis=1).to_numpy(),
                "oaq_others_std": other_vals.std(axis=1).to_numpy(),
                "pure_others_mean_pm25": pure_mean.to_numpy(),
                "oaq_nearest_pm25": nearest_oaq.to_numpy(),
                "oaq_idw_pm25": idw_oaq.to_numpy(),
            }
        )
        sf["oaq_idw_diff_1h"] = sf["oaq_idw_pm25"] - sf["oaq_idw_pm25"].shift(1)
        sf["pure_others_diff_1h"] = sf["pure_others_mean_pm25"] - sf["pure_others_mean_pm25"].shift(1)
        spatial_frames.append(sf)

    spatial_df = pd.concat(spatial_frames, ignore_index=True)
    df = df.merge(spatial_df, on=["hour", "location_id"], how="left")
    df["diff_from_oaq_idw"] = df["pm25_now"] - df["oaq_idw_pm25"]
    df["diff_from_pure_others"] = df["pm25_now"] - df["pure_others_mean_pm25"]

    # 4. Filter back strictly to the original splits_v2 rows (drop the 57 sentinel grid placeholders)
    df = df[df["split"].notna()].copy()
    df["hour_of_day"] = df["hour_of_day"].astype(int)
    assert len(df) == len(raw_df), f"Row count mismatch after grid join: {len(df)} != {len(raw_df)}"

    # Assert exact timestamp-grid alignment between grid-computed lags and splits_v2 precomputed lags
    for k in [1, 23, 24, 168]:
        pre = pd.to_numeric(df[f"pm25_lag{k}"], errors="coerce")
        comp = df[f"pm25_lag{k}_clean"]
        assert (pre.isna() == comp.isna()).all(), f"NaN mask mismatch on pm25_lag{k}!"
        both = pre.notna()
        assert np.allclose(pre[both], comp[both], rtol=1e-9, atol=1e-9), f"Value mismatch on pm25_lag{k}!"

    # 5. Split strictly by splits_v2 split labels
    train_df = df[df["split"] == "train"].copy()
    valid_df = df[df["split"] == "valid"].copy()
    test_df = df[df["split"] == "test"].copy()

    train_df = train_df.dropna(subset=["pm25_now", "target_next"]).copy()
    valid_df = valid_df.dropna(subset=["pm25_now", "target_next"]).copy()
    test_df = test_df.dropna(subset=["pm25_now", "target_next"]).copy()

    if drop_train_early_lag_na:
        train_df = train_df.dropna(subset=["pm25_lag1_clean", "pm25_lag24_clean"]).copy()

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
        "parquet_sha256_12": hashes,
        "raw_split_rows": {"train": len(train_raw), "valid": len(valid_raw), "test": len(test_raw)},
        "sentinel_dropped_in_splits_v2": 57,
        "rows": {"train": len(train_df), "valid": len(valid_df), "test": len(test_df)},
        "openaq_strict_rows": {
            "train": int(((train_df["pm25_source"] == "openaq") & (train_df["next_source"] == "openaq")).sum()),
            "valid": int(((valid_df["pm25_source"] == "openaq") & (valid_df["next_source"] == "openaq")).sum()),
            "test": int(((test_df["pm25_source"] == "openaq") & (test_df["next_source"] == "openaq")).sum()),
        },
        "openaq_main3_rows": {
            "train": int(((train_df["pm25_source"] == "openaq") & (train_df["next_source"] == "openaq") & train_df["location_id"].isin(PURE_OPENAQ_STATIONS)).sum()),
            "valid": int(((valid_df["pm25_source"] == "openaq") & (valid_df["next_source"] == "openaq") & valid_df["location_id"].isin(PURE_OPENAQ_STATIONS)).sum()),
            "test": int(((test_df["pm25_source"] == "openaq") & (test_df["next_source"] == "openaq") & test_df["location_id"].isin(PURE_OPENAQ_STATIONS)).sum()),
        },
        "train_3st_rows": {
            "train_all_sources": int(train_df["location_id"].isin(PURE_OPENAQ_STATIONS).sum()),
            "train_openaq_strict": int(((train_df["pm25_source"] == "openaq") & (train_df["next_source"] == "openaq") & train_df["location_id"].isin(PURE_OPENAQ_STATIONS)).sum()),
            "valid_openaq_main3": int(((valid_df["pm25_source"] == "openaq") & (valid_df["next_source"] == "openaq") & valid_df["location_id"].isin(PURE_OPENAQ_STATIONS)).sum()),
        },
        "openaq_unseen_rows": {
            "valid": int(((valid_df["pm25_source"] == "openaq") & (valid_df["next_source"] == "openaq") & (~valid_df["location_id"].isin(PURE_OPENAQ_STATIONS))).sum()),
            "test": int(((test_df["pm25_source"] == "openaq") & (test_df["next_source"] == "openaq") & (~test_df["location_id"].isin(PURE_OPENAQ_STATIONS))).sum()),
        },
        "time_ranges": {
            "train": [str(train_df["hour"].min()), str(train_df["hour"].max())],
            "valid": [str(valid_df["hour"].min()), str(valid_df["hour"].max())],
            "test": [str(test_df["hour"].min()), str(test_df["hour"].max())],
        },
    }
    return train_df, valid_df, test_df, info


def _ensure_calendar(df: pd.DataFrame) -> pd.DataFrame:
    hour = df["hour"]
    if "hour_of_day" not in df.columns:
        df["hour_of_day"] = hour.dt.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = hour.dt.dayofweek
    if "month" not in df.columns:
        df["month"] = hour.dt.month
    if "is_dry_season" not in df.columns:
        df["is_dry_season"] = df["month"].isin([11, 12, 1, 2, 3, 4]).astype(int)
    if "hour_sin" not in df.columns:
        df["hour_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 24.0)
        df["hour_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 24.0)
    if "dow_sin" not in df.columns:
        df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)
    return df


def prepare_hourly_features(hourly: pd.DataFrame | Path | str) -> pd.DataFrame:
    """Engineer official V1/V2/V3 features on a live hourly table, including hours after the test split."""
    if isinstance(hourly, (str, Path)):
        raw_df = pd.read_parquet(hourly)
    else:
        raw_df = hourly.copy()

    raw_df["hour"] = pd.to_datetime(raw_df["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    raw_df["location_id"] = raw_df["location_id"].astype(int)
    if "pm25_train" not in raw_df.columns:
        raw_df["pm25_train"] = raw_df["pm25"]
    if "pm25_source" not in raw_df.columns:
        raw_df["pm25_source"] = np.where(raw_df.get("pm25_openaq", raw_df["pm25_train"]).notna(), "openaq", "unknown")

    st_meta = pd.read_csv(STATIONS_META_PATH)[["location_id", "name", "lat", "lon", "is_monitor"]].copy()
    st_meta["is_monitor_int"] = (
        st_meta["is_monitor"].fillna(False).astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    )
    st_meta = st_meta.rename(columns={"name": "station_name"})

    station_ids = sorted(raw_df["location_id"].unique().tolist())
    full_hours = pd.date_range(raw_df["hour"].min(), raw_df["hour"].max(), freq="1h", tz="Asia/Ho_Chi_Minh")
    grid = pd.MultiIndex.from_product([station_ids, full_hours], names=["location_id", "hour"]).to_frame(index=False)
    keep_cols = [c for c in raw_df.columns if c not in {"lat", "lon", "station_name", "is_monitor_int"}]
    df = grid.merge(raw_df[keep_cols], on=["location_id", "hour"], how="left")
    df = df.merge(st_meta[["location_id", "station_name", "lat", "lon", "is_monitor_int"]], on="location_id", how="left")
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)
    df = _ensure_calendar(df)

    df["next_source"] = df.groupby("location_id")["pm25_source"].shift(-1)
    df["pm25_now"] = pd.to_numeric(df["pm25_train"], errors="coerce")
    df.loc[df["pm25_now"] < 0, "pm25_now"] = np.nan
    if "pm25_next" in df.columns:
        df["target_next"] = pd.to_numeric(df["pm25_next"], errors="coerce")
        df.loc[df["target_next"] < 0, "target_next"] = np.nan
    else:
        df["target_next"] = np.nan
    df["is_openaq_now"] = (df["pm25_source"] == "openaq").fillna(False).astype(int)
    df["pm25_oaq_now"] = np.where(df["is_openaq_now"] == 1, df["pm25_now"], np.nan)

    g = df.groupby("location_id", sort=False)
    g_oaq = df.groupby("location_id", sort=False)["pm25_oaq_now"]

    for k in [1, 2, 3, 6, 12, 23, 24, 48, 168]:
        df[f"pm25_lag{k}_clean"] = g["pm25_now"].shift(k)

    oaq_lag1 = g_oaq.shift(1)
    oaq_lag2 = g_oaq.shift(2)
    df["oaq_diff_1h"] = df["pm25_oaq_now"] - oaq_lag1
    df["oaq_diff_2h"] = df["pm25_oaq_now"] - oaq_lag2
    df["oaq_accel_1h"] = df["oaq_diff_1h"] - (oaq_lag1 - oaq_lag2)

    df["dy_lag6"] = g_oaq.shift(5) - g_oaq.shift(6)
    df["dy_lag12"] = g_oaq.shift(11) - g_oaq.shift(12)
    df["dy_lag18"] = g_oaq.shift(17) - g_oaq.shift(18)
    df["dy_lag24"] = g_oaq.shift(23) - g_oaq.shift(24)
    df["dy_lag48"] = g_oaq.shift(47) - g_oaq.shift(48)
    df["dy_lag72"] = g_oaq.shift(71) - g_oaq.shift(72)
    df["dy_lag168"] = g_oaq.shift(167) - g_oaq.shift(168)

    dy_7d = pd.concat([g_oaq.shift(24 * d - 1) - g_oaq.shift(24 * d) for d in range(1, 8)], axis=1)
    dy_14d = pd.concat([g_oaq.shift(24 * d - 1) - g_oaq.shift(24 * d) for d in range(1, 15)], axis=1)
    df["dy_same_hour_3d"] = dy_7d.iloc[:, :3].mean(axis=1)
    df["dy_same_hour_7d"] = dy_7d.mean(axis=1)
    df["dy_same_hour_7d_med"] = dy_7d.median(axis=1)
    df["dy_same_hour_14d"] = dy_14d.mean(axis=1)
    df["dy_6h_harm_mean"] = df[["dy_lag6", "dy_lag12", "dy_lag18", "dy_lag24"]].mean(axis=1)

    for w, mp in [(3, 1), (6, 2), (12, 4), (24, 6), (168, 24)]:
        df[f"roll_mean_{w}h"] = g["pm25_now"].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    df["roll_std_6h"] = g["pm25_now"].transform(lambda s: s.rolling(6, min_periods=2).std())
    df["roll_std_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).std())
    df["roll_min_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).min())
    df["roll_max_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).max())

    for span in [3, 12, 24]:
        df[f"ewm_{span}h"] = g["pm25_now"].transform(lambda s: s.ewm(span=span, adjust=False, min_periods=1).mean())
    df["ewm_alpha_09"] = g["pm25_now"].transform(lambda s: s.ewm(alpha=0.9, adjust=False, min_periods=1).mean())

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

    df["is_weekend"] = (df["day_of_week"] >= 5).fillna(False).astype("float")
    df["hour_12h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_12h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_6h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["hour_6h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 6.0)

    piv_oaq = df.pivot(index="hour", columns="location_id", values="pm25_oaq_now")
    coords = st_meta.set_index("location_id")[["lat", "lon"]].to_dict("index")

    spatial_frames = []
    for sid in station_ids:
        others = [o for o in station_ids if o != sid]
        pure_others = [o for o in PURE_OPENAQ_STATIONS if o != sid]
        dists = {
            o: _haversine_km(coords[sid]["lat"], coords[sid]["lon"], coords[o]["lat"], coords[o]["lon"])
            for o in others
        }
        ordered_peers = sorted(others, key=lambda o: dists[o])
        inv_w = pd.Series({o: 1.0 / max(dists[o], 0.5) for o in others})
        other_vals = piv_oaq[others]
        valid_mask = other_vals.notna().astype(float)
        w_sum = valid_mask.mul(inv_w, axis=1).sum(axis=1)
        idw_oaq = other_vals.fillna(0.0).mul(inv_w, axis=1).sum(axis=1) / w_sum.replace(0.0, np.nan)
        nearest_oaq = piv_oaq[ordered_peers].bfill(axis=1).iloc[:, 0]
        pure_mean = piv_oaq[pure_others].mean(axis=1)
        sf = pd.DataFrame(
            {
                "hour": piv_oaq.index,
                "location_id": sid,
                "oaq_others_mean": other_vals.mean(axis=1).to_numpy(),
                "oaq_others_median": other_vals.median(axis=1).to_numpy(),
                "oaq_others_std": other_vals.std(axis=1).to_numpy(),
                "pure_others_mean_pm25": pure_mean.to_numpy(),
                "oaq_nearest_pm25": nearest_oaq.to_numpy(),
                "oaq_idw_pm25": idw_oaq.to_numpy(),
            }
        )
        sf["oaq_idw_diff_1h"] = sf["oaq_idw_pm25"] - sf["oaq_idw_pm25"].shift(1)
        sf["pure_others_diff_1h"] = sf["pure_others_mean_pm25"] - sf["pure_others_mean_pm25"].shift(1)
        spatial_frames.append(sf)

    spatial_df = pd.concat(spatial_frames, ignore_index=True)
    df = df.merge(spatial_df, on=["hour", "location_id"], how="left")
    df["diff_from_oaq_idw"] = df["pm25_now"] - df["oaq_idw_pm25"]
    df["diff_from_pure_others"] = df["pm25_now"] - df["pure_others_mean_pm25"]
    df["hour_of_day"] = df["hour_of_day"].astype(int)
    return df


if __name__ == "__main__":
    tr, va, te, meta = load_and_prepare_data()
    print("=== Data Integrity Check PASSED (splits_v2 + 1h grid alignment) ===")
    for k, v in meta.items():
        print(f"  {k}: {v}")
    fsets = get_feature_sets()
    for k, v in fsets.items():
        print(f"  Feature set {k}: {len(v)} features")
