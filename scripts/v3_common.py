"""Unified V3 common data loading, feature engineering, metrics, bootstrap, and parsimony utilities.

All rules enforce:
- Valid-only evaluation during development (load_split("test") blocked when locked)
- Strictly causal features (<= t)
- Timezone standardized to Asia/Ho_Chi_Minh
- No overfit_gap metrics anywhere
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "interim" / "splits_v2"
STATIONS_META_PATH = PROJECT_ROOT / "data" / "interim" / "stations_train_six.csv"
REPORTS_DIR = PROJECT_ROOT / "reports" / "v3_unified"
MODELS_DIR = PROJECT_ROOT / "models" / "v3_unified"
CLEAN_REPORTS_DIR = PROJECT_ROOT / "reports" / "v3_clean"
CLEAN_MODELS_DIR = PROJECT_ROOT / "models" / "v3_clean"
TIMEZONE = "Asia/Ho_Chi_Minh"

_TEST_SPLIT_LOCKED = True

STATION_ONEHOT_MAP = {
    "DHBK": "st_dhbk",
    "Luu Quang Vu": "st_luu_quang_vu",
    "Minh Khai": "st_minh_khai",
    "Nguyen Van Cu": "st_nguyen_van_cu",
    "Nhan Chinh": "st_nhan_chinh",
    "OceanPark": "st_oceanpark",
}

# Explicit raw reanalysis columns in splits_v2 schema
RAW_ERA5_COLS: List[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "precipitation",
    "boundary_layer_height",
    "wind_u",
    "wind_v",
]

RAW_CAMS_COLS: List[str] = [
    "cams_pm25",
    "cams_pm10",
    "cams_no2",
    "cams_o3",
    "cams_dust",
    "cams_aod",
]

RAW_REANALYSIS_COLS: List[str] = RAW_ERA5_COLS + RAW_CAMS_COLS

# Explicit derived features that depend on RAW_ERA5_COLS or RAW_CAMS_COLS
DERIVED_REANALYSIS_COLS: List[str] = [
    "ventilation_index",
    "temp_diff_1h",
    "rh_diff_1h",
    "wind_diff_1h",
    "blh_diff_1h",
    "press_diff_3h",
    "precip_roll_3h",
    "precip_roll_6h",
    "cams_pm25_diff_1h",
    "cams_pm25_diff_3h",
    "pm25_minus_cams",
]

# Grouped causal features (matching archive_v2/scripts/common_data.py)
GROUP_1_HISTORY: List[str] = [
    "pm25_now",
    "pm25_lag1_clean",
    "pm25_lag2_clean",
    "pm25_lag3_clean",
    "pm25_lag6_clean",
    "pm25_lag12_clean",
    "pm25_lag24_clean",
    "pm25_lag48_clean",
    "pm25_lag168_clean",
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
]

GROUP_2_DYNAMICS: List[str] = [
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
]

GROUP_3_WEATHER: List[str] = [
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
]

GROUP_4_CAMS: List[str] = [
    "cams_pm25",
    "cams_no2",
    "cams_o3",
    "cams_dust",
    "cams_aod",
    "cams_pm25_diff_1h",
    "cams_pm25_diff_3h",
    "pm25_minus_cams",
]

GROUP_5_TIME: List[str] = [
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
]

GROUP_5_SOURCE: List[str] = [
    "is_openaq_now",
]

GROUP_5_STATION: List[str] = [
    "lat",
    "lon",
    "is_monitor_int",
    *STATION_ONEHOT_MAP.values(),
]

GROUP_5_CALENDAR_META_NUMERIC: List[str] = (
    GROUP_5_TIME + GROUP_5_SOURCE + GROUP_5_STATION
)

_F3 = ["pm25_lag1_clean", "pm25_lag24_clean", "wind_speed_10m"]
_F4 = _F3 + ["pm25_now"]
_F5 = _F4 + ["boundary_layer_height"]
_F6 = _F5 + ["relative_humidity_2m"]

_G1 = list(GROUP_1_HISTORY)
_G1_2 = _G1 + list(GROUP_2_DYNAMICS)
_G1_3 = _G1_2 + list(GROUP_3_WEATHER)
_G1_4 = _G1_3 + list(GROUP_4_CAMS)
_G1_5 = _G1_4 + list(GROUP_5_CALENDAR_META_NUMERIC)

FEATURE_SETS: Dict[str, List[str]] = {
    "f3": list(_F3),
    "f4": list(_F4),
    "f5": list(_F5),
    "f6": list(_F6),
    "g1": _G1,
    "g1_2": _G1_2,
    "g1_3": _G1_3,
    "g1_4": _G1_4,
    "g1_4_plus_time": _G1_4 + list(GROUP_5_TIME),
    "g1_4_plus_time_source": _G1_4 + list(GROUP_5_TIME) + list(GROUP_5_SOURCE),
    "g1_5": _G1_5,
    "g1_2_no_reanalysis": _G1_2 + list(GROUP_5_CALENDAR_META_NUMERIC),
}


def lock_test_split() -> bool:
    """Enable test split lock for Valid-only scripts."""
    global _TEST_SPLIT_LOCKED
    _TEST_SPLIT_LOCKED = True
    return _TEST_SPLIT_LOCKED


def unlock_test_split_for_final_eval() -> bool:
    """Unlock test split ONLY for final one-shot Test evaluation script."""
    global _TEST_SPLIT_LOCKED
    _TEST_SPLIT_LOCKED = False
    return _TEST_SPLIT_LOCKED


def assert_test_locked() -> None:
    """Assert test split is locked and calling load_split('test') raises AssertionError."""
    assert _TEST_SPLIT_LOCKED, "Test split lock flag must be True."
    raised = False
    try:
        load_split("test")
    except AssertionError:
        raised = True
    assert raised, "Test split lock failed: load_split('test') did not raise AssertionError!"


def load_split(name: str, data_dir: Path | str = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load a single parquet split; refuses 'test' whenever locked."""
    split_name = str(name).strip().lower()
    if split_name == "test":
        assert not _TEST_SPLIT_LOCKED, "Access to test split is LOCKED during Valid-only V3 experiments!"
    if split_name not in {"train", "valid", "test"}:
        raise ValueError(f"Unknown split name: {name}")

    path = Path(data_dir) / f"{split_name}.parquet"
    df = pd.read_parquet(path)
    df["hour"] = pd.to_datetime(df["hour"])
    if df["hour"].dt.tz is None:
        df["hour"] = df["hour"].dt.tz_localize(TIMEZONE)
    else:
        df["hour"] = df["hour"].dt.tz_convert(TIMEZONE)
    return df


def _build_engineered_frame(
    raw_df: pd.DataFrame,
    lag_reanalysis_hours: int = 0,
) -> Tuple[pd.DataFrame, int, int]:
    """Compute strictly causal features (<= t) on a continuous hourly grid."""
    st_meta = pd.read_csv(STATIONS_META_PATH)[["location_id", "lat", "lon", "is_monitor"]].copy()
    st_meta["is_monitor_int"] = st_meta["is_monitor"].astype(int)

    df = raw_df.copy()
    df["hour"] = pd.to_datetime(df["hour"])
    if df["hour"].dt.tz is None:
        df["hour"] = df["hour"].dt.tz_localize(TIMEZONE)
    else:
        df["hour"] = df["hour"].dt.tz_convert(TIMEZONE)

    drop_meta_cols = [c for c in ["lat", "lon", "is_monitor_int"] if c in df.columns]
    if drop_meta_cols:
        df = df.drop(columns=drop_meta_cols)
    df = df.merge(
        st_meta[["location_id", "lat", "lon", "is_monitor_int"]],
        on="location_id",
        how="left",
    )
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)

    n_neg_now = int((df["pm25_train"] < 0).sum())
    n_neg_next = int((df["pm25_next"] < 0).sum())
    has_next_source = "pm25_next_source" in df.columns

    # Continuous regular hourly grid per station
    full_hours = pd.date_range(df["hour"].min(), df["hour"].max(), freq="h", tz=TIMEZONE)
    station_ids_all = sorted(df["location_id"].unique().tolist())
    grid = pd.MultiIndex.from_product(
        [station_ids_all, full_hours],
        names=["location_id", "hour"],
    ).to_frame(index=False)

    df["_orig_row"] = True
    df = grid.merge(df, on=["location_id", "hour"], how="left")
    df["_orig_row"] = df["_orig_row"].fillna(False).astype(bool)
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)

    g = df.groupby("location_id", sort=False)

    # Track target's source (t+1) strictly outside X
    if has_next_source:
        df["next_source"] = df["pm25_next_source"]
    else:
        df["next_source"] = g["pm25_source"].shift(-1)

    # Clean sentinel negatives & source indicator
    df["pm25_now"] = df["pm25_train"].where(df["pm25_train"] >= 0, np.nan)
    df["target_next"] = df["pm25_next"].where(df["pm25_next"] >= 0, np.nan)
    df["is_openaq_now"] = (df["pm25_source"] == "openaq").fillna(False).astype(int)

    # Optional exact clock-hour shift of ALL raw ERA5/CAMS columns
    if lag_reanalysis_hours > 0:
        for col in RAW_REANALYSIS_COLS:
            if col in df.columns:
                df[col] = df[col].astype(float)
                df[col] = g[col].shift(lag_reanalysis_hours)

    # Group 1: Station PM2.5 history (strictly <= t)
    for k in [1, 2, 3, 6, 12, 23, 24, 48, 168]:
        df[f"pm25_lag{k}_clean"] = g["pm25_now"].shift(k)

    for w, mp in [(3, 1), (6, 2), (12, 4), (24, 6), (168, 24)]:
        df[f"roll_mean_{w}h"] = g["pm25_now"].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    df["roll_std_6h"] = g["pm25_now"].transform(lambda s: s.rolling(6, min_periods=2).std())
    df["roll_std_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).std())
    df["roll_min_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).min())
    df["roll_max_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).max())

    for span in [3, 12, 24]:
        df[f"ewm_{span}h"] = g["pm25_now"].transform(
            lambda s: s.ewm(span=span, adjust=False, min_periods=1).mean()
        )

    # Group 2: Momentum & mean-reversion (strictly <= t)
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

    # Weather & CAMS derived dynamics (computed AFTER any lag_reanalysis_hours shift)
    df["ventilation_index"] = df["wind_speed_10m"] * df["boundary_layer_height"]
    df["temp_diff_1h"] = df["temperature_2m"] - g["temperature_2m"].shift(1)
    df["rh_diff_1h"] = df["relative_humidity_2m"].astype(float) - g["relative_humidity_2m"].shift(1).astype(float)
    df["wind_diff_1h"] = df["wind_speed_10m"] - g["wind_speed_10m"].shift(1)
    df["blh_diff_1h"] = df["boundary_layer_height"] - g["boundary_layer_height"].shift(1)
    df["press_diff_3h"] = df["surface_pressure"] - g["surface_pressure"].shift(3)

    if lag_reanalysis_hours == 0:
        df["precip_roll_3h"] = g["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
        df["precip_roll_6h"] = g["precipitation"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    else:
        def _window_sum(col_series: pd.Series, group_keys: pd.Series, w: int) -> pd.Series:
            grp = col_series.groupby(group_keys, sort=False)
            stacked = pd.concat([grp.shift(k) for k in range(w)], axis=1)
            return stacked.sum(axis=1, min_count=1)

        df["precip_roll_3h"] = _window_sum(df["precipitation"], df["location_id"], 3)
        df["precip_roll_6h"] = _window_sum(df["precipitation"], df["location_id"], 6)

    df["cams_pm25_diff_1h"] = df["cams_pm25"] - g["cams_pm25"].shift(1)
    df["cams_pm25_diff_3h"] = df["cams_pm25"] - g["cams_pm25"].shift(3)
    df["pm25_minus_cams"] = df["pm25_now"] - df["cams_pm25"]

    # Group 5: Calendar & deterministic station one-hot
    df["is_weekend"] = (df["day_of_week"] >= 5).fillna(False).astype(int)
    df["hour_12h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_12h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_6h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["hour_6h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 6.0)
    for sname, col_name in STATION_ONEHOT_MAP.items():
        df[col_name] = (df["station_name"] == sname).fillna(False).astype(int)

    df = df[df["_orig_row"]].drop(columns=["_orig_row"]).reset_index(drop=True)
    return df, n_neg_now, n_neg_next


def _validate_splits(splits: List[Tuple[str, pd.DataFrame]]) -> None:
    """Automated leakage & data integrity assertions across engineered splits."""
    for i in range(len(splits) - 1):
        nm_a, df_a = splits[i]
        nm_b, df_b = splits[i + 1]
        assert df_a["hour"].max() < df_b["hour"].min(), f"Time leakage: {nm_a} overlaps {nm_b}!"
    for nm, sub in splits:
        assert (sub["pm25_now"] >= 0).all(), f"Negative pm25_now in {nm}"
        assert (sub["target_next"] >= 0).all(), f"Negative target_next in {nm}"
        assert sub["target_next"].notna().all(), f"NaN target_next in {nm}"

    forbidden = {"pm25_next_source", "next_source", "pm25_next", "target_next"}
    ref_df = splits[0][1]
    for fset_name, cols in FEATURE_SETS.items():
        for c in cols:
            assert c not in forbidden, f"Forbidden column {c} in {fset_name}"
            assert "next" not in c.lower() and "target" not in c.lower(), f"Leakage col {c} in {fset_name}"
            assert c in ref_df.columns, f"Missing feature {c} in {fset_name}"


def engineer_features_from_raw(
    raw_df: pd.DataFrame,
    lag_reanalysis_hours: int = 0,
    drop_train_early_lag_na: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Compute causal features on raw train+valid dataframe and return (train_df, valid_df, meta)."""
    df, n_neg_now, n_neg_next = _build_engineered_frame(raw_df, lag_reanalysis_hours=lag_reanalysis_hours)
    train_df = df[df["split"] == "train"].dropna(subset=["pm25_now", "target_next"]).copy()
    valid_df = df[df["split"] == "valid"].dropna(subset=["pm25_now", "target_next"]).copy()

    if drop_train_early_lag_na:
        train_df = train_df.dropna(subset=["pm25_lag1_clean", "pm25_lag24_clean"]).copy()

    train_df = train_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    valid_df = valid_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    _validate_splits([("train", train_df), ("valid", valid_df)])

    meta = {
        "lag_reanalysis_hours": int(lag_reanalysis_hours),
        "cleaned_negative_pm25_now": n_neg_now,
        "cleaned_negative_pm25_next": n_neg_next,
        "rows": {"train": len(train_df), "valid": len(valid_df)},
        "openaq_strict_rows": {
            "train": int(((train_df["pm25_source"] == "openaq") & (train_df["next_source"] == "openaq")).sum()),
            "valid": int(((valid_df["pm25_source"] == "openaq") & (valid_df["next_source"] == "openaq")).sum()),
        },
        "time_ranges": {
            "train": [str(train_df["hour"].min()), str(train_df["hour"].max())],
            "valid": [str(valid_df["hour"].min()), str(valid_df["hour"].max())],
        },
    }
    return train_df, valid_df, meta


def prepare_train_valid_test(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    drop_train_early_lag_na: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load train, valid, and test parquets (ONLY after unlocking test split) and engineer features."""
    raw_df = pd.concat(
        [
            load_split("train", data_dir=data_dir),
            load_split("valid", data_dir=data_dir),
            load_split("test", data_dir=data_dir),
        ],
        ignore_index=True,
    )
    df, n_neg_now, n_neg_next = _build_engineered_frame(raw_df, lag_reanalysis_hours=0)
    train_df = df[df["split"] == "train"].dropna(subset=["pm25_now", "target_next"]).copy()
    valid_df = df[df["split"] == "valid"].dropna(subset=["pm25_now", "target_next"]).copy()
    test_df = df[df["split"] == "test"].dropna(subset=["pm25_now", "target_next"]).copy()

    if drop_train_early_lag_na:
        train_df = train_df.dropna(subset=["pm25_lag1_clean", "pm25_lag24_clean"]).copy()

    train_df = train_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    valid_df = valid_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    test_df = test_df.sort_values(["hour", "location_id"]).reset_index(drop=True)
    _validate_splits([("train", train_df), ("valid", valid_df), ("test", test_df)])

    meta = {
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
    return train_df, valid_df, test_df, meta


def prepare_train_valid(
    data_dir: Path | str = DEFAULT_DATA_DIR,
    lag_reanalysis_hours: int = 0,
    drop_train_early_lag_na: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load ONLY train and valid parquets and engineer features."""
    assert_test_locked()
    tr_raw = load_split("train", data_dir=data_dir)
    va_raw = load_split("valid", data_dir=data_dir)
    raw_df = pd.concat([tr_raw, va_raw], ignore_index=True)
    return engineer_features_from_raw(
        raw_df,
        lag_reanalysis_hours=lag_reanalysis_hours,
        drop_train_early_lag_na=drop_train_early_lag_na,
    )


def build_lagged_reanalysis_features(
    raw_df: pd.DataFrame,
    lag_hours: int = 3,
    drop_train_early_lag_na: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build g1_5_lagged_reanalysis dataset shifting all raw ERA5/CAMS cols by lag_hours."""
    return engineer_features_from_raw(
        raw_df,
        lag_reanalysis_hours=lag_hours,
        drop_train_early_lag_na=drop_train_early_lag_na,
    )


def get_eval_masks(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Return boolean evaluation masks."""
    oaq_t = (df["pm25_source"] == "openaq").to_numpy()
    oaq_next = (df["next_source"] == "openaq").to_numpy()
    non_oaq_t = (df["is_openaq_now"] == 0).to_numpy()
    return {
        "openaq_strict": oaq_t & oaq_next,
        "openaq_t": oaq_t,
        "all_mixed": np.ones(len(df), dtype=bool),
        "non_openaq_now": non_oaq_t,
    }


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    b0_mae: Optional[float] = None,
) -> Dict[str, float]:
    """Compute regression metrics (never computes overfit_gap)."""
    yt_arr = np.asarray(y_true, dtype=float)
    yp_arr = np.asarray(y_pred, dtype=float)
    valid = (~np.isnan(yt_arr)) & (~np.isnan(yp_arr))
    yt, yp = yt_arr[valid], yp_arr[valid]
    if len(yt) == 0:
        return {
            "n": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "bias": np.nan,
            "mae_ge_50": np.nan,
            "r2": np.nan,
            "skill_vs_b0": np.nan,
        }

    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    ge50 = yt >= 50.0
    mae_ge_50 = float(np.mean(np.abs(err[ge50]))) if np.any(ge50) else np.nan
    denom = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else np.nan
    skill = float(1.0 - mae / b0_mae) if (b0_mae is not None and b0_mae > 0) else np.nan
    return {
        "n": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "mae_ge_50": mae_ge_50,
        "r2": r2,
        "skill_vs_b0": skill,
    }


def evaluate_valid_dual(
    valid_df: pd.DataFrame,
    y_pred: np.ndarray,
    b0_strict_mae: float,
    b0_all_mae: float,
) -> Dict[str, Any]:
    """Evaluate predictions on Valid openaq_strict (primary) and all_sources (secondary)."""
    y_true = valid_df["target_next"].to_numpy(dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    strict_mask = get_eval_masks(valid_df)["openaq_strict"]

    ms = regression_metrics(y_true[strict_mask], yp[strict_mask], b0_mae=b0_strict_mae)
    ma = regression_metrics(y_true, yp, b0_mae=b0_all_mae)

    return {
        "valid_n_openaq_strict": int(ms["n"]),
        "valid_mae_openaq_strict": ms["mae"],
        "valid_rmse_openaq_strict": ms["rmse"],
        "valid_bias_openaq_strict": ms["bias"],
        "valid_mae_ge_50_openaq_strict": ms["mae_ge_50"],
        "valid_r2_openaq_strict": ms["r2"],
        "valid_skill_openaq_strict": ms["skill_vs_b0"],
        "valid_n_all": int(ma["n"]),
        "valid_mae_all": ma["mae"],
        "valid_rmse_all": ma["rmse"],
        "valid_bias_all": ma["bias"],
        "valid_mae_ge_50_all": ma["mae_ge_50"],
        "valid_r2_all": ma["r2"],
        "valid_skill_all": ma["skill_vs_b0"],
    }


def paired_moving_block_bootstrap(
    valid_df: pd.DataFrame,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    block_size: int = 24,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Paired moving-block bootstrap matching pooled openaq_strict MAE difference exactly.

    For each hour t with >=1 strict sample on Valid:
      S_t = sum_{s in strict(t)} (|e_A(s,t)| - |e_B(s,t)|)
      N_t = |strict(t)|
    Over the continuous hourly grid (length M), sample contiguous blocks of length `block_size`
    with replacement, truncate to length M, and compute ratio estimator sum(S_t) / sum(N_t).
    """
    strict_mask = get_eval_masks(valid_df)["openaq_strict"]
    y_true = valid_df["target_next"].to_numpy(dtype=float)[strict_mask]
    pa = np.asarray(pred_a, dtype=float)[strict_mask]
    pb = np.asarray(pred_b, dtype=float)[strict_mask]
    hours_strict = pd.to_datetime(valid_df["hour"]).iloc[strict_mask]

    diff_row = np.abs(pa - y_true) - np.abs(pb - y_true)
    exact_diff_mae = float(np.mean(diff_row))

    hourly_df = pd.DataFrame({"hour": hours_strict, "S": diff_row, "N": 1.0})
    agg = hourly_df.groupby("hour", sort=True).sum()

    full_timeline = pd.date_range(agg.index.min(), agg.index.max(), freq="h", tz=TIMEZONE)
    agg = agg.reindex(full_timeline, fill_value=0.0)

    S = agg["S"].to_numpy(dtype=float)
    N = agg["N"].to_numpy(dtype=float)
    m_hours = len(S)
    n_strict_hours = int((N > 0).sum())

    if m_hours < block_size:
        raise ValueError(f"Timeline length {m_hours} < block_size {block_size}")

    n_starts = m_hours - block_size + 1
    n_blocks = int(math.ceil(m_hours / block_size))
    rng = np.random.default_rng(seed)

    boot_deltas = np.empty(n_boot, dtype=float)
    offsets = np.arange(block_size)

    for b in range(n_boot):
        starts = rng.integers(0, n_starts, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).ravel()[:m_hours]
        denom = float(np.sum(N[idx]))
        boot_deltas[b] = float(np.sum(S[idx]) / denom) if denom > 0 else np.nan

    boot_deltas = boot_deltas[~np.isnan(boot_deltas)]
    se = float(np.std(boot_deltas, ddof=1))
    ci_low, ci_high = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "diff_mae": exact_diff_mae,
        "abs_diff_mae": abs(exact_diff_mae),
        "se": se,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "n_samples_strict": int(len(diff_row)),
        "n_hours_strict": n_strict_hours,
        "timeline_hours": int(m_hours),
        "block_size": int(block_size),
        "n_boot": int(len(boot_deltas)),
    }


def select_by_parsimony(
    df: pd.DataFrame,
    epsilon: float,
    parsimony_key_fn: Callable[[pd.Series], Tuple[Any, ...]],
    metric_col: str = "valid_mae_openaq_strict",
) -> Dict[str, Any]:
    """
    Select the simplest configuration whose `metric_col` is within `min_oaq + epsilon`.
    Returns chosen row, threshold, eligible rows, and step_loss = chosen_mae - min_oaq.
    """
    if len(df) == 0:
        raise ValueError("Empty candidate DataFrame passed to select_by_parsimony.")

    min_oaq = float(df[metric_col].min())
    threshold = min_oaq + float(epsilon)
    eligible = df[df[metric_col] <= threshold + 1e-12].copy()
    assert len(eligible) > 0, "No eligible candidate found in select_by_parsimony."

    sort_keys = [(*parsimony_key_fn(row), float(row[metric_col])) for _, row in eligible.iterrows()]
    order_idx = sorted(range(len(eligible)), key=lambda i: sort_keys[i])
    chosen_row = eligible.iloc[order_idx[0]].copy()
    chosen_mae = float(chosen_row[metric_col])
    step_loss = chosen_mae - min_oaq

    return {
        "min_oaq": min_oaq,
        "threshold": threshold,
        "eligible_df": eligible.iloc[order_idx].copy(),
        "chosen_row": chosen_row,
        "chosen_mae": chosen_mae,
        "step_loss": float(step_loss),
    }


def configure_plot_axes(
    ax: Any,
    y_values: Iterable[float] | None = None,
    pad_bottom_frac: float = 0.15,
    pad_top_frac: float = 0.18,
) -> None:
    """Apply consistent V3 plot hygiene: useOffset=False, padded ylim, clean spines/grid."""
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.yaxis.get_major_formatter().set_useOffset(False)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if y_values is not None:
        arr = np.asarray(list(y_values), dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) > 0:
            y_min = float(np.min(arr))
            y_max = float(np.max(arr))
            span = max(y_max - y_min, 1e-4)
            ax.set_ylim(y_min - pad_bottom_frac * span, y_max + pad_top_frac * span)


def breakdown_by_station_and_source(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Break down predictions across all 6 stations and 4 mutually-exclusive source groups."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb0 = df["pm25_now"].to_numpy(dtype=float)

    src = df["pm25_source"].astype(str).to_numpy()
    nxt = df["next_source"].astype(str).to_numpy()
    strict_mask = (src == "openaq") & (nxt == "openaq")

    station_rows: List[Dict[str, Any]] = []
    for sname in sorted(df["station_name"].dropna().astype(str).unique().tolist()):
        m = (df["station_name"].astype(str) == sname).to_numpy()
        b0_m = regression_metrics(yt[m], yb0[m])
        res = regression_metrics(yt[m], yp[m], b0_mae=b0_m["mae"])
        lid = int(df.loc[m, "location_id"].iloc[0]) if np.any(m) else -1
        pct_strict = float(np.mean(strict_mask[m]) * 100.0) if np.any(m) else np.nan
        station_rows.append(
            {
                "station_name": sname,
                "location_id": lid,
                "n_samples": res["n"],
                "pct_openaq_strict": pct_strict,
                "mae": res["mae"],
                "rmse": res["rmse"],
                "bias": res["bias"],
                "mae_ge_50": res["mae_ge_50"],
                "r2": res["r2"],
                "b0_mae": b0_m["mae"],
                "skill_vs_b0": res["skill_vs_b0"],
            }
        )

    cams_mask = (src == "cams_openmeteo") | (nxt == "cams_openmeteo")
    source_masks = [
        ("openaq -> openaq", strict_mask),
        ("openweather -> openweather", (src == "openweather") & (nxt == "openweather")),
        ("cams_openmeteo", cams_mask),
        ("cross_source", (src != nxt) & (~cams_mask)),
    ]

    total_n = max(len(df), 1)
    source_rows: List[Dict[str, Any]] = []
    for grp_name, m in source_masks:
        b0_m = regression_metrics(yt[m], yb0[m])
        res = regression_metrics(yt[m], yp[m], b0_mae=b0_m["mae"])
        source_rows.append(
            {
                "source_group": grp_name,
                "n_samples": res["n"],
                "pct_rows": float(np.sum(m) / total_n * 100.0),
                "mae": res["mae"],
                "rmse": res["rmse"],
                "bias": res["bias"],
                "mae_ge_50": res["mae_ge_50"],
                "r2": res["r2"],
                "b0_mae": b0_m["mae"],
                "skill_vs_b0": res["skill_vs_b0"],
            }
        )
    return pd.DataFrame(station_rows), pd.DataFrame(source_rows)

