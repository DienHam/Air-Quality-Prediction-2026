"""Data preparation, leakage checks, and sliding-window builder for V4 sequence models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

DEFAULT_TRAIN_END = "2026-07-22 15:00:00+07:00"
DEFAULT_VALID_END = "2026-09-23 18:00:00+07:00"
TZ_NAME = "Asia/Ho_Chi_Minh"

STATION_NAMES = {
    2161292: "Luu Quang Vu",
    2161306: "Minh Khai",
    4946811: "Nguyen Van Cu",
    4946812: "Nhan Chinh",
    4946813: "DHBK",
    6123215: "OceanPark",
}

# Exogenous features at step tau <= t (cams_pm10 excluded: corr=0.9986 with cams_pm25).
ERA5_FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_u",
    "wind_v",
    "precipitation",
    "boundary_layer_height",
]

CAMS_FEATURES = [
    "cams_pm25",
    "cams_no2",
    "cams_o3",
    "cams_dust",
    "cams_aod",
]

CALENDAR_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_dry_season",
]

FEATURE_SET_COLUMNS = {
    "pm_only": [],
    "pm_era5": ERA5_FEATURES + CALENDAR_FEATURES,
    "pm_cams": CAMS_FEATURES + CALENDAR_FEATURES,
    "all": ERA5_FEATURES + CAMS_FEATURES + CALENDAR_FEATURES,
}


@dataclass
class SplitData:
    """Container for sequence tensors, targets, baselines, and metadata of one split."""

    X: np.ndarray          # (N, seq_len, n_features) scaled
    station_idx: np.ndarray  # (N,) int64
    y: np.ndarray          # (N,) float32 target pm25 at t+1
    b0: np.ndarray         # (N,) float32 pm25 at t (Persistence)
    b1: np.ndarray         # (N,) float32 pm25 at t-23 (Seasonal persistence, may have NaN)
    b2_3h: np.ndarray      # (N,) float32 rolling 3h mean ending at t
    b2_24h: np.ndarray     # (N,) float32 rolling 24h mean ending at t
    meta: pd.DataFrame     # location_id, station_name, t_hour, target_hour, pm25_source_t, pm25_source_next


@dataclass
class PreparedDataset:
    """Complete train/valid/test splits plus scaler and audit metadata."""

    train: SplitData
    valid: SplitData
    test: SplitData
    feature_names: list[str]
    station_ids: list[int]
    scaler: StandardScaler
    audit: dict


def _resolve_columns(
    df: pd.DataFrame,
    include_exogenous: bool,
    window_mode: str,
    feature_set: str | None = None,
) -> list[str]:
    """Select sequence features present in df without future leakage."""
    cols = ["pm25_seq"]
    if window_mode == "causal_ffill":
        cols.append("pm25_observed")
    selected_set = feature_set or ("all" if include_exogenous else "pm_only")
    if selected_set not in FEATURE_SET_COLUMNS:
        raise ValueError(f"Unsupported feature_set: {selected_set!r}; choose from {sorted(FEATURE_SET_COLUMNS)}")
    cols.extend(c for c in FEATURE_SET_COLUMNS[selected_set] if c in df.columns)
    return cols


def _build_station_windows(
    g: pd.DataFrame,
    feature_cols: list[str],
    seq_len: int,
    station_idx_val: int,
    station_name: str,
    window_mode: str,
    max_ffill_gap: int,
    train_end: pd.Timestamp,
    valid_end: pd.Timestamp,
) -> dict[str, dict]:
    """Build contiguous causal windows [t-seq_len+1..t] -> target at t+1 for one station."""
    g = g.sort_values("hour").copy()
    # Ensure regular hourly grid per station before computing shifts/windows.
    full_idx = pd.date_range(g["hour"].min(), g["hour"].max(), freq="h", tz=g["hour"].dt.tz)
    if len(full_idx) != len(g):
        g = g.set_index("hour").reindex(full_idx).rename_axis("hour").reset_index()
        g["location_id"] = g["location_id"].ffill().bfill().astype(int)

    pm_target = g["pm25_clean"].to_numpy(dtype=np.float32)
    pm_input = g["pm25_input_clean"].to_numpy(dtype=np.float32)
    input_observed_mask = ~np.isnan(pm_input)

    if window_mode == "strict":
        pm_input_seq = pm_input
        g["pm25_seq"] = pm_input_seq
    elif window_mode == "causal_ffill":
        # Strictly causal forward fill (past only) bounded by max_ffill_gap.
        pm_input_seq = pd.Series(pm_input).ffill(limit=max_ffill_gap).to_numpy(dtype=np.float32)
        g["pm25_seq"] = pm_input_seq
        g["pm25_observed"] = input_observed_mask.astype(np.float32)
    else:
        raise ValueError(f"Unsupported window_mode: {window_mode}")

    # Baselines use only the selected input signal available by t.
    pm_series = pd.Series(pm_input_seq)
    b1_arr = pm_series.shift(23).to_numpy(dtype=np.float32)
    b2_3h_arr = pm_series.rolling(3, min_periods=1).mean().to_numpy(dtype=np.float32)
    b2_24h_arr = pm_series.rolling(24, min_periods=1).mean().to_numpy(dtype=np.float32)

    feat_mat = g[feature_cols].to_numpy(dtype=np.float32)
    hours = pd.DatetimeIndex(g["hour"])
    target_source_arr = g["pm25_source_clean"].to_numpy()
    input_source_arr = g["pm25_input_source_clean"].to_numpy()
    lid = int(g["location_id"].iloc[0])

    # Pre-compute rolling validity of input windows [t-seq_len+1 .. t].
    row_valid = ~np.isnan(feat_mat).any(axis=1)
    win_valid = pd.Series(row_valid).rolling(seq_len).sum().to_numpy() == seq_len

    buckets: dict[str, list] = {
        sp: {"X": [], "st": [], "y": [], "b0": [], "b1": [], "b2_3h": [], "b2_24h": [], "meta": []}
        for sp in ("train", "valid", "test")
    }

    n = len(g)
    for t in range(seq_len - 1, n - 1):
        if np.isnan(pm_target[t + 1]) or np.isnan(pm_input_seq[t]):
            continue
        if not win_valid[t]:
            continue

        # Verify exact 1-hour step between t and t+1.
        target_hour = hours[t + 1]
        t_hour = hours[t]
        if (target_hour - t_hour) != pd.Timedelta(hours=1):
            continue

        if target_hour <= train_end:
            split_name = "train"
        elif target_hour <= valid_end:
            split_name = "valid"
        else:
            split_name = "test"

        b = buckets[split_name]
        b["X"].append(feat_mat[t - seq_len + 1 : t + 1])
        b["st"].append(station_idx_val)
        b["y"].append(pm_target[t + 1])
        b["b0"].append(pm_input_seq[t])
        b["b1"].append(b1_arr[t])
        b["b2_3h"].append(b2_3h_arr[t])
        b["b2_24h"].append(b2_24h_arr[t])
        b["meta"].append(
            {
                "location_id": lid,
                "station_name": station_name,
                "t_hour": t_hour,
                "target_hour": target_hour,
                "pm25_source_t": target_source_arr[t],
                "pm25_source_next": target_source_arr[t + 1],
                "pm25_input_source_t": input_source_arr[t],
                "pm25_input_observed_t": bool(input_observed_mask[t]),
            }
        )

    return buckets


def _concat_buckets(
    all_station_buckets: list[dict[str, dict]],
    split_name: str,
    n_features: int,
    seq_len: int,
) -> dict:
    """Concatenate per-station sample lists for one split."""
    X_list, st_list, y_list, b0_list, b1_list, b2_3_list, b2_24_list, meta_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for sb in all_station_buckets:
        b = sb[split_name]
        if not b["X"]:
            continue
        X_list.append(np.stack(b["X"], axis=0))
        st_list.append(np.asarray(b["st"], dtype=np.int64))
        y_list.append(np.asarray(b["y"], dtype=np.float32))
        b0_list.append(np.asarray(b["b0"], dtype=np.float32))
        b1_list.append(np.asarray(b["b1"], dtype=np.float32))
        b2_3_list.append(np.asarray(b["b2_3h"], dtype=np.float32))
        b2_24_list.append(np.asarray(b["b2_24h"], dtype=np.float32))
        meta_rows.extend(b["meta"])

    if not X_list:
        return {
            "X": np.empty((0, seq_len, n_features), dtype=np.float32),
            "st": np.empty((0,), dtype=np.int64),
            "y": np.empty((0,), dtype=np.float32),
            "b0": np.empty((0,), dtype=np.float32),
            "b1": np.empty((0,), dtype=np.float32),
            "b2_3h": np.empty((0,), dtype=np.float32),
            "b2_24h": np.empty((0,), dtype=np.float32),
            "meta": pd.DataFrame(
                columns=[
                    "location_id",
                    "station_name",
                    "t_hour",
                    "target_hour",
                    "pm25_source_t",
                    "pm25_source_next",
                    "pm25_input_source_t",
                    "pm25_input_observed_t",
                ]
            ),
        }

    return {
        "X": np.concatenate(X_list, axis=0).astype(np.float32),
        "st": np.concatenate(st_list, axis=0),
        "y": np.concatenate(y_list, axis=0),
        "b0": np.concatenate(b0_list, axis=0),
        "b1": np.concatenate(b1_list, axis=0),
        "b2_3h": np.concatenate(b2_3_list, axis=0),
        "b2_24h": np.concatenate(b2_24_list, axis=0),
        "meta": pd.DataFrame(meta_rows),
    }


def _scale_splits(
    raw_splits: dict[str, dict],
    feature_names: list[str],
) -> tuple[StandardScaler, dict[str, SplitData]]:
    """Fit StandardScaler ONLY on train sequences and transform train/valid/test."""
    X_train = raw_splits["train"]["X"]
    if len(X_train) == 0:
        raise ValueError("Train split has 0 valid sequence windows.")

    n_feat = X_train.shape[2]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, n_feat))

    scaled: dict[str, SplitData] = {}
    for name, raw in raw_splits.items():
        X_raw = raw["X"]
        if len(X_raw) > 0:
            X_sc = scaler.transform(X_raw.reshape(-1, n_feat)).reshape(X_raw.shape).astype(np.float32)
        else:
            X_sc = X_raw
        scaled[name] = SplitData(
            X=X_sc,
            station_idx=raw["st"],
            y=raw["y"],
            b0=raw["b0"],
            b1=raw["b1"],
            b2_3h=raw["b2_3h"],
            b2_24h=raw["b2_24h"],
            meta=raw["meta"].reset_index(drop=True),
        )
    return scaler, scaled


def run_leakage_checks(
    prepared: PreparedDataset,
    train_end: pd.Timestamp,
    valid_end: pd.Timestamp,
) -> list[str]:
    """Verify temporal boundaries, target cleanliness, and non-leakage invariants."""
    checks: list[str] = []

    assert "cams_pm10" not in prepared.feature_names, "cams_pm10 must be excluded (|corr| > 0.95)"
    assert not any("next" in f for f in prepared.feature_names), "Future column detected in features!"
    checks.append("Feature list contains zero future columns and excludes cams_pm10.")

    tr_m = prepared.train.meta
    va_m = prepared.valid.meta
    te_m = prepared.test.meta

    if len(tr_m) > 0:
        assert (tr_m["target_hour"] <= train_end).all()
    if len(va_m) > 0:
        assert ((va_m["target_hour"] > train_end) & (va_m["target_hour"] <= valid_end)).all()
    if len(te_m) > 0:
        assert (te_m["target_hour"] > valid_end).all()
    if len(tr_m) > 0 and len(va_m) > 0:
        assert tr_m["target_hour"].max() < va_m["target_hour"].min()
    if len(va_m) > 0 and len(te_m) > 0:
        assert va_m["target_hour"].max() < te_m["target_hour"].min()
    checks.append("Strict temporal ordering across populated splits (train < valid < test where present) verified.")

    for sp_name, sp in (("train", prepared.train), ("valid", prepared.valid), ("test", prepared.test)):
        if len(sp.y) == 0:
            continue
        assert np.isfinite(sp.X).all(), f"Non-finite values in {sp_name}.X"
        assert np.isfinite(sp.y).all() and (sp.y >= 0).all(), f"Invalid target in {sp_name}.y"
        assert np.isfinite(sp.b0).all() and (sp.b0 >= 0).all(), f"Invalid b0 in {sp_name}.b0"
        assert (sp.meta["target_hour"] - sp.meta["t_hour"] == pd.Timedelta(hours=1)).all()
    checks.append("All splits have finite features, non-negative targets, and exact 1h horizon.")

    return checks


def load_sequence_dataset(
    dataset_mode: str = "openaq",
    seq_len: int = 24,
    include_exogenous: bool = True,
    include_nontrain_stations: bool = False,
    window_mode: str = "strict",
    max_ffill_gap: int = 2,
    train_end: str = DEFAULT_TRAIN_END,
    valid_end: str = DEFAULT_VALID_END,
    clip_train_upper_quantile: float | None = None,
    data_dir: Path | str = Path("data/interim"),
    split_dir: Path | str | None = None,
    feature_set: str | None = None,
    pm25_input_source: str = "auto",
    include_test_split: bool = True,
) -> PreparedDataset:
    """Load parquet, build causal windows, and scale using train only."""
    data_dir = Path(data_dir)
    if pm25_input_source not in {"auto", "mixed", "openaq"}:
        raise ValueError("pm25_input_source must be 'auto', 'mixed', or 'openaq'.")
    split_summary: dict = {}

    if split_dir is not None:
        if dataset_mode != "mixed_six":
            raise ValueError("Pre-split input is supported only with dataset_mode='mixed_six'.")
        split_dir = Path(split_dir)
        summary_path = split_dir / "split_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Split summary not found: {summary_path}")
        split_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        cut_points = split_summary.get("cut_points", {})
        if "train_end" not in cut_points or "valid_end" not in cut_points:
            raise ValueError(f"Split summary is missing temporal cut points: {summary_path}")
        train_end_ts = pd.Timestamp(cut_points["train_end"])
        valid_end_ts = pd.Timestamp(cut_points["valid_end"])

        split_frames = []
        split_names = ("train", "valid") if not include_test_split else ("train", "valid", "test")
        for split_name in split_names:
            split_path = split_dir / f"{split_name}.parquet"
            if not split_path.is_file():
                raise FileNotFoundError(f"Required {split_name} split not found: {split_path}")
            split_frame = pd.read_parquet(split_path)
            required = {"hour", "location_id", "pm25_train", "pm25_source"}
            missing = required.difference(split_frame.columns)
            if missing:
                raise ValueError(f"{split_path} is missing required columns: {sorted(missing)}")
            split_frame["_provided_split"] = split_name
            split_frames.append(split_frame)

        df = pd.concat(split_frames, ignore_index=True)
        df["pm25_raw_target"] = df["pm25_train"].astype(np.float32)
        df["pm25_source_clean"] = df["pm25_source"].astype(str)
        path = split_dir
    elif dataset_mode == "openaq":
        train_end_ts = pd.Timestamp(train_end)
        valid_end_ts = pd.Timestamp(valid_end)
        path = data_dir / "hourly_hanoi.parquet"
        df = pd.read_parquet(path)
        if not include_nontrain_stations and "in_train" in df.columns:
            df = df[df["in_train"]].copy()
        df["pm25_raw_target"] = df["pm25"].astype(np.float32)
        df["pm25_source_clean"] = np.where(df["pm25"].notna(), "openaq", "missing")
    elif dataset_mode == "mixed_six":
        train_end_ts = pd.Timestamp(train_end)
        valid_end_ts = pd.Timestamp(valid_end)
        path = data_dir / "hourly_train_six.parquet"
        df = pd.read_parquet(path)
        df["pm25_raw_target"] = df["pm25_train"].astype(np.float32)
        df["pm25_source_clean"] = df["pm25_source"].astype(str)
    else:
        raise ValueError(f"Unsupported dataset_mode: {dataset_mode} (use 'openaq' or 'mixed_six')")

    resolved_input_source = pm25_input_source
    if resolved_input_source == "auto":
        resolved_input_source = "openaq" if dataset_mode == "openaq" else "mixed"
    if resolved_input_source == "openaq":
        source_column = "pm25_openaq"
        if dataset_mode == "openaq" and source_column not in df.columns:
            source_column = "pm25"
        if source_column not in df.columns:
            raise ValueError(f"OpenAQ PM2.5 input is unavailable in {path} (expected pm25_openaq or pm25).")
        df["pm25_raw_input"] = df[source_column].astype(np.float32)
        df["pm25_input_source_clean"] = np.where(df["pm25_raw_input"].notna(), "openaq", "missing")
    else:
        df["pm25_raw_input"] = df["pm25_raw_target"]
        df["pm25_input_source_clean"] = df["pm25_source_clean"]

    df["hour"] = pd.to_datetime(df["hour"])
    if df["hour"].dt.tz is None:
        df["hour"] = df["hour"].dt.tz_localize(TZ_NAME)
    else:
        df["hour"] = df["hour"].dt.tz_convert(TZ_NAME)
    if df.duplicated(["location_id", "hour"]).any():
        raise ValueError(f"Duplicate station-hour rows found in {path}")
    if "_provided_split" in df.columns:
        split_mismatch = (
            ((df["_provided_split"] == "train") & (df["hour"] > train_end_ts))
            | ((df["_provided_split"] == "valid") & ((df["hour"] <= train_end_ts) | (df["hour"] > valid_end_ts)))
            | ((df["_provided_split"] == "test") & (df["hour"] <= valid_end_ts))
        )
        if split_mismatch.any():
            raise ValueError(f"Rows in {path} do not match split_summary.json cut points.")
        df = df.drop(columns="_provided_split")
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)

    # Clean known negative sentinel values (e.g., -9999.0 at Luu Quang Vu).
    neg_count = int((df["pm25_raw_target"] < 0).sum())
    input_neg_count = int((df["pm25_raw_input"] < 0).sum())
    df["pm25_clean"] = df["pm25_raw_target"].where(df["pm25_raw_target"] >= 0, np.nan)
    df["pm25_input_clean"] = df["pm25_raw_input"].where(df["pm25_raw_input"] >= 0, np.nan)

    # Optional winsorization fit ONLY on train period (applied to clean values before windowing).
    clip_threshold = None
    if clip_train_upper_quantile is not None:
        train_vals = df.loc[df["hour"] <= train_end_ts, "pm25_clean"].dropna()
        clip_threshold = float(train_vals.quantile(clip_train_upper_quantile))
        df["pm25_clean"] = df["pm25_clean"].clip(upper=clip_threshold)

    resolved_feature_set = feature_set or ("all" if include_exogenous else "pm_only")
    feature_names = _resolve_columns(
        df,
        include_exogenous=include_exogenous,
        window_mode=window_mode,
        feature_set=resolved_feature_set,
    )
    model_input_columns = [
        column for column in feature_names if column in df.columns and column not in {"pm25_seq", "pm25_observed"}
    ]
    df[model_input_columns] = df[model_input_columns].replace([np.inf, -np.inf], np.nan)
    sentinel_mask = df[model_input_columns] <= -900
    feature_sentinels_cleaned = {
        column: int(count)
        for column, count in sentinel_mask.sum().items()
        if count
    }
    df[model_input_columns] = df[model_input_columns].mask(sentinel_mask)
    station_ids = sorted(int(x) for x in df["location_id"].unique())
    st_map = {lid: idx for idx, lid in enumerate(station_ids)}

    all_station_buckets = []
    for lid in station_ids:
        g = df[df["location_id"] == lid]
        sb = _build_station_windows(
            g=g,
            feature_cols=feature_names,
            seq_len=seq_len,
            station_idx_val=st_map[lid],
            station_name=STATION_NAMES.get(lid, str(lid)),
            window_mode=window_mode,
            max_ffill_gap=max_ffill_gap,
            train_end=train_end_ts,
            valid_end=valid_end_ts,
        )
        all_station_buckets.append(sb)

    raw_splits = {
        sp: _concat_buckets(all_station_buckets, sp, n_features=len(feature_names), seq_len=seq_len)
        for sp in ("train", "valid", "test")
    }
    scaler, scaled_splits = _scale_splits(raw_splits, feature_names)

    # Summarize label sources per split (critical when using mixed_six).
    source_summary = {}
    for sp_name, sp_data in scaled_splits.items():
        if len(sp_data.meta) > 0:
            source_summary[sp_name] = {
                "n_samples": int(len(sp_data.y)),
                "pm25_source_t": sp_data.meta["pm25_source_t"].value_counts().to_dict(),
                "pm25_source_next": sp_data.meta["pm25_source_next"].value_counts().to_dict(),
                "pm25_input_source_t": sp_data.meta["pm25_input_source_t"].value_counts().to_dict(),
                "pm25_input_observed_t": sp_data.meta["pm25_input_observed_t"].value_counts().to_dict(),
            }
        else:
            source_summary[sp_name] = {
                "n_samples": 0,
                "pm25_source_t": {},
                "pm25_source_next": {},
                "pm25_input_source_t": {},
                "pm25_input_observed_t": {},
            }

    audit = {
        "source_file": str(path).replace("\\", "/"),
        "provided_split_files": (
            [str(Path(split_dir) / f"{name}.parquet").replace("\\", "/") for name in split_names]
            if split_dir is not None
            else None
        ),
        "split_summary_cut_points": split_summary.get("cut_points") or None,
        "dataset_mode": dataset_mode,
        "pm25_input_source": resolved_input_source,
        "seq_len": seq_len,
        "window_mode": window_mode,
        "max_ffill_gap": max_ffill_gap if window_mode == "causal_ffill" else 0,
        "feature_set": resolved_feature_set,
        "include_exogenous": include_exogenous,
        "include_nontrain_stations": include_nontrain_stations,
        "station_ids": station_ids,
        "station_names": [STATION_NAMES.get(lid, str(lid)) for lid in station_ids],
        "negative_values_cleaned": neg_count,
        "negative_input_values_cleaned": input_neg_count,
        "feature_sentinels_cleaned": feature_sentinels_cleaned,
        "clip_train_upper_quantile": clip_train_upper_quantile,
        "clip_threshold": clip_threshold,
        "train_end": str(train_end_ts),
        "valid_end": str(valid_end_ts),
        "splits": source_summary,
    }

    prepared = PreparedDataset(
        train=scaled_splits["train"],
        valid=scaled_splits["valid"],
        test=scaled_splits["test"],
        feature_names=feature_names,
        station_ids=station_ids,
        scaler=scaler,
        audit=audit,
    )
    audit["leakage_checks"] = run_leakage_checks(prepared, train_end_ts, valid_end_ts)
    return prepared
