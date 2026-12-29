"""Load splits_v2 and build rolling OpenAQ-strict evaluation frames."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_DIR = ROOT / "data" / "interim" / "splits_v2"
COVARIATES = (
    "wind_speed_10m",
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "precipitation",
    "boundary_layer_height",
    "cams_pm25",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
)


def load_splits(split_dir: Path | str = DEFAULT_SPLIT_DIR) -> dict[str, pd.DataFrame]:
    split_dir = Path(split_dir)
    frames = {}
    for name in ("train", "valid", "test"):
        path = split_dir / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(
                f"missing {path}; run scripts/rebuild_splits.py first"
            )
        frame = pd.read_parquet(path)
        frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
        frames[name] = frame.sort_values(["location_id", "hour"]).reset_index(drop=True)
    return frames


def openaq_mask(frame: pd.DataFrame) -> pd.Series:
    next_source = frame["pm25_next_source"] if "pm25_next_source" in frame.columns else pd.Series("openaq", index=frame.index)
    return (
        (frame["pm25_source"] == "openaq")
        & (next_source == "openaq")
        & frame["pm25_train"].notna()
        & (frame["pm25_train"] >= 0)
        & frame["pm25_next"].notna()
        & (frame["pm25_next"] >= 0)
    )


def combined_history(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    history = pd.concat([frames["train"], frames["valid"], frames["test"]], ignore_index=True)
    return history.sort_values(["location_id", "hour"]).reset_index(drop=True)


def evaluation_rows(
    frames: dict[str, pd.DataFrame],
    split: str = "test",
    max_rows: int | None = None,
    stations: Iterable[int] | None = None,
) -> pd.DataFrame:
    target = frames[split]
    mask = openaq_mask(target)
    rows = target.loc[mask].copy()
    if stations is not None:
        rows = rows[rows["location_id"].isin(list(stations))]
    rows = rows.sort_values(["hour", "location_id"]).reset_index(drop=True)
    if max_rows is not None:
        rows = rows.head(int(max_rows)).copy()
    return rows


def metrics(y_true: np.ndarray, y_pred: np.ndarray, b0: np.ndarray | None = None) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[valid]
    y_pred = y_pred[valid]
    mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else float("nan")
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if len(y_true) else float("nan")
    out = {"n": int(len(y_true)), "mae": mae, "rmse": rmse}
    if b0 is not None:
        b0 = np.asarray(b0, dtype=float)[valid]
        mae_b0 = float(np.mean(np.abs(y_true - b0))) if len(y_true) else float("nan")
        out["mae_b0"] = mae_b0
        out["skill_vs_b0"] = float(1.0 - mae / mae_b0) if mae_b0 and np.isfinite(mae_b0) else float("nan")
    return out
