"""
Unified evaluation helpers: MAE, RMSE, R2, Bias, P90, MAE>=50, Skill vs B0 across
4 transparent evaluation masks (openaq_strict, openaq_main3, openaq_t, all_mixed),
plus station / hour / season breakdowns.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .common_data import PURE_OPENAQ_STATIONS


def get_eval_masks(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Return boolean masks for the 4 evaluation tiers."""
    oaq_t = (df["pm25_source"] == "openaq").to_numpy()
    oaq_next = (df["next_source"] == "openaq").to_numpy()
    oaq_strict = oaq_t & oaq_next
    main3 = df["location_id"].isin(PURE_OPENAQ_STATIONS).to_numpy()
    return {
        "openaq_strict": oaq_strict,             # Primary official: 6 stations, t and t+1 both OpenAQ
        "openaq_main3": oaq_strict & main3,      # Cross-check: 3 high-coverage OpenAQ stations in train
        "openaq_unseen": oaq_strict & (~main3),  # Zero-shot: unseen sparse stations (Minh Khai, Luu Quang Vu)
        "openaq_t": oaq_t,                       # Doc literal: pm25_source == 'openaq' at t
        "all_mixed": np.ones(len(df), dtype=bool),  # Secondary ablation: all 6 stations
    }


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    b0_mae: Optional[float] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = (~np.isnan(y_true)) & (~np.isnan(y_pred))
    yt, yp = y_true[valid], y_pred[valid]
    if len(yt) == 0:
        return {
            "n": 0,
            "mae": np.nan,
            "rmse": np.nan,
            "r2": np.nan,
            "bias": np.nan,
            "p90_abs_err": np.nan,
            "mae_high50": np.nan,
            "skill_vs_b0": np.nan,
        }

    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    p90 = float(np.percentile(abs_err, 90))
    high_m = yt >= 50.0
    mae_high50 = float(np.mean(abs_err[high_m])) if high_m.any() else np.nan
    denom = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / denom) if denom > 0 else np.nan
    skill = float(1.0 - mae / b0_mae) if (b0_mae is not None and b0_mae > 0) else np.nan
    return {
        "n": int(len(yt)),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "bias": bias,
        "p90_abs_err": p90,
        "mae_high50": mae_high50,
        "skill_vs_b0": skill,
    }


def evaluate_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
    split_name: str = "test",
    notes: str = "",
) -> pd.DataFrame:
    """Evaluate predictions across all 4 masks with exact B0 skill comparison."""
    y_true = df["target_next"].to_numpy(dtype=float)
    y_b0 = df["pm25_now"].to_numpy(dtype=float)
    masks = get_eval_masks(df)

    rows = []
    for mask_name, m in masks.items():
        b0_m = regression_metrics(y_true[m], y_b0[m])
        res = regression_metrics(y_true[m], np.asarray(y_pred, dtype=float)[m], b0_mae=b0_m["mae"])
        rows.append(
            {
                "split": split_name,
                "subset": mask_name,
                "model": model_name,
                "n": res["n"],
                "mae": res["mae"],
                "rmse": res["rmse"],
                "r2": res["r2"],
                "bias": res["bias"],
                "p90_abs_err": res["p90_abs_err"],
                "mae_high50": res["mae_high50"],
                "b0_mae": b0_m["mae"],
                "skill_vs_b0": res["skill_vs_b0"],
                "notes": notes,
            }
        )
    return pd.DataFrame(rows)


def evaluate_by_station(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
    subset: str = "openaq_strict",
) -> pd.DataFrame:
    masks = get_eval_masks(df)
    m = masks[subset]
    sub = df.loc[m].copy()
    sub["_pred"] = np.asarray(y_pred, dtype=float)[m]

    rows = []
    for (lid, sname), g in sub.groupby(["location_id", "station_name"]):
        b0_m = regression_metrics(g["target_next"].to_numpy(), g["pm25_now"].to_numpy())
        res = regression_metrics(g["target_next"].to_numpy(), g["_pred"].to_numpy(), b0_mae=b0_m["mae"])
        rows.append(
            {
                "subset": subset,
                "model": model_name,
                "location_id": int(lid),
                "station_name": str(sname),
                "in_train": bool(g["in_train"].iloc[0]),
                "n": res["n"],
                "mae": res["mae"],
                "rmse": res["rmse"],
                "r2": res["r2"],
                "bias": res["bias"],
                "b0_mae": b0_m["mae"],
                "skill_vs_b0": res["skill_vs_b0"],
            }
        )
    return pd.DataFrame(rows)


def evaluate_by_group(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
    group_col: str,
    subset: str = "openaq_strict",
) -> pd.DataFrame:
    masks = get_eval_masks(df)
    m = masks[subset]
    sub = df.loc[m].copy()
    sub["_pred"] = np.asarray(y_pred, dtype=float)[m]

    rows = []
    for gval, g in sub.groupby(group_col):
        b0_m = regression_metrics(g["target_next"].to_numpy(), g["pm25_now"].to_numpy())
        res = regression_metrics(g["target_next"].to_numpy(), g["_pred"].to_numpy(), b0_mae=b0_m["mae"])
        rows.append(
            {
                "subset": subset,
                "model": model_name,
                group_col: gval,
                "n": res["n"],
                "mae": res["mae"],
                "rmse": res["rmse"],
                "bias": res["bias"],
                "b0_mae": b0_m["mae"],
                "skill_vs_b0": res["skill_vs_b0"],
            }
        )
    return pd.DataFrame(rows)


def make_source_weights(df: pd.DataFrame, owm_weight: float = 0.25, cams_weight: float = 0.10) -> np.ndarray:
    """
    Assign sample weights prioritizing genuine OpenAQ sensor transitions.
    OpenAQ -> OpenAQ = 1.0; source-switch transitions = 0.10; OWM = owm_weight; CAMS = cams_weight.
    """
    src = df["pm25_source"].to_numpy()
    nxt = df["next_source"].to_numpy()
    w = np.full(len(df), owm_weight, dtype=float)
    w[(src == "cams_openmeteo") | (nxt == "cams_openmeteo")] = cams_weight
    w[(src == "openaq") & (nxt == "openaq")] = 1.0
    w[((src == "openaq") & (nxt == "openweather")) | ((src == "openweather") & (nxt == "openaq"))] = 0.10
    return w
