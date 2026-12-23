"""
Final evaluation on splits_v2, principled valid-only ensemble weight optimization
(convex L1 minimization, Bates-Granger analytical MSE weight, daily block-bootstrap CI),
comprehensive head-to-head XGBoost vs CatBoost benchmark, edge-case diagnostics,
native TreeSHAP plots, and 9 publication-ready figures.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import catboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy import optimize

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, TRAINED_STATION_NAMES, load_and_prepare_data
from eval_utils import (
    evaluate_by_group,
    evaluate_by_station,
    evaluate_predictions,
    get_eval_masks,
    regression_metrics,
)

TRAINED_CAT_DTYPE = pd.CategoricalDtype(categories=TRAINED_STATION_NAMES, ordered=False)


def _prep_xgb_input(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df[features].copy()
    if "station_name" in out.columns:
        s = out["station_name"].astype("string")
        out["station_name"] = s.where(s.isin(TRAINED_STATION_NAMES)).astype(TRAINED_CAT_DTYPE)
    return out

plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["axes.unicode_minus"] = False


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _optimize_convex_l1_weight(y_true: np.ndarray, p_xgb: np.ndarray, p_cat: np.ndarray) -> float:
    """Minimize MAE(w * p_xgb + (1 - w) * p_cat, y_true) over w in [0, 1]."""
    grid = np.linspace(0.0, 1.0, 1001)
    grid_maes = np.array([np.mean(np.abs(w * p_xgb + (1.0 - w) * p_cat - y_true)) for w in grid])
    w_grid = float(grid[int(np.argmin(grid_maes))])

    res = optimize.minimize_scalar(
        lambda w: float(np.mean(np.abs(w * p_xgb + (1.0 - w) * p_cat - y_true))),
        bounds=(max(0.0, w_grid - 0.05), min(1.0, w_grid + 0.05)),
        method="bounded",
        options={"xatol": 1e-5},
    )
    w_opt = float(res.x)
    mae_opt = float(res.fun)
    if float(grid_maes.min()) < mae_opt:
        w_opt = w_grid
    return round(w_opt, 4)


def _bates_granger_weight(y_true: np.ndarray, p_xgb: np.ndarray, p_cat: np.ndarray) -> Tuple[float, Dict]:
    """Analytical variance-minimizing convex weight of Bates & Granger (1969)."""
    e_xgb = p_xgb - y_true
    e_cat = p_cat - y_true
    cov_mat = np.cov(e_xgb, e_cat, ddof=1)
    var_x, var_c, cov_xc = float(cov_mat[0, 0]), float(cov_mat[1, 1]), float(cov_mat[0, 1])
    corr = float(np.corrcoef(e_xgb, e_cat)[0, 1])
    denom = var_x + var_c - 2.0 * cov_xc
    w_raw = ((var_c - cov_xc) / denom) if denom > 1e-12 else 0.5
    w_mse = float(np.clip(w_raw, 0.0, 1.0))
    stats = {
        "bias_xgb": float(np.mean(e_xgb)),
        "bias_cat": float(np.mean(e_cat)),
        "std_xgb": float(np.sqrt(var_x)),
        "std_cat": float(np.sqrt(var_c)),
        "cov_xgb_cat": cov_xc,
        "residual_corr": corr,
        "w_mse_unclipped": float(w_raw),
        "w_mse_clipped": round(w_mse, 4),
    }
    return round(w_mse, 4), stats


def _daily_bootstrap_ensemble(
    valid_df_sub: pd.DataFrame,
    y_true: np.ndarray,
    p_xgb: np.ndarray,
    p_cat: np.ndarray,
    w_locked: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict:
    """1,000-iteration daily block bootstrap on Valid (openaq_strict) for ensemble stability & CIs."""
    days = valid_df_sub["hour"].dt.date.to_numpy()
    unique_days = np.unique(days)
    day_indices = [np.where(days == d)[0] for d in unique_days]
    n_days = len(unique_days)

    rng = np.random.default_rng(seed)
    w_boots = np.empty(n_boot, dtype=float)
    imp_vs_cat = np.empty(n_boot, dtype=float)
    imp_vs_xgb = np.empty(n_boot, dtype=float)
    imp_vs_eq = np.empty(n_boot, dtype=float)
    diff_xgb_cat = np.empty(n_boot, dtype=float)

    grid = np.linspace(0.0, 1.0, 201)
    ae_xgb = np.abs(p_xgb - y_true)
    ae_cat = np.abs(p_cat - y_true)
    ae_eq = np.abs(0.5 * p_xgb + 0.5 * p_cat - y_true)
    ae_lock = np.abs(w_locked * p_xgb + (1.0 - w_locked) * p_cat - y_true)

    for b in range(n_boot):
        chosen = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([day_indices[i] for i in chosen])

        yb, pxb, pcb = y_true[idx], p_xgb[idx], p_cat[idx]
        maes = [np.mean(np.abs(w * pxb + (1.0 - w) * pcb - yb)) for w in grid]
        w_boots[b] = grid[int(np.argmin(maes))]

        imp_vs_cat[b] = float(np.mean(ae_cat[idx] - ae_lock[idx]))
        imp_vs_xgb[b] = float(np.mean(ae_xgb[idx] - ae_lock[idx]))
        imp_vs_eq[b] = float(np.mean(ae_eq[idx] - ae_lock[idx]))
        diff_xgb_cat[b] = float(np.mean(ae_xgb[idx] - ae_cat[idx]))

    return {
        "n_valid_days": int(n_days),
        "n_boot": int(n_boot),
        "w_boot_mean": float(np.mean(w_boots)),
        "w_boot_std": float(np.std(w_boots)),
        "w_ci95_low": float(np.percentile(w_boots, 2.5)),
        "w_ci95_high": float(np.percentile(w_boots, 97.5)),
        "mae_gain_over_cat_ci95": [float(np.percentile(imp_vs_cat, 2.5)), float(np.percentile(imp_vs_cat, 97.5))],
        "mae_gain_over_xgb_ci95": [float(np.percentile(imp_vs_xgb, 2.5)), float(np.percentile(imp_vs_xgb, 97.5))],
        "mae_gain_over_50_50_ci95": [float(np.percentile(imp_vs_eq, 2.5)), float(np.percentile(imp_vs_eq, 97.5))],
        "xgb_minus_cat_mae_ci95": [float(np.percentile(diff_xgb_cat, 2.5)), float(np.percentile(diff_xgb_cat, 97.5))],
    }


def _analyze_ensemble(
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preds_valid: pd.DataFrame,
    preds_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    va_masks = get_eval_masks(valid_df)
    te_masks = get_eval_masks(test_df)

    # Fit weights strictly on 3-station clean Valid (openaq_main3, n=4,276)
    va_m3 = va_masks["openaq_main3"]
    va_strict = va_masks["openaq_strict"]
    te_strict = te_masks["openaq_strict"]
    te_m3 = te_masks["openaq_main3"]
    te_un = te_masks["openaq_unseen"]

    y_va_m3 = valid_df.loc[va_m3, "target_next"].to_numpy(dtype=float)
    y_va_st = valid_df.loc[va_strict, "target_next"].to_numpy(dtype=float)
    y_te_st = test_df.loc[te_strict, "target_next"].to_numpy(dtype=float)
    y_te_m3 = test_df.loc[te_m3, "target_next"].to_numpy(dtype=float)
    y_te_un = test_df.loc[te_un, "target_next"].to_numpy(dtype=float)

    rows = []
    details = {}

    for ver in ["V2", "V3"]:
        xgb_col = f"XGBoost_{ver}"
        cat_col = f"CatBoost_{ver}"

        px_va_m3 = preds_valid.loc[va_m3, xgb_col].to_numpy(dtype=float)
        pc_va_m3 = preds_valid.loc[va_m3, cat_col].to_numpy(dtype=float)
        px_va_st = preds_valid.loc[va_strict, xgb_col].to_numpy(dtype=float)
        pc_va_st = preds_valid.loc[va_strict, cat_col].to_numpy(dtype=float)

        px_te_st = preds_test.loc[te_strict, xgb_col].to_numpy(dtype=float)
        pc_te_st = preds_test.loc[te_strict, cat_col].to_numpy(dtype=float)
        px_te_m3 = preds_test.loc[te_m3, xgb_col].to_numpy(dtype=float)
        pc_te_m3 = preds_test.loc[te_m3, cat_col].to_numpy(dtype=float)
        px_te_un = preds_test.loc[te_un, xgb_col].to_numpy(dtype=float)
        pc_te_un = preds_test.loc[te_un, cat_col].to_numpy(dtype=float)

        w_l1 = _optimize_convex_l1_weight(y_va_m3, px_va_m3, pc_va_m3)
        w_mse, resid_stats = _bates_granger_weight(y_va_m3, px_va_m3, pc_va_m3)
        boot = _daily_bootstrap_ensemble(valid_df.loc[va_m3], y_va_m3, px_va_m3, pc_va_m3, w_l1, n_boot=1000, seed=42)

        candidates = [
            ("Pure CatBoost (w=0.000)", 0.0),
            ("Equal 50/50 (w=0.500)", 0.5),
            (f"Bates-Granger MSE (w={w_mse:.4f})", w_mse),
            (f"Convex L1 Optimal (w={w_l1:.4f}) [Locked]", w_l1),
            ("Pure XGBoost (w=1.000)", 1.0),
        ]
        for label, w in candidates:
            mv_m3 = regression_metrics(y_va_m3, w * px_va_m3 + (1.0 - w) * pc_va_m3)
            mv_st = regression_metrics(y_va_st, w * px_va_st + (1.0 - w) * pc_va_st)
            mt_st = regression_metrics(y_te_st, w * px_te_st + (1.0 - w) * pc_te_st)
            mt_m3 = regression_metrics(y_te_m3, w * px_te_m3 + (1.0 - w) * pc_te_m3)
            mt_un = regression_metrics(y_te_un, w * px_te_un + (1.0 - w) * pc_te_un)
            rows.append(
                {
                    "version": ver,
                    "scheme": label,
                    "w_xgb": round(float(w), 4),
                    "w_cat": round(float(1.0 - w), 4),
                    "valid_main3_mae": mv_m3["mae"],
                    "valid_main3_rmse": mv_m3["rmse"],
                    "valid_openaq_mae": mv_st["mae"],
                    "test_openaq_mae_ref": mt_st["mae"],
                    "test_openaq_rmse_ref": mt_st["rmse"],
                    "test_main3_mae_ref": mt_m3["mae"],
                    "test_unseen_mae_ref": mt_un["mae"],
                }
            )

        disagree = np.abs(px_te_st - pc_te_st)
        strong_m = disagree >= 4.0
        strong_stats = {}
        if strong_m.any():
            p_ens_s = w_l1 * px_te_st[strong_m] + (1.0 - w_l1) * pc_te_st[strong_m]
            strong_stats = {
                "n_disagree_ge4": int(strong_m.sum()),
                "xgb_mae": float(np.mean(np.abs(px_te_st[strong_m] - y_te_st[strong_m]))),
                "cat_mae": float(np.mean(np.abs(pc_te_st[strong_m] - y_te_st[strong_m]))),
                "ens_mae": float(np.mean(np.abs(p_ens_s - y_te_st[strong_m]))),
            }

        details[ver] = {
            "optimization_mask": "valid_openaq_main3",
            "w_l1_optimal": w_l1,
            "w_bates_granger_mse": w_mse,
            "residual_stats_valid": resid_stats,
            "bootstrap_valid": boot,
            "test_disagreement": {
                "mean_abs_diff": float(np.mean(disagree)),
                "p95_abs_diff": float(np.percentile(disagree, 95)),
                "pearson_pred_corr": float(np.corrcoef(px_te_st, pc_te_st)[0, 1]),
                **strong_stats,
            },
        }

    return pd.DataFrame(rows), details


def _benchmark_xgb_vs_cat(
    test_df: pd.DataFrame,
    xgb_meta: dict,
    cat_meta: dict,
    ofat_xgb: pd.DataFrame,
    ofat_cat: pd.DataFrame,
    abl_xgb: pd.DataFrame,
    abl_cat: pd.DataFrame,
    metrics_test: pd.DataFrame,
    preds_test: pd.DataFrame,
) -> Dict:
    """Measure structural tree counts/leaves, disk size, batch & 6-station inference latency."""
    x_info = xgb_meta["XGBoost_V3"]
    c_info = cat_meta["CatBoost_V3"]

    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(str(PROJECT_ROOT / x_info["model_path"]))
    x_feats = x_info["features"]

    cat_model = CatBoostRegressor()
    cat_model.load_model(str(PROJECT_ROOT / c_info["model_path"]))
    c_feats = c_info["features"]
    c_cats = c_info["cat_features"]

    # Tree & node inspection
    tdf = xgb_model.get_booster().trees_to_dataframe()
    xgb_n_trees = int(tdf["Tree"].nunique())
    xgb_n_leaves = int((tdf["Feature"] == "Leaf").sum())
    xgb_n_splits = int((tdf["Feature"] != "Leaf").sum())

    cat_n_trees = int(cat_model.tree_count_)
    cat_depth = int(c_info["params"]["depth"])
    cat_n_leaves = int(cat_n_trees * (2 ** cat_depth))
    cat_n_splits_global = int(cat_n_trees * cat_depth)

    # Disk footprint (MB)
    xgb_json_mb = (PROJECT_ROOT / "models" / "xgb_v3.json").stat().st_size / (1024 ** 2)
    xgb_ubj_path = PROJECT_ROOT / "models" / "xgb_v3.ubj"
    xgb_ubj_mb = (xgb_ubj_path.stat().st_size / (1024 ** 2)) if xgb_ubj_path.exists() else np.nan
    cat_cbm_mb = (PROJECT_ROOT / "models" / "cat_v3.cbm").stat().st_size / (1024 ** 2)

    # Prepare DataFrames once for end-to-end API timing & pure engine timing
    X_xgb_all = _prep_xgb_input(test_df, x_feats)
    X_xgb_6 = X_xgb_all.iloc[:6].copy()

    X_cat_all = test_df[c_feats].copy()
    if "station_name" in X_cat_all.columns:
        X_cat_all["station_name"] = X_cat_all["station_name"].astype(str)
    if "hour_of_day" in X_cat_all.columns:
        X_cat_all["hour_of_day"] = X_cat_all["hour_of_day"].astype(int)
    X_cat_6 = X_cat_all.iloc[:6].copy()

    # Pre-built engine containers (uncached prediction without DataFrame wrapper)
    X_xgb_num = X_xgb_all.copy()
    if "station_name" in X_xgb_num.columns:
        codes = X_xgb_num["station_name"].cat.codes.to_numpy(dtype=np.float32)
        codes[codes < 0] = np.nan
        X_xgb_num["station_name"] = codes
    arr_xgb_all = X_xgb_num.to_numpy(dtype=np.float32)
    arr_xgb_6 = arr_xgb_all[:6]
    pool_all = Pool(X_cat_all, cat_features=c_cats)
    pool_6 = Pool(X_cat_6, cat_features=c_cats)

    def _bench(fn, n_warm: int = 3, n_rep: int = 15) -> Tuple[float, float]:
        for _ in range(n_warm):
            fn()
        times = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times)), float(np.percentile(times, 75) - np.percentile(times, 25))

    xgb_booster = xgb_model.get_booster()
    xgb_batch_ms, xgb_batch_iqr = _bench(lambda: xgb_model.predict(X_xgb_all), 3, 15)
    cat_batch_ms, cat_batch_iqr = _bench(lambda: cat_model.predict(pool_all), 3, 15)
    cat_batch_df_ms, _ = _bench(lambda: cat_model.predict(X_cat_all), 3, 15)

    xgb_6_ms, xgb_6_iqr = _bench(lambda: xgb_model.predict(X_xgb_6), 5, 50)
    cat_6_ms, cat_6_iqr = _bench(lambda: cat_model.predict(pool_6), 5, 50)
    cat_6_df_ms, _ = _bench(lambda: cat_model.predict(X_cat_6), 5, 50)

    xgb_pure_batch_ms, _ = _bench(lambda: xgb_booster.inplace_predict(arr_xgb_all), 3, 15)
    xgb_pure_6_ms, _ = _bench(lambda: xgb_booster.inplace_predict(arr_xgb_6), 5, 50)

    # Paired bootstrap on Test openaq_strict comparing XGB_V3 vs Cat_V3
    te_strict = get_eval_masks(test_df)["openaq_strict"]
    y_te = test_df.loc[te_strict, "target_next"].to_numpy(dtype=float)
    px_te = preds_test.loc[te_strict, "XGBoost_V3"].to_numpy(dtype=float)
    pc_te = preds_test.loc[te_strict, "CatBoost_V3"].to_numpy(dtype=float)
    days_te = test_df.loc[te_strict, "hour"].dt.date.to_numpy()
    u_days = np.unique(days_te)
    d_idx = [np.where(days_te == d)[0] for d in u_days]
    rng = np.random.default_rng(42)
    ae_x = np.abs(px_te - y_te)
    ae_c = np.abs(pc_te - y_te)
    diffs = np.empty(1000, dtype=float)
    for b in range(1000):
        idx = np.concatenate([d_idx[i] for i in rng.integers(0, len(u_days), size=len(u_days))])
        diffs[b] = float(np.mean(ae_x[idx] - ae_c[idx]))

    return {
        "structure": {
            "xgb_v3": {
                "n_trees": xgb_n_trees,
                "max_depth": int(x_info["params"]["max_depth"]),
                "total_leaves": xgb_n_leaves,
                "total_split_nodes": xgb_n_splits,
                "avg_leaves_per_tree": round(xgb_n_leaves / max(xgb_n_trees, 1), 2),
                "size_json_mb": round(xgb_json_mb, 3),
                "size_ubj_mb": round(xgb_ubj_mb, 3),
            },
            "cat_v3": {
                "n_trees": cat_n_trees,
                "depth": cat_depth,
                "total_leaves": cat_n_leaves,
                "global_split_conditions": cat_n_splits_global,
                "leaves_per_tree": 2 ** cat_depth,
                "size_cbm_mb": round(cat_cbm_mb, 3),
            },
        },
        "runtime": {
            "xgb_v3_fit_sec": float(x_info["fit_sec"]),
            "cat_v3_fit_sec": float(c_info["fit_sec"]),
            "xgb_total_ablation_ofat_sec": round(float(abl_xgb["fit_sec"].sum() + ofat_xgb[ofat_xgb["is_control"] == False]["fit_sec"].sum()), 1),
            "cat_total_ablation_ofat_sec": round(float(abl_cat["fit_sec"].sum() + ofat_cat[ofat_cat["is_control"] == False]["fit_sec"].sum()), 1),
            "xgb_batch_9096_df_ms": round(xgb_batch_ms, 2),
            "xgb_batch_9096_pure_ms": round(xgb_pure_batch_ms, 2),
            "cat_batch_9096_pool_ms": round(cat_batch_ms, 2),
            "cat_batch_9096_df_ms": round(cat_batch_df_ms, 2),
            "xgb_6stations_df_ms": round(xgb_6_ms, 2),
            "xgb_6stations_pure_ms": round(xgb_pure_6_ms, 2),
            "cat_6stations_pool_ms": round(cat_6_ms, 2),
            "cat_6stations_df_ms": round(cat_6_df_ms, 2),
        },
        "test_xgb_minus_cat_mae_boot_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "test_xgb_minus_cat_mae_mean": float(np.mean(ae_x - ae_c)),
    }


def _analyze_edge_cases(test_df: pd.DataFrame, preds_test: pd.DataFrame) -> Dict:
    """Compute concentration tiers, 1h jump buckets, error quantiles, and top-50 worst error analysis."""
    m = get_eval_masks(test_df)["openaq_strict"]
    df_s = test_df.loc[m].copy().reset_index(drop=True)
    y = df_s["target_next"].to_numpy(dtype=float)
    b0 = df_s["pm25_now"].to_numpy(dtype=float)
    xgb_p = preds_test.loc[m, "XGBoost_V3"].to_numpy(dtype=float)
    cat_p = preds_test.loc[m, "CatBoost_V3"].to_numpy(dtype=float)
    ens_p = preds_test.loc[m, "Ensemble_V3"].to_numpy(dtype=float)

    abs_b0 = np.abs(b0 - y)
    abs_ens = np.abs(ens_p - y)

    # 1. Concentration tiers
    tier_bins = [
        ("0 - 25 ug/m3 (Tot)", (y >= 0) & (y < 25)),
        ("25 - 50 ug/m3 (Trung binh)", (y >= 25) & (y < 50)),
        ("50 - 80 ug/m3 (Kem)", (y >= 50) & (y < 80)),
        ("> 80 ug/m3 (Xau)", y >= 80),
    ]
    tiers = []
    for label, mask in tier_bins:
        tiers.append({
            "tier": label,
            "n": int(mask.sum()),
            "b0_mae": round(float(np.mean(abs_b0[mask])), 2),
            "xgb_mae": round(float(np.mean(np.abs(xgb_p[mask] - y[mask]))), 2),
            "cat_mae": round(float(np.mean(np.abs(cat_p[mask] - y[mask]))), 2),
            "ens_mae": round(float(np.mean(abs_ens[mask])), 2),
            "skill_ens_pct": round((1.0 - float(np.mean(abs_ens[mask])) / float(np.mean(abs_b0[mask]))) * 100.0, 1),
            "bias_ens": round(float(np.mean(ens_p[mask] - y[mask])), 2),
        })

    # 2. 1-hour jump buckets
    jump = np.abs(y - b0)
    total_abs_err = float(np.sum(abs_ens))
    jump_bins = [
        ("<= 5 ug/m3 (On dinh)", jump <= 5.0),
        ("5 - 15 ug/m3 (Bien dong vua)", (jump > 5.0) & (jump <= 15.0)),
        ("15 - 25 ug/m3 (Bien dong manh)", (jump > 15.0) & (jump <= 25.0)),
        ("> 25 ug/m3 (Dot bien manh)", jump > 25.0),
    ]
    jumps = []
    for label, mask in jump_bins:
        jumps.append({
            "bucket": label,
            "n": int(mask.sum()),
            "share_pct": round(float(mask.mean()) * 100.0, 1),
            "b0_mae": round(float(np.mean(abs_b0[mask])), 2),
            "xgb_mae": round(float(np.mean(np.abs(xgb_p[mask] - y[mask]))), 2),
            "cat_mae": round(float(np.mean(np.abs(cat_p[mask] - y[mask]))), 2),
            "ens_mae": round(float(np.mean(abs_ens[mask])), 2),
            "skill_ens_pct": round((1.0 - float(np.mean(abs_ens[mask])) / float(np.mean(abs_b0[mask]))) * 100.0, 1),
            "err_share_pct": round(float(np.sum(abs_ens[mask])) / total_abs_err * 100.0, 1),
        })

    # 3. Error quantiles & Top-50 worst errors
    df_s["xgb_pred"] = xgb_p
    df_s["cat_pred"] = cat_p
    df_s["ens_pred"] = ens_p
    df_s["ens_err"] = ens_p - y
    df_s["ens_abs_err"] = abs_ens
    top50 = df_s.sort_values("ens_abs_err", ascending=False).head(50)

    top50_summary = {
        "min_abs_err_in_top50": round(float(top50["ens_abs_err"].min()), 2),
        "by_station": top50["station_name"].value_counts().to_dict(),
        "night_00_05_count": int(((top50["hour_of_day"] >= 0) & (top50["hour_of_day"] <= 5)).sum()),
        "hour_counts_top3": {int(k): int(v) for k, v in top50["hour_of_day"].value_counts().head(3).items()},
        "under_predict_count": int((top50["ens_err"] < 0).sum()),
        "over_predict_count": int((top50["ens_err"] > 0).sum()),
        "top10_examples": [
            {
                "hour": str(r["hour"]),
                "station": str(r["station_name"]),
                "pm25_now": round(float(r["pm25_now"]), 1),
                "target_next": round(float(r["target_next"]), 1),
                "xgb_pred": round(float(r["xgb_pred"]), 1),
                "cat_pred": round(float(r["cat_pred"]), 1),
                "ens_pred": round(float(r["ens_pred"]), 1),
                "ens_err": round(float(r["ens_err"]), 1),
                "wind_speed_10m": round(float(r["wind_speed_10m"]), 1),
                "precipitation": round(float(r["precipitation"]), 2),
                "pure_others_mean_pm25": round(float(r["pure_others_mean_pm25"]), 1),
            }
            for _, r in top50.head(10).iterrows()
        ],
    }

    return {
        "n_strict": int(len(df_s)),
        "quantiles": {
            "b0_median": round(float(np.median(abs_b0)), 2),
            "ens_median": round(float(np.median(abs_ens)), 2),
            "b0_p95": round(float(np.percentile(abs_b0, 95)), 2),
            "ens_p95": round(float(np.percentile(abs_ens, 95)), 2),
            "b0_gt25_pct": round(float(np.mean(abs_b0 > 25.0)) * 100.0, 2),
            "ens_gt25_pct": round(float(np.mean(abs_ens > 25.0)) * 100.0, 2),
        },
        "by_concentration_tier": tiers,
        "by_1h_jump_bucket": jumps,
        "top50_worst_errors": top50_summary,
    }


def _plot_hyperparam_sensitivity(ofat_xgb: pd.DataFrame, ofat_cat: pd.DataFrame, out_path: Path) -> None:
    xgb_params = [
        ("max_depth", "XGB: max_depth"),
        ("min_child_weight", "XGB: min_child_weight"),
        ("reg_lambda", "XGB: reg_lambda (L2)"),
        ("reg_alpha", "XGB: reg_alpha (L1)"),
        ("gamma", "XGB: gamma"),
        ("subsample", "XGB: subsample"),
        ("colsample_bytree", "XGB: colsample_bytree"),
        ("learning_rate", "XGB: learning_rate"),
    ]
    cat_params = [
        ("huber_delta", "Cat: huber_delta"),
        ("depth", "Cat: depth"),
        ("l2_leaf_reg", "Cat: l2_leaf_reg"),
        ("random_strength", "Cat: random_strength"),
        ("bagging_temperature", "Cat: bagging_temperature"),
        ("rsm", "Cat: rsm"),
        ("learning_rate", "Cat: learning_rate"),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(16.0, 11.4), dpi=220)
    fig.patch.set_facecolor("white")

    def _draw_panel(ax, df_sub, title, color):
        if len(df_sub) == 0:
            ax.axis("off")
            return
        df_sub = df_sub.copy()
        df_sub["_val_num"] = df_sub["sweep_value"].astype(float)
        df_sub = df_sub.drop_duplicates("_val_num").sort_values("_val_num")
        x_idx = np.arange(len(df_sub))
        maes = df_sub["valid_main3_mae"].to_numpy()
        ax.plot(x_idx, maes, "-o", color=color, linewidth=1.7, markersize=4.5)

        ctrl_rows = df_sub[df_sub["is_control"] == True]
        if len(ctrl_rows):
            ci = int(np.where(df_sub["is_control"].to_numpy() == True)[0][0])
            ax.plot(ci, maes[ci], "s", color="#64748b", markersize=7.0, label="Control", zorder=5)

        bi = int(np.argmin(maes))
        ax.plot(bi, maes[bi], "*", color="#dc2626", markersize=10.5, label="Tốt nhất", zorder=6)

        labels = [str(v).rstrip("0").rstrip(".") if "." in str(v) else str(v) for v in df_sub["sweep_value"]]
        ax.set_xticks(x_idx)
        ax.set_xticklabels(labels, fontsize=6.9, rotation=20 if len(labels) >= 8 else 0)
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ymin, ymax = maes.min(), maes.max()
        pad = max((ymax - ymin) * 0.28, 0.006)
        ax.set_ylim(ymin - pad * 0.65, ymax + pad)
        ax.tick_params(axis="y", labelsize=7.5)

    for i, (p, t) in enumerate(xgb_params):
        r, c = divmod(i, 4)
        sub = ofat_xgb[(ofat_xgb["stage"] == "ofat_sweep") & (ofat_xgb["sweep_param"] == p)]
        _draw_panel(axes[r, c], sub, t, "#2563eb")
    axes[0, 0].set_ylabel("Valid M3 MAE (µg/m³)", fontsize=8.4, fontweight="bold")
    axes[1, 0].set_ylabel("Valid M3 MAE (µg/m³)", fontsize=8.4, fontweight="bold")

    for i, (p, t) in enumerate(cat_params):
        r, c = divmod(8 + i, 4)
        sub = ofat_cat[(ofat_cat["stage"] == "ofat_sweep") & (ofat_cat["sweep_param"] == p)]
        _draw_panel(axes[r, c], sub, t, "#0d9488")
    axes[2, 0].set_ylabel("Valid M3 MAE (µg/m³)", fontsize=8.4, fontweight="bold")
    axes[3, 0].set_ylabel("Valid M3 MAE (µg/m³)", fontsize=8.4, fontweight="bold")

    # Last panel (axes[3, 3]): Combination verification summary bar chart
    ax_c = axes[3, 3]
    cx = ofat_xgb[ofat_xgb["stage"] == "combination_check"].copy()
    cc = ofat_cat[ofat_cat["stage"] == "combination_check"].copy()
    order_keys = ["Control", "Best_Single_OFAT", "Greedy_Sequential", "Combined_All_OFAT"]

    def _pick_vals(df_c):
        vals = []
        for k in order_keys:
            if k == "Best_Single_OFAT":
                row = df_c[df_c["sweep_value"].astype(str).str.startswith("Best_Single_OFAT")]
            else:
                row = df_c[df_c["sweep_value"].astype(str) == k]
            vals.append(float(row["valid_main3_mae"].iloc[0]) if len(row) else np.nan)
        return vals

    x_vals = _pick_vals(cx)
    c_vals = _pick_vals(cc)
    short_lbls = ["Control", "Best\nOFAT", "Greedy\nSeq.", "All\nOFAT"]
    x = np.arange(len(short_lbls))
    w = 0.35
    ax_c.bar(x - w / 2, x_vals, width=w, color="#2563eb", label="XGBoost V3")
    ax_c.bar(x + w / 2, c_vals, width=w, color="#0d9488", label="CatBoost V3")
    all_v = [v for v in x_vals + c_vals if not np.isnan(v)]
    ymin_c = min(all_v) - 0.025
    ymax_c = max(all_v) + 0.025
    ax_c.set_ylim(ymin_c, ymax_c)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(short_lbls, fontsize=7.6)
    ax_c.set_title("Kiểm chứng Tổ hợp (Valid M3)", fontsize=9.2, fontweight="bold")
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.55)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(fontsize=7.2, loc="upper right", frameon=True)

    fig.suptitle(
        "Phân tích độ nhạy đơn biến (OFAT) mịn trên 8 tham số XGBoost & 7 tham số CatBoost (Valid 3 trạm chính, V3)",
        fontsize=11.5, fontweight="bold", y=0.995,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.985])
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_ensemble_weight_curve(
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preds_valid: pd.DataFrame,
    preds_test: pd.DataFrame,
    ens_details: Dict,
    out_path: Path,
) -> None:
    va_strict = get_eval_masks(valid_df)["openaq_main3"]
    te_strict = get_eval_masks(test_df)["openaq_strict"]
    y_va = valid_df.loc[va_strict, "target_next"].to_numpy(dtype=float)
    y_te = test_df.loc[te_strict, "target_next"].to_numpy(dtype=float)
    px_va = preds_valid.loc[va_strict, "XGBoost_V3"].to_numpy(dtype=float)
    pc_va = preds_valid.loc[va_strict, "CatBoost_V3"].to_numpy(dtype=float)
    px_te = preds_test.loc[te_strict, "XGBoost_V3"].to_numpy(dtype=float)
    pc_te = preds_test.loc[te_strict, "CatBoost_V3"].to_numpy(dtype=float)

    ws = np.linspace(0.0, 1.0, 201)
    maes = [float(np.mean(np.abs(w * px_va + (1.0 - w) * pc_va - y_va))) for w in ws]
    rmses = [float(np.sqrt(np.mean((w * px_va + (1.0 - w) * pc_va - y_va) ** 2))) for w in ws]

    d3 = ens_details["V3"]
    w_l1 = d3["w_l1_optimal"]
    w_mse = d3["w_bates_granger_mse"]
    ci_low = d3["bootstrap_valid"]["w_ci95_low"]
    ci_high = d3["bootstrap_valid"]["w_ci95_high"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=220)
    fig.patch.set_facecolor("white")

    # Panel A: Convex U-curve on Valid
    ax = axes[0]
    ax.axvspan(ci_low, ci_high, color="#fecaca", alpha=0.42, label=f"Bootstrap 95% CI [{ci_low:.2f}, {ci_high:.2f}]")
    l1 = ax.plot(ws, maes, color="#1d4ed8", linewidth=2.2, label="Valid MAE (trục trái)")
    ax.axvline(w_l1, color="#dc2626", linestyle="--", linewidth=1.4, label=f"L1 Tối ưu w* = {w_l1:.4f}")
    ax.axvline(w_mse, color="#7c3aed", linestyle=":", linewidth=1.4, label=f"Bates-Granger w_MSE = {w_mse:.4f}")
    ax.axvline(0.5, color="#64748b", linestyle="-.", linewidth=1.1, label="Chia đều 50/50")
    mae_at_opt = float(np.mean(np.abs(w_l1 * px_va + (1.0 - w_l1) * pc_va - y_va)))
    ax.plot(w_l1, mae_at_opt, "*", color="#dc2626", markersize=11, zorder=6)
    ax.set_xlabel("Trọng số XGBoost V3 (w), CatBoost V3 = 1 − w", fontsize=9.2)
    ax.set_ylabel("Valid M3 MAE (µg/m³)", fontsize=9.2, color="#1d4ed8", fontweight="bold")
    ax.tick_params(axis="y", labelcolor="#1d4ed8")
    ax.set_title("A. Đường cong tối ưu lồi trọng số Ensemble V3 trên Valid (3 trạm chính)", fontsize=10.2, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    l2 = ax2.plot(ws, rmses, color="#0d9488", linewidth=1.6, linestyle="--", alpha=0.85, label="Valid M3 RMSE (trục phải)")
    ax2.set_ylabel("Valid M3 RMSE (µg/m³)", fontsize=9.0, color="#0d9488", fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#0d9488")
    ax2.spines["top"].set_visible(False)

    lines = l1 + l2
    labels_all = [ln.get_label() for ln in lines]
    h_a, lb_a = ax.get_legend_handles_labels()
    ax.legend(h_a + l2, lb_a + [l2[0].get_label()], fontsize=7.6, loc="upper center", frameon=True, facecolor="white")

    # Panel B: Residual correlation scatter on Test
    axb = axes[1]
    e_x = px_te - y_te
    e_c = pc_te - y_te
    axb.scatter(e_x, e_c, s=9, alpha=0.35, color="#2563eb", edgecolors="none")
    lim = float(max(np.percentile(np.abs(e_x), 99.5), np.percentile(np.abs(e_c), 99.5), 35.0))
    axb.plot([-lim, lim], [-lim, lim], "--", color="#dc2626", linewidth=1.1, label="Đường sai số bằng nhau")
    axb.axhline(0, color="#94a3b8", linewidth=0.8)
    axb.axvline(0, color="#94a3b8", linewidth=0.8)
    axb.set_xlim(-lim, lim)
    axb.set_ylim(-lim, lim)
    corr_e = float(np.corrcoef(e_x, e_c)[0, 1])
    axb.set_xlabel("Sai số XGBoost V3 (ŷ − y, µg/m³)", fontsize=9.2)
    axb.set_ylabel("Sai số CatBoost V3 (ŷ − y, µg/m³)", fontsize=9.2)
    axb.set_title(f"B. Tương quan phần dư XGBoost vs CatBoost trên Test (r = {corr_e:.3f})", fontsize=10.2, fontweight="bold")
    axb.grid(True, linestyle=":", alpha=0.5)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    axb.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_model_comparison(test_strict: pd.DataFrame, out_path: Path) -> None:
    order = [
        "B1_Lag24_Offset",
        "B1_Seasonal_24h",
        "B2b_MA_24h",
        "B2a_MA_3h",
        "B2c_EWMA_09",
        "B0_Persistence",
        "V1_Ridge_OpenAQTrain",
        "XGBoost_V1",
        "CatBoost_V1",
        "XGBoost_V2",
        "CatBoost_V2",
        "Ensemble_V2",
        "XGBoost_V3",
        "CatBoost_V3",
        "Ensemble_V3",
    ]
    sub = test_strict.set_index("model").reindex([m for m in order if m in test_strict["model"].values]).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), dpi=220)
    fig.patch.set_facecolor("white")

    colors = []
    for m in sub["model"]:
        if m.startswith("B"):
            colors.append("#94a3b8")
        elif m.startswith("V1_Ridge"):
            colors.append("#64748b")
        elif m.startswith("XGBoost"):
            colors.append("#2563eb")
        elif m.startswith("CatBoost"):
            colors.append("#0d9488")
        else:
            colors.append("#dc2626")

    y_pos = np.arange(len(sub))
    ax = axes[0]
    bars = ax.barh(y_pos, sub["mae"], color=colors, height=0.66)
    b0_mae = float(sub.loc[sub["model"] == "B0_Persistence", "mae"].iloc[0])
    ax.axvline(b0_mae, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Mốc B0 = {b0_mae:.2f}")
    for bar, val, sk in zip(bars, sub["mae"], sub["skill_vs_b0"]):
        txt = f"{val:.2f} ({sk*100:+.1f}%)" if not np.isnan(sk) else f"{val:.2f}"
        ax.text(
            val + 0.25, bar.get_y() + bar.get_height() / 2, txt,
            va="center", fontsize=8.0, fontweight="bold", color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.5), zorder=5,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, sub["mae"].max() * 1.30)
    ax.set_xlabel("MAE (µg/m³) — thấp hơn là tốt hơn", fontsize=9.2)
    ax.set_title("A. So sánh MAE trên Test (OpenAQ chặt) & Skill vs B0", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="lower right")

    ax = axes[1]
    bars2 = ax.barh(y_pos, sub["rmse"], color=colors, height=0.66)
    b0_rmse = float(sub.loc[sub["model"] == "B0_Persistence", "rmse"].iloc[0])
    ax.axvline(b0_rmse, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Mốc B0 = {b0_rmse:.2f}")
    for bar, val, r2 in zip(bars2, sub["rmse"], sub["r2"]):
        ax.text(
            val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} (R²={r2:.3f})", va="center", fontsize=8.0, color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.5), zorder=5,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(sub))
    ax.invert_yaxis()
    ax.set_xlim(0, sub["rmse"].max() * 1.32)
    ax.set_xlabel("RMSE (µg/m³) — thấp hơn là tốt hơn", fontsize=9.2)
    ax.set_title("B. So sánh RMSE & R² trên Test (OpenAQ chặt)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_station_comparison(st_df: pd.DataFrame, out_path: Path) -> None:
    models = ["B0_Persistence", "V1_Ridge_OpenAQTrain", "XGBoost_V2", "CatBoost_V2", "XGBoost_V3", "CatBoost_V3", "Ensemble_V3"]
    labels = ["B0 Persist.", "V1 Ridge", "XGB V2", "Cat V2", "XGB V3", "Cat V3", "Ensemble V3"]
    colors = ["#94a3b8", "#64748b", "#93c5fd", "#5eead4", "#1d4ed8", "#0f766e", "#dc2626"]

    sub = st_df[(st_df["subset"] == "openaq_strict") & (st_df["model"].isin(models))]
    stations = ["DHBK", "OceanPark", "Nhan Chinh", "Minh Khai", "Luu Quang Vu"]
    stations = [s for s in stations if s in sub["station_name"].unique()]

    x = np.arange(len(stations))
    w = 0.115
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor("white")

    for i, (m, lb, col) in enumerate(zip(models, labels, colors)):
        vals = []
        for s in stations:
            row = sub[(sub["station_name"] == s) & (sub["model"] == m)]
            vals.append(float(row["mae"].iloc[0]) if len(row) else np.nan)
        offset = (i - (len(models) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, label=lb, color=col, zorder=3)
        if m in ("B0_Persistence", "XGBoost_V3", "CatBoost_V3", "Ensemble_V3"):
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0f172a")

    ax.set_xticks(x)
    st_ns = {s: int(sub[sub["station_name"] == s]["n"].iloc[0]) for s in stations}
    st_labels = [
        f"{s}\n[{'Train' if s in TRAINED_STATION_NAMES else 'Test-only'}, n={st_ns[s]}]"
        for s in stations
    ]
    ax.set_xticklabels(st_labels, fontsize=8.6, fontweight="bold")
    ax.set_ylabel("MAE trên Test OpenAQ chặt (µg/m³)", fontsize=9.5)
    ax.set_title("So sánh MAE theo từng trạm (Train 3 trạm chính vs Test-only Zero-shot trên trạm ngoài tập train)", fontsize=10.2, fontweight="bold", pad=10)
    ax.set_ylim(0, sub["mae"].max() * 1.18)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=4, fontsize=8.3, loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_error_by_hour(hr_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.2), dpi=220)
    fig.patch.set_facecolor("white")

    styles = [
        ("B0_Persistence", "B0 Persistence", "#64748b", "--o", 1.8),
        ("XGBoost_V2", "XGBoost V2", "#93c5fd", "-.", 1.5),
        ("CatBoost_V2", "CatBoost V2", "#5eead4", "-.", 1.5),
        ("XGBoost_V3", "XGBoost V3 (Spatial)", "#1d4ed8", "-s", 2.0),
        ("CatBoost_V3", "CatBoost V3 (Spatial)", "#0f766e", "-^", 2.0),
        ("Ensemble_V3", "Ensemble V3 (XGB+Cat)", "#dc2626", "-d", 2.2),
    ]
    for m, lb, col, fmt, lw in styles:
        sub = hr_df[hr_df["model"] == m].sort_values("hour_of_day")
        if len(sub):
            ax.plot(sub["hour_of_day"], sub["mae"], fmt, color=col, linewidth=lw, markersize=3.8, label=lb)

    ax.set_xticks(range(24))
    ax.set_xlabel("Giờ trong ngày (t, múi giờ Việt Nam)", fontsize=9.3)
    ax.set_ylabel("MAE trên Test OpenAQ chặt (µg/m³)", fontsize=9.3)
    ax.set_title("Phân tích sai số MAE theo giờ trong ngày (0–23h) trên tập Test OpenAQ", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=3, fontsize=8.3, loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_timeseries_sample(test_df: pd.DataFrame, preds_test: pd.DataFrame, out_path: Path) -> None:
    merged = test_df[["hour", "location_id", "station_name", "pm25_source", "next_source", "pm25_now", "target_next"]].copy()
    for col in ["XGBoost_V3", "CatBoost_V3", "Ensemble_V3"]:
        merged[col] = preds_test[col].to_numpy()
    merged["hour_naive"] = merged["hour"].dt.tz_localize(None)

    start_ts = pd.Timestamp("2026-11-05 00:00:00")
    end_ts = pd.Timestamp("2026-11-15 23:00:00")

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 6.2), dpi=220, sharex=True)
    fig.patch.set_facecolor("white")

    for ax, st in zip(axes, ["DHBK", "OceanPark"]):
        sub = merged[(merged["station_name"] == st) & (merged["hour_naive"] >= start_ts) & (merged["hour_naive"] <= end_ts)].sort_values("hour_naive")
        sub_oaq = sub[(sub["pm25_source"] == "openaq") & (sub["next_source"] == "openaq")]
        mae_b0 = float(np.mean(np.abs(sub_oaq["pm25_now"] - sub_oaq["target_next"]))) if len(sub_oaq) else np.nan
        mae_xgb = float(np.mean(np.abs(sub_oaq["XGBoost_V3"] - sub_oaq["target_next"]))) if len(sub_oaq) else np.nan
        mae_cat = float(np.mean(np.abs(sub_oaq["CatBoost_V3"] - sub_oaq["target_next"]))) if len(sub_oaq) else np.nan

        ax.plot(sub["hour_naive"], sub["target_next"], color="#0f172a", linewidth=1.8, label=r"Thực tế ($y_{t+1}$)", zorder=4)
        ax.plot(sub["hour_naive"], sub["pm25_now"], color="#94a3b8", linewidth=1.1, linestyle="--", label=f"B0 Persistence (MAE={mae_b0:.2f})", zorder=2)
        ax.plot(sub["hour_naive"], sub["XGBoost_V3"], color="#2563eb", linewidth=1.35, alpha=0.9, label=f"XGBoost V3 (MAE={mae_xgb:.2f})", zorder=3)
        ax.plot(sub["hour_naive"], sub["CatBoost_V3"], color="#0d9488", linewidth=1.35, alpha=0.9, label=f"CatBoost V3 (MAE={mae_cat:.2f})", zorder=3)

        ax.set_title(f"Trạm {st} — Dự báo PM2.5 (t+1) trong 10 ngày đầu mùa khô (05–15/11/2026)", fontsize=10.0, fontweight="bold")
        ax.set_ylabel("PM2.5 (µg/m³)", fontsize=9.0)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(ncol=4, fontsize=8.0, loc="upper right", frameon=True, facecolor="white")

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axes[-1].set_xlabel("Ngày (tháng 11/2026, giờ địa phương)", fontsize=9.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_feature_importance_and_shap(
    test_df: pd.DataFrame,
    xgb_meta: dict,
    cat_meta: dict,
    reports_dir: Path,
) -> Dict:
    xgb_info = xgb_meta["XGBoost_V3"]
    cat_info = cat_meta["CatBoost_V3"]

    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(str(PROJECT_ROOT / xgb_info["model_path"]))
    xgb_feats = xgb_info["features"]

    cat_model = CatBoostRegressor()
    cat_model.load_model(str(PROJECT_ROOT / cat_info["model_path"]))
    cat_feats = cat_info["features"]
    cat_cols = cat_info["cat_features"]

    booster = xgb_model.get_booster()
    gain_dict = booster.get_score(importance_type="gain")
    xgb_imp = pd.Series({f: gain_dict.get(f, 0.0) for f in xgb_feats}).sort_values(ascending=False).head(15)

    cat_imp_vals = cat_model.get_feature_importance(type="PredictionValuesChange")
    cat_imp = pd.Series(cat_imp_vals, index=cat_feats).sort_values(ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=220)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.barh(xgb_imp.index[::-1], xgb_imp.values[::-1], color="#2563eb", height=0.68)
    ax.set_title("A. XGBoost V3 — Top 15 Feature Importance (Gain)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Average Gain", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.barh(cat_imp.index[::-1], cat_imp.values[::-1], color="#0d9488", height=0.68)
    ax.set_title("B. CatBoost V3 — Top 15 Feature Importance (PredictionValuesChange)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Importance (%)", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.5)
    plt.savefig(reports_dir / "feature_importance.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    te_strict = test_df.loc[get_eval_masks(test_df)["openaq_strict"]].copy()
    sample_df = te_strict.sample(n=min(1500, len(te_strict)), random_state=42).reset_index(drop=True)

    X_xgb = _prep_xgb_input(sample_df, xgb_feats)
    dmat = xgb.DMatrix(X_xgb, enable_categorical=True)
    shap_xgb = booster.predict(dmat, pred_contribs=True)[:, :-1]

    X_xgb_disp = X_xgb.copy()
    if "station_name" in X_xgb_disp.columns:
        X_xgb_disp["station_name"] = X_xgb_disp["station_name"].cat.codes

    plt.figure(figsize=(9.5, 5.8), dpi=220)
    shap.summary_plot(shap_xgb, X_xgb_disp, max_display=15, show=False)
    plt.title(f"TreeSHAP Summary — XGBoost V3 ({xgb_info['target_mode']} target, Test OpenAQ)", fontsize=10.5, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary_xgb.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close("all")

    X_cat = sample_df[cat_feats].copy()
    if "station_name" in X_cat.columns:
        X_cat["station_name"] = X_cat["station_name"].astype(str)
    if "hour_of_day" in X_cat.columns:
        X_cat["hour_of_day"] = X_cat["hour_of_day"].astype(int)
    pool_cat = Pool(X_cat, cat_features=cat_cols)
    shap_cat = cat_model.get_feature_importance(pool_cat, type="ShapValues")[:, :-1]

    X_cat_disp = X_cat.copy()
    if "station_name" in X_cat_disp.columns:
        X_cat_disp["station_name"] = pd.Categorical(X_cat_disp["station_name"]).codes

    plt.figure(figsize=(9.5, 5.8), dpi=220)
    shap.summary_plot(shap_cat, X_cat_disp, max_display=15, show=False)
    plt.title(f"TreeSHAP Summary — CatBoost V3 ({cat_info['target_mode']} target, Test OpenAQ)", fontsize=10.5, fontweight="bold", pad=10)
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary_cat.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close("all")

    xgb_mean_shap = pd.Series(np.mean(np.abs(shap_xgb), axis=0), index=xgb_feats).sort_values(ascending=False).head(15)
    cat_mean_shap = pd.Series(np.mean(np.abs(shap_cat), axis=0), index=cat_feats).sort_values(ascending=False).head(15)
    return {
        "xgb_top15_gain": {k: round(float(v), 3) for k, v in xgb_imp.items()},
        "cat_top15_pvc": {k: round(float(v), 3) for k, v in cat_imp.items()},
        "xgb_top15_shap": {k: round(float(v), 4) for k, v in xgb_mean_shap.items()},
        "cat_top15_shap": {k: round(float(v), 4) for k, v in cat_mean_shap.items()},
    }


def _df_to_md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.4f}" if not np.isnan(v) else "—")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    reports_dir = PROJECT_ROOT / "reports" / "models"
    _, valid_df, test_df, data_info = load_and_prepare_data()

    pb_va = pd.read_parquet(reports_dir / "preds_baselines_valid.parquet")
    pb_te = pd.read_parquet(reports_dir / "preds_baselines_test.parquet")
    px_va = pd.read_parquet(reports_dir / "preds_xgb_valid.parquet")
    px_te = pd.read_parquet(reports_dir / "preds_xgb_test.parquet")
    pc_va = pd.read_parquet(reports_dir / "preds_cat_valid.parquet")
    pc_te = pd.read_parquet(reports_dir / "preds_cat_test.parquet")

    with open(reports_dir / "xgb_meta.json", encoding="utf-8") as f:
        xgb_meta = json.load(f)
    with open(reports_dir / "cat_meta.json", encoding="utf-8") as f:
        cat_meta = json.load(f)

    abl_xgb = pd.read_csv(reports_dir / "ablation_xgb_valid.csv")
    ofat_xgb = pd.read_csv(reports_dir / "ofat_xgb_valid.csv")
    abl_cat = pd.read_csv(reports_dir / "ablation_cat_valid.csv")
    ofat_cat = pd.read_csv(reports_dir / "ofat_cat_valid.csv")

    assert (pb_va["hour"].to_numpy() == px_va["hour"].to_numpy()).all()
    assert (pb_te["hour"].to_numpy() == pc_te["hour"].to_numpy()).all()

    preds_valid = pb_va.copy()
    preds_test = pb_te.copy()
    for c in ["XGBoost_V1", "XGBoost_V2", "XGBoost_V3"]:
        preds_valid[c] = px_va[c].to_numpy()
        preds_test[c] = px_te[c].to_numpy()
    for c in ["CatBoost_V1", "CatBoost_V2", "CatBoost_V3"]:
        preds_valid[c] = pc_va[c].to_numpy()
        preds_test[c] = pc_te[c].to_numpy()

    # Principled Valid-only ensemble optimization + Bates-Granger + Daily Block Bootstrap
    ens_df, ens_details = _analyze_ensemble(valid_df, test_df, preds_valid, preds_test)
    ens_df.to_csv(reports_dir / "ensemble_weight_analysis.csv", index=False)

    w_v2 = float(ens_details["V2"]["w_l1_optimal"])
    w_v3 = float(ens_details["V3"]["w_l1_optimal"])

    preds_valid["Ensemble_V2"] = w_v2 * preds_valid["XGBoost_V2"] + (1.0 - w_v2) * preds_valid["CatBoost_V2"]
    preds_test["Ensemble_V2"] = w_v2 * preds_test["XGBoost_V2"] + (1.0 - w_v2) * preds_test["CatBoost_V2"]
    preds_valid["Ensemble_V3"] = w_v3 * preds_valid["XGBoost_V3"] + (1.0 - w_v3) * preds_valid["CatBoost_V3"]
    preds_test["Ensemble_V3"] = w_v3 * preds_test["XGBoost_V3"] + (1.0 - w_v3) * preds_test["CatBoost_V3"]

    model_cols = [c for c in preds_valid.columns if c not in ("hour", "location_id")]
    valid_rows, test_rows, station_rows, hour_rows, season_rows = [], [], [], [], []
    for m in model_cols:
        note = ""
        if m == "Ensemble_V2":
            note = f"{w_v2:.4f}*XGB_V2 + {1-w_v2:.4f}*Cat_V2 (convex L1 opt on valid)"
        elif m == "Ensemble_V3":
            note = f"{w_v3:.4f}*XGB_V3 + {1-w_v3:.4f}*Cat_V3 (convex L1 opt on valid)"
        elif m in xgb_meta:
            xm = xgb_meta[m]
            note = f"{xm['target_mode']}|{xm['objective']}|{xm['train_regime']}|iter={xm['best_iteration']}"
        elif m in cat_meta:
            cm = cat_meta[m]
            note = f"{cm['target_mode']}|{cm['loss_function']}|{cm['train_regime']}|iter={cm['best_iteration']}"

        valid_rows.append(evaluate_predictions(valid_df, preds_valid[m].to_numpy(), m, split_name="valid", notes=note))
        test_rows.append(evaluate_predictions(test_df, preds_test[m].to_numpy(), m, split_name="test", notes=note))
        station_rows.append(evaluate_by_station(test_df, preds_test[m].to_numpy(), m, subset="openaq_strict"))
        station_rows.append(evaluate_by_station(test_df, preds_test[m].to_numpy(), m, subset="all_mixed"))
        hour_rows.append(evaluate_by_group(test_df, preds_test[m].to_numpy(), m, group_col="hour_of_day", subset="openaq_strict"))
        season_rows.append(evaluate_by_group(test_df, preds_test[m].to_numpy(), m, group_col="is_dry_season", subset="openaq_strict"))

    metrics_valid = pd.concat(valid_rows, ignore_index=True)
    metrics_test = pd.concat(test_rows, ignore_index=True)
    metrics_station = pd.concat(station_rows, ignore_index=True)
    metrics_hour = pd.concat(hour_rows, ignore_index=True)
    metrics_season = pd.concat(season_rows, ignore_index=True)

    metrics_valid.to_csv(reports_dir / "metrics_valid.csv", index=False)
    metrics_test.to_csv(reports_dir / "metrics_test.csv", index=False)
    metrics_station.to_csv(reports_dir / "metrics_by_station.csv", index=False)
    metrics_hour.to_csv(reports_dir / "metrics_by_hour.csv", index=False)
    metrics_season.to_csv(reports_dir / "metrics_by_season.csv", index=False)

    # Head-to-head benchmark + Edge cases analysis + SHAP
    comp_stats = _benchmark_xgb_vs_cat(test_df, xgb_meta, cat_meta, ofat_xgb, ofat_cat, abl_xgb, abl_cat, metrics_test, preds_test)
    edge_stats = _analyze_edge_cases(test_df, preds_test)
    shap_stats = _plot_feature_importance_and_shap(test_df, xgb_meta, cat_meta, reports_dir)

    with open(reports_dir / "xgb_vs_cat_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comp_stats, f, indent=2)
    with open(reports_dir / "edge_cases_analysis.json", "w", encoding="utf-8") as f:
        json.dump(edge_stats, f, indent=2)

    exp_meta = {
        "git_commit": _git_hash(),
        "seed": 42,
        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "catboost": catboost.__version__,
            "shap": shap.__version__,
        },
        "data_info": data_info,
        "ensemble_analysis": ens_details,
        "xgb_vs_cat_benchmark": comp_stats,
        "shap_top15": shap_stats,
        "xgboost_locked": xgb_meta,
        "catboost_locked": cat_meta,
    }
    with open(reports_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(exp_meta, f, indent=2)

    # Generate remaining plots (total = 9 PNG figures)
    test_strict = metrics_test[metrics_test["subset"] == "openaq_strict"].copy()
    _plot_hyperparam_sensitivity(ofat_xgb, ofat_cat, reports_dir / "hyperparam_sensitivity.png")
    _plot_ensemble_weight_curve(valid_df, test_df, preds_valid, preds_test, ens_details, reports_dir / "ensemble_weight_curve.png")
    _plot_model_comparison(test_strict, reports_dir / "model_comparison.png")
    _plot_station_comparison(metrics_station, reports_dir / "station_comparison.png")
    _plot_error_by_hour(metrics_hour, reports_dir / "error_by_hour.png")
    _plot_timeseries_sample(test_df, preds_test, reports_dir / "timeseries_test_sample.png")

    # Summary KET_QUA_THU_NGHIEM.md
    key_models = [
        "B0_Persistence", "B1_Seasonal_24h", "B1_Lag24_Offset", "B2a_MA_3h", "B2c_EWMA_09",
        "V1_Ridge_OpenAQTrain",
        "XGBoost_V1", "CatBoost_V1",
        "XGBoost_V2", "CatBoost_V2", "Ensemble_V2",
        "XGBoost_V3", "CatBoost_V3", "Ensemble_V3",
    ]
    tbl_strict = test_strict[test_strict["model"].isin(key_models)][["model", "n", "mae", "rmse", "r2", "skill_vs_b0", "notes"]].copy()
    tbl_strict["skill_vs_b0"] = tbl_strict["skill_vs_b0"].map(lambda x: f"{x*100:+.2f}%")

    test_main3 = metrics_test[(metrics_test["subset"] == "openaq_main3") & (metrics_test["model"].isin(key_models))][["model", "n", "mae", "rmse", "r2", "skill_vs_b0"]].copy()
    test_main3["skill_vs_b0"] = test_main3["skill_vs_b0"].map(lambda x: f"{x*100:+.2f}%")

    test_unseen = metrics_test[(metrics_test["subset"] == "openaq_unseen") & (metrics_test["model"].isin(key_models))][["model", "n", "mae", "rmse", "r2", "skill_vs_b0"]].copy()
    test_unseen["skill_vs_b0"] = test_unseen["skill_vs_b0"].map(lambda x: f"{x*100:+.2f}%")

    md = f"""# Báo cáo Kết quả Thực nghiệm — Huấn luyện 3 trạm chính (splits_v2)

- **Data SHA-256 (12 ký tự):** train `{data_info['parquet_sha256_12']['train']}`, valid `{data_info['parquet_sha256_12']['valid']}`, test `{data_info['parquet_sha256_12']['test']}`
- **Ensemble V2 (convex L1 on Valid M3):** `{w_v2:.4f}*XGB + {1-w_v2:.4f}*Cat` | **Ensemble V3:** `{w_v3:.4f}*XGB + {1-w_v3:.4f}*Cat`

## 1. Test `openaq_strict` (`n = 4,424` — gồm cả 3 trạm train & trạm ngoài train)
{_df_to_md_table(tbl_strict)}

## 2. Test `openaq_main3` (`n = 3,987` — 3 trạm OpenAQ chính)
{_df_to_md_table(test_main3)}

## 3. Test `openaq_unseen` (`n = 437` — Zero-shot Minh Khai & Lưu Quang Vũ)
{_df_to_md_table(test_unseen)}
"""
    (reports_dir / "KET_QUA_THU_NGHIEM_3TRAM.md").write_text(md, encoding="utf-8")

    print("=== FINAL TEST REPORT (3-station train | splits_v2 | openaq_strict) ===")
    print(tbl_strict.to_string(index=False))
    print("\n=== ZERO-SHOT TEST UNSEEN (Minh Khai & Luu Quang Vu, n=437) ===")
    print(test_unseen.to_string(index=False))
    print(f"\nEnsemble weights (Valid M3 L1 opt): V2_xgb={w_v2:.4f} (Bates-Granger MSE={ens_details['V2']['w_bates_granger_mse']:.4f}), V3_xgb={w_v3:.4f} (Bates-Granger MSE={ens_details['V3']['w_bates_granger_mse']:.4f})")
    print("Runtime summary:", comp_stats["runtime"])


if __name__ == "__main__":
    main()
