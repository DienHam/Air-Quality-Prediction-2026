"""Clean Script 2 (Valid-Only): LightGBM experiments & 5-step Staged Tuning for V3-Clean.

Enforces:
- Test split is strictly locked (`load_split("test")` raises AssertionError).
- Single selection metric: `argmin valid_mae_openaq_strict` everywhere (ES + 5 tuning steps).
- NO overfit_gap anywhere; separate train_mae and valid_mae only.
- Exact V2 grids (no boundary expansion), random_state=42, n_jobs=4,
  deterministic=True, force_row_wise=True, clip(min=0.0), 300 dpi figures.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_common import (
    CLEAN_MODELS_DIR,
    CLEAN_REPORTS_DIR,
    DEFAULT_DATA_DIR,
    FEATURE_SETS,
    assert_test_locked,
    configure_plot_axes,
    evaluate_valid_dual,
    get_eval_masks,
    lock_test_split,
    prepare_train_valid,
    regression_metrics,
)

# Enforce Test lock at entry
lock_test_split()
assert_test_locked()

plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["axes.unicode_minus"] = False

DPI = 300
CLIP_MIN = 0.0

BASE_PARAMS: Dict[str, Any] = {
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "max_depth": -1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "colsample_bytree": 1.0,
    "subsample": 1.0,
    "subsample_freq": 0,
    "reg_lambda": 0.0,
    "reg_alpha": 0.0,
    "objective": "regression_l1",
    "random_state": 42,
    "n_jobs": 4,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def _native_eval_metric(objective: str) -> str:
    if objective == "regression_l1":
        return "l1"
    if objective == "huber":
        return "huber"
    if objective == "regression":
        return "l2"
    raise ValueError(f"Unsupported objective: {objective}")


def _predict_lgbm(model: lgb.LGBMRegressor, X: pd.DataFrame, pm25_now: np.ndarray, target_mode: str) -> np.ndarray:
    raw = model.predict(X)
    pred = pm25_now + raw if target_mode == "residual" else raw
    return np.clip(pred, CLIP_MIN, None)


def fit_eval_lgbm_clean(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: List[str],
    target_mode: str = "residual",
    objective: str = "regression_l1",
    params_override: Dict[str, Any] | None = None,
    early_stopping_rounds: int = 50,
    b0_strict: float = 1.0,
    b0_all: float = 1.0,
    n_time_runs: int = 1,
    record_curve: bool = False,
) -> Tuple[lgb.LGBMRegressor, Dict[str, Any], np.ndarray, Dict[str, Any]]:
    """Train on Train, early-stop ONLY on Valid openaq_strict, return metrics + optional curve."""
    params = dict(BASE_PARAMS)
    params["objective"] = objective
    if objective == "huber" and "alpha" not in (params_override or {}):
        params["alpha"] = 5.0
    if params_override:
        params.update(params_override)

    X_tr = train_df[features]
    X_va_all = valid_df[features]
    strict_mask = get_eval_masks(valid_df)["openaq_strict"]
    X_va_strict = valid_df.loc[strict_mask, features]

    tr_now = train_df["pm25_now"].to_numpy(dtype=float)
    va_now = valid_df["pm25_now"].to_numpy(dtype=float)
    y_tr_true = train_df["target_next"].to_numpy(dtype=float)
    y_va_true = valid_df["target_next"].to_numpy(dtype=float)

    if target_mode == "residual":
        y_tr_fit = y_tr_true - tr_now
        y_va_strict_fit = (valid_df.loc[strict_mask, "target_next"] - valid_df.loc[strict_mask, "pm25_now"]).to_numpy(dtype=float)
    elif target_mode == "direct":
        y_tr_fit = y_tr_true
        y_va_strict_fit = valid_df.loc[strict_mask, "target_next"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    eval_metric = _native_eval_metric(objective)
    times: List[float] = []
    model: lgb.LGBMRegressor | None = None
    last_evals: Dict[str, Any] = {}

    for _ in range(max(1, n_time_runs)):
        m = lgb.LGBMRegressor(**params)
        callbacks = [lgb.early_stopping(stopping_rounds=int(early_stopping_rounds), verbose=False)]
        if record_curve:
            last_evals = {}
            callbacks.append(lgb.record_evaluation(last_evals))
        t0 = time.perf_counter()
        m.fit(
            X_tr,
            y_tr_fit,
            eval_set=[(X_va_strict, y_va_strict_fit)],
            eval_names=["valid_strict"],
            eval_metric=eval_metric,
            callbacks=callbacks,
        )
        times.append(time.perf_counter() - t0)
        model = m

    assert model is not None
    n_est = int(params["n_estimators"])
    best_iter = int(getattr(model, "best_iteration_", None) or n_est)

    pred_tr = _predict_lgbm(model, X_tr, tr_now, target_mode)
    pred_va = _predict_lgbm(model, X_va_all, va_now, target_mode)

    tr_strict_mask = get_eval_masks(train_df)["openaq_strict"]
    tr_mae_strict = regression_metrics(y_tr_true[tr_strict_mask], pred_tr[tr_strict_mask])["mae"]
    tr_mae_all = regression_metrics(y_tr_true, pred_tr)["mae"]
    dual = evaluate_valid_dual(valid_df, pred_va, b0_strict, b0_all)

    curve_out: Dict[str, Any] = {}
    if record_curve and "valid_strict" in last_evals:
        va_curve = np.asarray(last_evals["valid_strict"][eval_metric], dtype=float)
        total_trees = len(va_curve)
        sample_iters = sorted(
            set(
                [1, min(best_iter, total_trees)]
                + list(np.linspace(1, total_trees, min(60, total_trees), dtype=int))
            )
        )
        booster = model.booster_
        tr_curve_vals: List[float] = []
        for it in sample_iters:
            raw_it = booster.predict(X_tr, num_iteration=int(it))
            p_it = np.clip(tr_now + raw_it if target_mode == "residual" else raw_it, CLIP_MIN, None)
            tr_curve_vals.append(float(np.mean(np.abs(p_it[tr_strict_mask] - y_tr_true[tr_strict_mask]))))
        curve_out = {
            "valid_strict_iters": np.arange(1, total_trees + 1),
            "valid_strict_metric": va_curve,
            "train_sample_iters": np.asarray(sample_iters, dtype=int),
            "train_sample_mae_strict": np.asarray(tr_curve_vals, dtype=float),
        }

    rec = {
        "n_features": len(features),
        "target_mode": target_mode,
        "objective": objective,
        "max_depth": int(params["max_depth"]),
        "num_leaves": int(params["num_leaves"]),
        "min_child_samples": int(params["min_child_samples"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "subsample": float(params["subsample"]),
        "subsample_freq": int(params["subsample_freq"]),
        "reg_lambda": float(params["reg_lambda"]),
        "reg_alpha": float(params["reg_alpha"]),
        "learning_rate": float(params["learning_rate"]),
        "n_estimators": n_est,
        "early_stopping_rounds": int(early_stopping_rounds),
        "best_iteration": best_iter,
        "fit_time_sec": float(np.mean(times)),
        "train_mae_openaq_strict": tr_mae_strict,
        "train_mae_all": tr_mae_all,
        **dual,
    }
    return model, rec, pred_va, curve_out


def _plot_fig4_groups(
    ridge_tuned_df: pd.DataFrame,
    lgbm_groups_df: pd.DataFrame,
    b0_strict: float,
    b0_all: float,
    out_path: Path,
) -> None:
    order = ["g1", "g1_2", "g1_3", "g1_4", "g1_5"]
    x = np.arange(len(order))

    r_df = ridge_tuned_df.set_index("feature_set").reindex(order)
    l_df = lgbm_groups_df.set_index("feature_set").reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1), dpi=DPI)
    fig.patch.set_facecolor("white")

    panels = [
        ("valid_mae_openaq_strict", b0_strict, "A. Valid MAE openaq_strict (Primary)"),
        ("valid_mae_all", b0_all, "B. Valid MAE all_sources (Secondary)"),
    ]

    for ax, (col, b0_ref, title) in zip(axes, panels):
        r_vals = r_df[col].to_numpy(dtype=float)
        l_vals = l_df[col].to_numpy(dtype=float)

        ax.plot(x, r_vals, "--s", color="#2563eb", linewidth=2.0, markersize=6, label="Ridge V3-Clean (tuned alpha, residual)")
        ax.plot(x, l_vals, "-o", color="#0f766e", linewidth=2.2, markersize=6, label="LightGBM (default, residual L1)")
        ax.axhline(b0_ref, color="#b91c1c", linestyle=":", linewidth=1.4, label=f"B0 Persistence ({b0_ref:.3f})")

        configure_plot_axes(ax, np.concatenate([r_vals, l_vals, [b0_ref]]), pad_bottom_frac=0.20, pad_top_frac=0.20)
        span = ax.get_ylim()[1] - ax.get_ylim()[0]

        for idx, (rv, lv) in enumerate(zip(r_vals, l_vals)):
            r_va = "top" if rv > b0_ref - 0.12 * span else "bottom"
            r_dy = -0.025 * span if r_va == "top" else 0.025 * span
            ax.text(idx, rv + r_dy, f"{rv:.3f}", ha="center", va=r_va, fontsize=7.8, color="#1d4ed8")
            ax.text(idx, lv - 0.03 * span, f"{lv:.3f}", ha="center", va="top", fontsize=7.8, color="#0f766e", fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([f"{fs}\n(p={int(l_df.loc[fs, 'n_features'])})" for fs in order], fontsize=8.8)
        ax.set_ylabel("Valid MAE (ug/m3)", fontsize=9.5)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="white")

    plt.suptitle(
        "Phan 4.2: So sanh Ridge tuned vs LightGBM qua 5 nhom dac trung nhan qua (g1 -> g1_5)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig5_heatmap(step1_df: pd.DataFrame, best_depth: int, best_leaves: int, out_path: Path) -> None:
    depths = [3, 4, 5, 6, 7, 8, -1]
    leaves = [7, 15, 31, 47, 63]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.3), dpi=DPI)
    fig.patch.set_facecolor("white")

    cmap = plt.cm.YlGnBu_r.copy()
    cmap.set_bad(color="#e2e8f0")

    panels = [
        ("valid_mae_openaq_strict", "A. Step 1 Valid MAE openaq_strict (Primary)"),
        ("valid_mae_all", "B. Step 1 Valid MAE all_sources (Secondary)"),
    ]

    for ax, (col, title) in zip(axes, panels):
        piv = step1_df.pivot(index="max_depth", columns="num_leaves", values=col).reindex(index=depths, columns=leaves)
        mat = piv.to_numpy(dtype=float)
        masked = np.ma.masked_invalid(mat)

        im = ax.imshow(masked, cmap=cmap, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8.2)
        cbar.formatter.set_useOffset(False)
        cbar.update_ticks()

        vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
        mid = (vmin + vmax) / 2.0
        best_r, best_c = depths.index(best_depth), leaves.index(best_leaves)

        for r, d in enumerate(depths):
            for c, lv in enumerate(leaves):
                v = mat[r, c]
                if np.isnan(v):
                    ax.text(c, r, "skip", ha="center", va="center", fontsize=7.6, color="#64748b", style="italic")
                else:
                    txt_color = "white" if v < mid else "#0f172a"
                    fw = "bold" if (r == best_r and c == best_c) else "normal"
                    ax.text(c, r, f"{v:.4f}", ha="center", va="center", fontsize=8.0, fontweight=fw, color=txt_color)

        rect = plt.Rectangle((best_c - 0.5, best_r - 0.5), 1, 1, fill=False, edgecolor="#dc2626", linewidth=2.4)
        ax.add_patch(rect)

        ax.set_xticks(np.arange(len(leaves)))
        ax.set_xticklabels([str(lv) for lv in leaves], fontsize=9.0)
        ax.set_yticks(np.arange(len(depths)))
        ax.set_yticklabels([str(d) for d in depths], fontsize=9.0)
        ax.set_xlabel("num_leaves", fontsize=9.5)
        ax.set_ylabel("max_depth (-1 = unlimited)", fontsize=9.5)
        ax.set_title(title, fontsize=10.2, fontweight="bold")

    plt.suptitle(
        f"Staged Tuning Buoc 1: Quet max_depth x num_leaves | Best=(depth={best_depth}, leaves={best_leaves})",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig6a_min_child(df: pd.DataFrame, best_mcs: int, out_path: Path) -> None:
    s = df.sort_values("min_child_samples").reset_index(drop=True)
    x = np.arange(len(s))
    labels = [str(int(v)) for v in s["min_child_samples"]]
    best_idx = int(s["valid_mae_openaq_strict"].idxmin())

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=DPI)
    fig.patch.set_facecolor("white")

    # Panel A: Train MAE vs Valid MAE (both openaq_strict)
    ax = axes[0]
    ax.plot(x, s["train_mae_openaq_strict"], "--o", color="#2563eb", linewidth=1.9, markersize=5.5, label="Train MAE (openaq_strict)")
    ax.plot(x, s["valid_mae_openaq_strict"], "-s", color="#0f766e", linewidth=2.2, markersize=6.0, label="Valid MAE (openaq_strict)")
    ax.scatter([best_idx], [s.loc[best_idx, "valid_mae_openaq_strict"]], color="#dc2626", s=65, zorder=5)
    ax.axvline(best_idx, color="#dc2626", linestyle=":", linewidth=1.3, label=f"Best: mcs={best_mcs} ({s.loc[best_idx, 'valid_mae_openaq_strict']:.4f})")

    configure_plot_axes(ax, np.concatenate([s["train_mae_openaq_strict"], s["valid_mae_openaq_strict"]]), pad_bottom_frac=0.16, pad_top_frac=0.24)
    span_a = ax.get_ylim()[1] - ax.get_ylim()[0]
    for i, v in enumerate(s["valid_mae_openaq_strict"]):
        ax.text(
            i,
            v + 0.04 * span_a,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_xlabel("min_child_samples", fontsize=9.5)
    ax.set_ylabel("MAE openaq_strict (ug/m3)", fontsize=9.5)
    ax.set_title("A. Train vs Valid MAE (openaq_strict)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, facecolor="white")

    # Panel B: Valid MAE openaq_strict zoom
    ax = axes[1]
    ax.plot(x, s["valid_mae_openaq_strict"], "-o", color="#1d4ed8", linewidth=2.2, markersize=6.0, label="Valid MAE (openaq_strict)")
    ax.scatter([best_idx], [s.loc[best_idx, "valid_mae_openaq_strict"]], color="#dc2626", s=65, zorder=5)
    ax.axvline(best_idx, color="#dc2626", linestyle=":", linewidth=1.3, label=f"Best: mcs={best_mcs} ({s.loc[best_idx, 'valid_mae_openaq_strict']:.4f})")

    configure_plot_axes(ax, s["valid_mae_openaq_strict"].tolist(), pad_bottom_frac=0.16, pad_top_frac=0.24)
    span_b = ax.get_ylim()[1] - ax.get_ylim()[0]
    for i, v in enumerate(s["valid_mae_openaq_strict"]):
        ax.text(
            i,
            v + 0.05 * span_b,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color="#1d4ed8",
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.set_xlabel("min_child_samples", fontsize=9.5)
    ax.set_ylabel("Valid MAE openaq_strict (ug/m3)", fontsize=9.5)
    ax.set_title("B. Zoom Valid MAE (openaq_strict)", fontsize=10.2, fontweight="bold")
    ax.legend(fontsize=8.0, loc="best", frameon=True, facecolor="white")

    plt.suptitle(
        f"Staged Tuning Buoc 2: Quet min_child_samples (Best={best_mcs})",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_two_panel_train_valid(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    param_a: str,
    param_b: str,
    title_a: str,
    title_b: str,
    suptitle: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=DPI)
    fig.patch.set_facecolor("white")

    for ax, df_in, pname, title in [
        (axes[0], df_a, param_a, title_a),
        (axes[1], df_b, param_b, title_b),
    ]:
        s = df_in.sort_values("param_value").reset_index(drop=True)
        x = np.arange(len(s))
        labels = [f"{v:g}" for v in s["param_value"]]

        ax.plot(x, s["train_mae_openaq_strict"], "--o", color="#2563eb", linewidth=1.9, markersize=5.5, label="Train MAE (openaq_strict)")
        ax.plot(x, s["valid_mae_openaq_strict"], "-s", color="#0f766e", linewidth=2.2, markersize=6.0, label="Valid MAE (openaq_strict)")

        best_idx = int(s["valid_mae_openaq_strict"].idxmin())
        best_val = float(s.loc[best_idx, "param_value"])
        best_mae = float(s.loc[best_idx, "valid_mae_openaq_strict"])
        ax.scatter([best_idx], [best_mae], color="#dc2626", s=65, zorder=5)
        ax.axvline(best_idx, color="#dc2626", linestyle=":", linewidth=1.3, label=f"Best: {pname}={best_val:g} ({best_mae:.4f})")

        configure_plot_axes(ax, np.concatenate([s["train_mae_openaq_strict"], s["valid_mae_openaq_strict"]]), pad_bottom_frac=0.18, pad_top_frac=0.25)
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        for i, v in enumerate(s["valid_mae_openaq_strict"]):
            ax.text(
                i,
                v + 0.035 * span,
                f"{v:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#0f766e",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75),
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.0)
        ax.set_xlabel(pname, fontsize=9.5)
        ax.set_ylabel("MAE openaq_strict (ug/m3)", fontsize=9.5)
        ax.set_title(title, fontsize=10.2, fontweight="bold")
        ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="white")

    plt.suptitle(suptitle, fontsize=11.0, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig7_learning_curves(
    step5_df: pd.DataFrame,
    curves: Dict[float, Dict[str, Any]],
    best_lr: float,
    out_path: Path,
) -> None:
    lrs = step5_df["learning_rate"].tolist()
    fig, axes = plt.subplots(1, len(lrs), figsize=(14.4, 4.9), dpi=DPI, sharey=True)
    if len(lrs) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")

    all_y: List[float] = []
    for lr in lrs:
        c = curves[float(lr)]
        all_y.extend(c["valid_strict_metric"].tolist())
        all_y.extend(c["train_sample_mae_strict"].tolist())

    for ax, lr in zip(axes, lrs):
        c = curves[float(lr)]
        row = step5_df[np.isclose(step5_df["learning_rate"], lr)].iloc[0]
        best_it = int(row["best_iteration"])
        va_mae = float(row["valid_mae_openaq_strict"])
        fit_sec = float(row["fit_time_sec"])

        ax.plot(c["train_sample_iters"], c["train_sample_mae_strict"], "--o", color="#2563eb", linewidth=1.6, markersize=2.6, label="Train MAE (openaq_strict)")
        ax.plot(c["valid_strict_iters"], c["valid_strict_metric"], "-", color="#0f766e", linewidth=2.0, label="Valid MAE (openaq_strict)")
        ax.axvline(best_it, color="#dc2626", linestyle=":", linewidth=1.5, label=f"best_iter={best_it}\nValid strict={va_mae:.4f} | fit={fit_sec:.2f}s")
        if 1 <= best_it <= len(c["valid_strict_metric"]):
            ax.scatter([best_it], [c["valid_strict_metric"][best_it - 1]], color="#dc2626", s=45, zorder=5)

        configure_plot_axes(ax, all_y, pad_bottom_frac=0.15, pad_top_frac=0.18)
        tag = " [BEST]" if np.isclose(lr, best_lr) else ""
        ax.set_xlabel("Iteration (so cay)", fontsize=9.5)
        ax.set_title(f"learning_rate = {lr:g}{tag}", fontsize=10.3, fontweight="bold")
        ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    axes[0].set_ylabel("MAE / L1 openaq_strict (ug/m3)", fontsize=9.5)
    plt.suptitle(
        f"Staged Tuning Buoc 5: Learning Curve theo learning_rate (n_estimators=5000, ES=80, Best lr={best_lr:g})",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    CLEAN_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    CLEAN_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, _ = prepare_train_valid(data_dir=DEFAULT_DATA_DIR, lag_reanalysis_hours=0)
    strict_mask = get_eval_masks(valid_df)["openaq_strict"]
    y_va = valid_df["target_next"].to_numpy(dtype=float)
    y_b0 = valid_df["pm25_now"].to_numpy(dtype=float)
    b0_strict = regression_metrics(y_va[strict_mask], y_b0[strict_mask])["mae"]
    b0_all = regression_metrics(y_va, y_b0)["mae"]
    feats_g15 = FEATURE_SETS["g1_5"]

    print("=== V3-CLEAN SCRIPT 2: LIGHTGBM & STAGED TUNING (VALID-ONLY) ===")
    print(f"[B0 Persistence] valid_strict={b0_strict:.4f} | valid_all={b0_all:.4f}")

    # 1. Problem-framing ablation (g1_5, n_estimators=3000, ES=50 on Valid openaq_strict)
    ab_rows: List[Dict[str, Any]] = []
    for tmode, obj, ov in [
        ("direct", "regression_l1", {"n_estimators": 3000}),
        ("residual", "regression_l1", {"n_estimators": 3000}),
        ("residual", "huber", {"n_estimators": 3000, "alpha": 5.0}),
        ("residual", "regression", {"n_estimators": 3000}),
    ]:
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, tmode, obj, ov, early_stopping_rounds=50, b0_strict=b0_strict, b0_all=b0_all
        )
        ab_rows.append(rec)
        print(
            f"[Ablation {tmode:8s}/{obj:13s}] strict_mae={rec['valid_mae_openaq_strict']:.4f} | "
            f"all_mae={rec['valid_mae_all']:.4f} | best_iter={rec['best_iteration']}"
        )
    pd.DataFrame(ab_rows).to_csv(CLEAN_REPORTS_DIR / "lgbm_ablation_setup.csv", index=False, encoding="utf-8")

    # 2. LightGBM_V1_f4 + 5 feature groups (residual, L1, n_estimators=2000, ES=50)
    f4_model, f4_rec, _, _ = fit_eval_lgbm_clean(
        train_df, valid_df, FEATURE_SETS["f4"], "residual", "regression_l1", {}, 50, b0_strict, b0_all, n_time_runs=3
    )
    f4_model.booster_.save_model(str(CLEAN_MODELS_DIR / "lgbm_v1_f4.txt"), num_iteration=f4_rec["best_iteration"])
    print(
        f"[Saved LightGBM_V1_f4] strict_mae={f4_rec['valid_mae_openaq_strict']:.4f} | "
        f"all_mae={f4_rec['valid_mae_all']:.4f} | best_iter={f4_rec['best_iteration']}"
    )

    grp_rows: List[Dict[str, Any]] = [{"feature_set": "f4", **f4_rec}]
    for fs in ["g1", "g1_2", "g1_3", "g1_4", "g1_5"]:
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, FEATURE_SETS[fs], "residual", "regression_l1", {}, 50, b0_strict, b0_all
        )
        grp_rows.append({"feature_set": fs, **rec})
        print(
            f"[Group {fs:4s} p={len(FEATURE_SETS[fs]):2d}] strict_mae={rec['valid_mae_openaq_strict']:.4f} | "
            f"all_mae={rec['valid_mae_all']:.4f} | best_iter={rec['best_iteration']}"
        )

    grp_df = pd.DataFrame(grp_rows)
    grp_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_feature_groups.csv", index=False, encoding="utf-8")
    ridge_grp_df = pd.read_csv(CLEAN_REPORTS_DIR / "v1_ridge_groups_tuned.csv")
    _plot_fig4_groups(
        ridge_grp_df,
        grp_df[grp_df["feature_set"].isin(["g1", "g1_2", "g1_3", "g1_4", "g1_5"])],
        b0_strict,
        b0_all,
        CLEAN_REPORTS_DIR / "fig4_ridge_vs_lgbm_groups.png",
    )

    # 3. Staged Tuning 5 steps (strictly argmin valid_mae_openaq_strict, NO boundary expansion)
    locked: Dict[str, Any] = {}

    # Step 1: max_depth x num_leaves
    s1_rows: List[Dict[str, Any]] = []
    for d in [3, 4, 5, 6, 7, 8, -1]:
        for lv in [7, 15, 31, 47, 63]:
            if d != -1 and lv > (2 ** d):
                continue
            ov = {**locked, "max_depth": d, "num_leaves": lv, "n_estimators": 2000}
            _, rec, _, _ = fit_eval_lgbm_clean(
                train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 50, b0_strict, b0_all
            )
            s1_rows.append(rec)
    s1_df = pd.DataFrame(s1_rows)
    s1_best = s1_df.loc[s1_df["valid_mae_openaq_strict"].idxmin()]
    locked["max_depth"] = int(s1_best["max_depth"])
    locked["num_leaves"] = int(s1_best["num_leaves"])
    s1_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step1_depth_leaves.csv", index=False, encoding="utf-8")
    _plot_fig5_heatmap(s1_df, locked["max_depth"], locked["num_leaves"], CLEAN_REPORTS_DIR / "fig5_lgbm_step1_heatmap.png")
    print(f"[Step 1 Best] max_depth={locked['max_depth']}, num_leaves={locked['num_leaves']} | strict={s1_best['valid_mae_openaq_strict']:.4f}")

    # Step 2: min_child_samples
    s2_rows: List[Dict[str, Any]] = []
    for mcs in [10, 20, 30, 50, 80, 120, 200]:
        ov = {**locked, "min_child_samples": mcs, "n_estimators": 2000}
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 50, b0_strict, b0_all
        )
        s2_rows.append(rec)
    s2_df = pd.DataFrame(s2_rows)
    s2_best = s2_df.loc[s2_df["valid_mae_openaq_strict"].idxmin()]
    locked["min_child_samples"] = int(s2_best["min_child_samples"])
    s2_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step2_min_child.csv", index=False, encoding="utf-8")
    _plot_fig6a_min_child(s2_df, locked["min_child_samples"], CLEAN_REPORTS_DIR / "fig6a_lgbm_step2_min_child.png")
    print(f"[Step 2 Best] min_child_samples={locked['min_child_samples']} | strict={s2_best['valid_mae_openaq_strict']:.4f}")

    # Step 3a: colsample_bytree, Step 3b: subsample
    s3a_rows: List[Dict[str, Any]] = []
    for cs in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        ov = {**locked, "colsample_bytree": cs, "subsample": 1.0, "subsample_freq": 0, "n_estimators": 2000}
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 50, b0_strict, b0_all
        )
        rec["param_value"] = cs
        s3a_rows.append(rec)
    s3a_df = pd.DataFrame(s3a_rows)
    s3a_best = s3a_df.loc[s3a_df["valid_mae_openaq_strict"].idxmin()]
    locked["colsample_bytree"] = float(s3a_best["param_value"])
    s3a_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step3a_colsample.csv", index=False, encoding="utf-8")

    s3b_rows: List[Dict[str, Any]] = []
    for ss in [0.6, 0.7, 0.8, 0.9, 1.0]:
        ssf = 1 if ss < 1.0 else 0
        ov = {**locked, "subsample": ss, "subsample_freq": ssf, "n_estimators": 2000}
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 50, b0_strict, b0_all
        )
        rec["param_value"] = ss
        s3b_rows.append(rec)
    s3b_df = pd.DataFrame(s3b_rows)
    s3b_best = s3b_df.loc[s3b_df["valid_mae_openaq_strict"].idxmin()]
    locked["subsample"] = float(s3b_best["param_value"])
    locked["subsample_freq"] = 1 if locked["subsample"] < 1.0 else 0
    s3b_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step3b_subsample.csv", index=False, encoding="utf-8")
    _plot_two_panel_train_valid(
        s3a_df,
        s3b_df,
        "colsample_bytree",
        "subsample",
        "A. Buoc 3a: Quet colsample_bytree (subsample=1.0)",
        f"B. Buoc 3b: Quet subsample (colsample={locked['colsample_bytree']:g})",
        f"Staged Tuning Buoc 3: Sampling (colsample={locked['colsample_bytree']:g}, subsample={locked['subsample']:g})",
        CLEAN_REPORTS_DIR / "fig6b_lgbm_step3_sampling.png",
    )
    print(f"[Step 3 Best] colsample={locked['colsample_bytree']:g}, subsample={locked['subsample']:g} (freq={locked['subsample_freq']}) | strict={s3b_best['valid_mae_openaq_strict']:.4f}")

    # Step 4a: reg_lambda, Step 4b: reg_alpha
    s4a_rows: List[Dict[str, Any]] = []
    for rl in [0.0, 0.1, 0.5, 1.0, 5.0, 10.0, 20.0]:
        ov = {**locked, "reg_lambda": rl, "reg_alpha": 0.0, "n_estimators": 2000}
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 50, b0_strict, b0_all
        )
        rec["param_value"] = rl
        s4a_rows.append(rec)
    s4a_df = pd.DataFrame(s4a_rows)
    s4a_best = s4a_df.loc[s4a_df["valid_mae_openaq_strict"].idxmin()]
    locked["reg_lambda"] = float(s4a_best["param_value"])
    s4a_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step4a_reg_lambda.csv", index=False, encoding="utf-8")

    s4b_rows: List[Dict[str, Any]] = []
    for ra in [0.0, 0.1, 0.5, 1.0, 5.0, 10.0]:
        ov = {**locked, "reg_alpha": ra, "n_estimators": 2000}
        _, rec, _, _ = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 50, b0_strict, b0_all
        )
        rec["param_value"] = ra
        s4b_rows.append(rec)
    s4b_df = pd.DataFrame(s4b_rows)
    s4b_best = s4b_df.loc[s4b_df["valid_mae_openaq_strict"].idxmin()]
    locked["reg_alpha"] = float(s4b_best["param_value"])
    s4b_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step4b_reg_alpha.csv", index=False, encoding="utf-8")
    _plot_two_panel_train_valid(
        s4a_df,
        s4b_df,
        "reg_lambda",
        "reg_alpha",
        "A. Buoc 4a: Quet reg_lambda (reg_alpha=0.0)",
        f"B. Buoc 4b: Quet reg_alpha (reg_lambda={locked['reg_lambda']:g})",
        f"Staged Tuning Buoc 4: Regularization (reg_lambda={locked['reg_lambda']:g}, reg_alpha={locked['reg_alpha']:g})",
        CLEAN_REPORTS_DIR / "fig6c_lgbm_step4_regularization.png",
    )
    print(f"[Step 4 Best] reg_lambda={locked['reg_lambda']:g}, reg_alpha={locked['reg_alpha']:g} | strict={s4b_best['valid_mae_openaq_strict']:.4f}")

    # Step 5: learning_rate (n_estimators=5000, early_stopping=80)
    s5_rows: List[Dict[str, Any]] = []
    s5_curves: Dict[float, Dict[str, Any]] = {}
    for lr in [0.05, 0.03, 0.01]:
        ov = {**locked, "learning_rate": lr, "n_estimators": 5000}
        _, rec, _, curve = fit_eval_lgbm_clean(
            train_df, valid_df, feats_g15, "residual", "regression_l1", ov, 80, b0_strict, b0_all, n_time_runs=1, record_curve=True
        )
        s5_rows.append(rec)
        s5_curves[lr] = curve
        print(
            f"[Step 5 lr={lr:g}] best_iter={rec['best_iteration']} | "
            f"strict_mae={rec['valid_mae_openaq_strict']:.4f} | all_mae={rec['valid_mae_all']:.4f}"
        )

    s5_df = pd.DataFrame(s5_rows)
    s5_best = s5_df.loc[s5_df["valid_mae_openaq_strict"].idxmin()]
    best_lr = float(s5_best["learning_rate"])
    locked["learning_rate"] = best_lr
    locked["n_estimators"] = 5000
    s5_df.to_csv(CLEAN_REPORTS_DIR / "lgbm_step5_lr.csv", index=False, encoding="utf-8")
    _plot_fig7_learning_curves(s5_df, s5_curves, best_lr, CLEAN_REPORTS_DIR / "fig7_lgbm_step5_learning_curve.png")

    # Fit & time final LightGBM_V3_g1_5 (n_time_runs=3) and save model + config
    final_model, final_rec, _, _ = fit_eval_lgbm_clean(
        train_df, valid_df, feats_g15, "residual", "regression_l1", locked, 80, b0_strict, b0_all, n_time_runs=3
    )
    final_model.booster_.save_model(str(CLEAN_MODELS_DIR / "lgbm_v3_g1_5.txt"), num_iteration=final_rec["best_iteration"])

    best_config = {
        "feature_set": "g1_5",
        "n_features": len(feats_g15),
        "target_mode": "residual",
        "objective": "regression_l1",
        "params": {**BASE_PARAMS, **locked},
        "early_stopping_rounds": 80,
        "early_stopping_scope": "valid_openaq_strict",
        "best_iteration": int(final_rec["best_iteration"]),
        "fit_time_sec_3runs": float(final_rec["fit_time_sec"]),
        "valid_mae_openaq_strict": float(final_rec["valid_mae_openaq_strict"]),
        "valid_mae_all": float(final_rec["valid_mae_all"]),
        "lightgbm_v1_f4_fit_time_sec_3runs": float(f4_rec["fit_time_sec"]),
        "lightgbm_v1_f4_best_iteration": int(f4_rec["best_iteration"]),
    }
    (CLEAN_REPORTS_DIR / "lgbm_v3_best_config.json").write_text(json.dumps(best_config, indent=2), encoding="utf-8")

    # Build valid_summary_5models.csv
    lin_meta = json.loads((CLEAN_MODELS_DIR / "clean_linear_meta.json").read_text(encoding="utf-8"))
    models_valid = [
        ("B0_Persistence", lin_meta["b0_persistence_valid"]),
        ("V1_Linear_f4", lin_meta["v1_linear_f4_valid"]),
        ("LightGBM_V1_f4", f4_rec),
        ("Ridge_V2_g1_5", lin_meta["ridge_v2_g1_5_valid"]),
        ("LightGBM_V3_g1_5", final_rec),
    ]
    summary_rows: List[Dict[str, Any]] = []
    for scope_key, scope_label in [("openaq_strict", "openaq_strict"), ("all", "all_sources")]:
        for mname, mrec in models_valid:
            summary_rows.append(
                {
                    "model": mname,
                    "eval_scope": scope_label,
                    "n_samples": int(mrec[f"valid_n_{scope_key}"]),
                    "mae": float(mrec[f"valid_mae_{scope_key}"]),
                    "rmse": float(mrec[f"valid_rmse_{scope_key}"]),
                    "bias": float(mrec[f"valid_bias_{scope_key}"]),
                    "mae_ge_50": float(mrec[f"valid_mae_ge_50_{scope_key}"]),
                    "r2": float(mrec[f"valid_r2_{scope_key}"]),
                    "skill_vs_b0": float(mrec[f"valid_skill_{scope_key}"]),
                    "fit_time_sec": float(mrec["fit_time_sec"]),
                }
            )
    pd.DataFrame(summary_rows).to_csv(CLEAN_REPORTS_DIR / "valid_summary_5models.csv", index=False, encoding="utf-8")
    print("=== V3-CLEAN SCRIPT 2 COMPLETE ===")


if __name__ == "__main__":
    main()

