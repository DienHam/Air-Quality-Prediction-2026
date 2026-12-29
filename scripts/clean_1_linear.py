"""Clean Script 1 (Valid-Only): Linear (OLS) & Ridge experiments for V3-Clean.

Enforces:
- Test split is strictly locked (`load_split("test")` raises AssertionError).
- Single selection metric: `argmin valid_mae_openaq_strict`.
- No overfit_gap anywhere; separate train_mae and valid_mae only.
- Fixed grid (no boundary expansion), random_state=42, clip(min=0.0), 300 dpi plots.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
N_TIME_RUNS = 3

PROGRESSION_SETS = ["f3", "f4", "f5", "f6", "g1", "g1_2", "g1_3", "g1_4", "g1_5"]
RIDGE_GROUP_SETS = ["g1", "g1_2", "g1_3", "g1_4", "g1_5"]
ALPHA_COARSE_GRID = [0.0] + list(np.logspace(-4, 4, 33))
ALPHA_GROUP_GRID = [0.0] + list(np.logspace(-4, 4, 17))


def _make_pipe(alpha: float) -> Pipeline:
    est = LinearRegression() if float(alpha) == 0.0 else Ridge(alpha=float(alpha))
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", est),
        ]
    )


def _predict_pipe(pipe: Pipeline, df: pd.DataFrame, features: List[str], target_mode: str) -> np.ndarray:
    raw = pipe.predict(df[features])
    if target_mode == "direct":
        pred = raw
    elif target_mode == "residual":
        pred = df["pm25_now"].to_numpy(dtype=float) + raw
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")
    return np.clip(pred, CLIP_MIN, None)


def _fit_and_eval(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: List[str],
    alpha: float,
    target_mode: str,
    b0_strict: float,
    b0_all: float,
    n_time_runs: int = 1,
) -> Tuple[Pipeline, Dict[str, Any]]:
    X_tr = train_df[features]
    if target_mode == "direct":
        y_tr_fit = train_df["target_next"].to_numpy(dtype=float)
    elif target_mode == "residual":
        y_tr_fit = (train_df["target_next"] - train_df["pm25_now"]).to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    times: List[float] = []
    pipe: Pipeline | None = None
    for _ in range(max(1, n_time_runs)):
        p = _make_pipe(alpha)
        t0 = time.perf_counter()
        p.fit(X_tr, y_tr_fit)
        times.append(time.perf_counter() - t0)
        pipe = p
    assert pipe is not None

    pred_tr = _predict_pipe(pipe, train_df, features, target_mode)
    pred_va = _predict_pipe(pipe, valid_df, features, target_mode)

    tr_strict_mask = get_eval_masks(train_df)["openaq_strict"]
    y_tr_true = train_df["target_next"].to_numpy(dtype=float)
    tr_mae_strict = regression_metrics(y_tr_true[tr_strict_mask], pred_tr[tr_strict_mask])["mae"]
    tr_mae_all = regression_metrics(y_tr_true, pred_tr)["mae"]

    dual = evaluate_valid_dual(valid_df, pred_va, b0_strict, b0_all)
    rec = {
        "train_n": int(len(train_df)),
        "train_mae_openaq_strict": tr_mae_strict,
        "train_mae_all": tr_mae_all,
        **dual,
        "fit_time_sec": float(np.mean(times)),
    }
    return pipe, rec


def _plot_fig1_progression(
    prog_df: pd.DataFrame,
    b0_strict: float,
    b0_all: float,
    out_path: Path,
) -> None:
    order = PROGRESSION_SETS
    x = np.arange(len(order))

    ols = prog_df[prog_df["model"] == "LinearRegression"].set_index("feature_set").reindex(order)
    rdg = prog_df[prog_df["model"] == "Ridge"].set_index("feature_set").reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=DPI)
    fig.patch.set_facecolor("white")

    panels = [
        ("valid_mae_openaq_strict", b0_strict, "A. Valid MAE openaq_strict (Primary)"),
        ("valid_mae_all", b0_all, "B. Valid MAE all_sources (Secondary)"),
    ]

    for ax, (col, b0_ref, title) in zip(axes, panels):
        ols_vals = ols[col].to_numpy(dtype=float)
        rdg_vals = rdg[col].to_numpy(dtype=float)

        ax.plot(x, ols_vals, "-o", color="#2563eb", linewidth=2.0, markersize=5.8, label="LinearRegression (OLS, direct)")
        ax.plot(x, rdg_vals, "--s", color="#0f766e", linewidth=2.0, markersize=5.4, label="Ridge (alpha=1.0, direct)")
        ax.axhline(b0_ref, color="#b91c1c", linestyle=":", linewidth=1.4, label=f"B0 Persistence ({b0_ref:.3f})")

        y_collect = np.concatenate([ols_vals, rdg_vals, [b0_ref]])
        configure_plot_axes(ax, y_collect, pad_bottom_frac=0.18, pad_top_frac=0.18)
        span = ax.get_ylim()[1] - ax.get_ylim()[0]

        for idx, val in enumerate(rdg_vals):
            if not np.isnan(val):
                va = "bottom" if val >= b0_ref else "top"
                dy = 0.025 * span if va == "bottom" else -0.028 * span
                ax.text(
                    idx,
                    val + dy,
                    f"{val:.3f}",
                    ha="center",
                    va=va,
                    fontsize=7.6,
                    color="#0f172a",
                    bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.7),
                )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{fs}\n(p={int(ols.loc[fs, 'n_features'])})" for fs in order], fontsize=8.4)
        ax.set_ylabel("Valid MAE (ug/m3)", fontsize=9.5)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="white")

    plt.suptitle(
        "Thi nghiem 3A: So sanh Valid MAE cua Linear vs Ridge qua 9 moc f3 -> g1_5 (direct)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig2_validation_curve(
    coarse_df: pd.DataFrame,
    b0_strict: float,
    out_path: Path,
) -> None:
    fsets = ["f4", "g1_5"]
    fig, axes = plt.subplots(1, len(fsets), figsize=(13.2, 5.0), dpi=DPI)
    fig.patch.set_facecolor("white")

    styles = [
        ("direct", "train_mae_openaq_strict", "--", "#93c5fd", "Train MAE strict (direct)"),
        ("direct", "valid_mae_openaq_strict", "-", "#2563eb", "Valid MAE strict (direct)"),
        ("residual", "train_mae_openaq_strict", "--", "#5eead4", "Train MAE strict (residual)"),
        ("residual", "valid_mae_openaq_strict", "-", "#0f766e", "Valid MAE strict (residual)"),
    ]

    for ax, fs in zip(axes, fsets):
        sub_fs = coarse_df[(coarse_df["feature_set"] == fs) & (coarse_df["alpha"] > 0)].copy()
        y_collect: List[float] = [b0_strict]
        for tmode, col, ls, color, label in styles:
            s = sub_fs[sub_fs["target_mode"] == tmode].sort_values("alpha")
            ax.plot(
                np.log10(s["alpha"]),
                s[col],
                linestyle=ls,
                color=color,
                linewidth=1.9,
                marker="o",
                markersize=3.0,
                label=label,
            )
            y_collect.extend(s[col].tolist())

        ols_res = coarse_df[(coarse_df["feature_set"] == fs) & (coarse_df["alpha"] == 0.0) & (coarse_df["target_mode"] == "residual")]
        if len(ols_res) > 0:
            v0 = float(ols_res["valid_mae_openaq_strict"].iloc[0])
            ax.axhline(v0, color="#64748b", linestyle="-.", linewidth=1.0, alpha=0.8, label=f"OLS alpha=0 ({v0:.4f})")
            y_collect.append(v0)

        ax.axhline(b0_strict, color="#b91c1c", linestyle=":", linewidth=1.3, label=f"B0 strict ({b0_strict:.4f})")
        configure_plot_axes(ax, y_collect, pad_bottom_frac=0.16, pad_top_frac=0.22)
        ax.set_xlabel("log10(alpha)", fontsize=9.5)
        ax.set_ylabel("MAE openaq_strict (ug/m3)", fontsize=9.5)
        ax.set_title(
            f"Validation Curve - Ridge tren {fs} (p={int(sub_fs['n_features'].iloc[0])})",
            fontsize=10.3,
            fontweight="bold",
        )
        ax.legend(fontsize=7.8, loc="best", frameon=True, facecolor="white")

    plt.suptitle(
        "Thi nghiem 3B: Quet tho Ridge alpha trong [10^-4, 10^4] (direct vs residual, openaq_strict)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig3_alpha_zoom(
    fine_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fsets = ["f4", "g1_5"]
    fig, axes = plt.subplots(1, len(fsets), figsize=(13.0, 4.8), dpi=DPI)
    fig.patch.set_facecolor("white")

    for ax, fs in zip(axes, fsets):
        sub = fine_df[(fine_df["feature_set"] == fs) & (fine_df["target_mode"] == "residual")].copy()
        sub = sub.sort_values("alpha").reset_index(drop=True)
        best_row = sub.loc[sub["valid_mae_openaq_strict"].idxmin()]
        alpha_star = float(best_row["alpha"])
        mae_star = float(best_row["valid_mae_openaq_strict"])

        pos = sub[sub["alpha"] > 0].copy()
        if len(pos) > 0:
            x_vals = np.log10(pos["alpha"].to_numpy(dtype=float))
            y_vals = pos["valid_mae_openaq_strict"].to_numpy(dtype=float)
            ax.plot(x_vals, y_vals, "-o", color="#0f766e", linewidth=2.0, markersize=4.5, label="Valid MAE strict (residual)")
            x_star = np.log10(alpha_star) if alpha_star > 0 else x_vals[0]
            ax.set_xlabel("log10(alpha)", fontsize=9.5)
        else:
            x_vals = sub["alpha"].to_numpy(dtype=float)
            y_vals = sub["valid_mae_openaq_strict"].to_numpy(dtype=float)
            ax.plot(x_vals, y_vals, "-o", color="#0f766e", linewidth=2.0, markersize=4.5, label="Valid MAE strict (residual)")
            x_star = alpha_star
            ax.set_xlabel("alpha", fontsize=9.5)

        zero_row = sub[sub["alpha"] == 0.0]
        if len(zero_row) > 0:
            v0 = float(zero_row["valid_mae_openaq_strict"].iloc[0])
            ax.axhline(v0, color="#64748b", linestyle="-.", linewidth=1.1, label=f"OLS alpha=0 ({v0:.4f})")

        ax.axvline(x_star, color="#b91c1c", linestyle="--", linewidth=1.5, label=f"alpha*={alpha_star:.4g} ({mae_star:.4f})")
        ax.scatter([x_star], [mae_star], color="#b91c1c", s=55, zorder=5)
        configure_plot_axes(ax, sub["valid_mae_openaq_strict"].tolist(), pad_bottom_frac=0.18, pad_top_frac=0.24)
        ax.set_ylabel("Valid MAE openaq_strict (ug/m3)", fontsize=9.5)
        ax.set_title(f"Zoom-in alpha_best - {fs} (residual, openaq_strict)", fontsize=10.3, fontweight="bold")
        ax.legend(fontsize=8.0, loc="best", frameon=True, facecolor="white")

    plt.suptitle(
        "Thi nghiem 3B: Quet min alpha quanh day alpha_best tren Valid openaq_strict",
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

    train_df, valid_df, meta = prepare_train_valid(data_dir=DEFAULT_DATA_DIR, lag_reanalysis_hours=0)
    strict_mask = get_eval_masks(valid_df)["openaq_strict"]
    y_va = valid_df["target_next"].to_numpy(dtype=float)
    y_b0 = valid_df["pm25_now"].to_numpy(dtype=float)
    b0_strict = regression_metrics(y_va[strict_mask], y_b0[strict_mask])["mae"]
    b0_all = regression_metrics(y_va, y_b0)["mae"]

    print("=== V3-CLEAN SCRIPT 1: LINEAR & RIDGE (VALID-ONLY) ===")
    print(f"[Data] Train={len(train_df)}, Valid={len(valid_df)}, Valid_openaq_strict={int(strict_mask.sum())}")
    print(f"[B0 Persistence] valid_strict={b0_strict:.4f} | valid_all={b0_all:.4f}")

    # 1. Exp 3A: direct mode across f3..g1_5
    prog_rows: List[Dict[str, Any]] = []
    v1_f4_rec: Dict[str, Any] = {}
    for fs in PROGRESSION_SETS:
        feats = FEATURE_SETS[fs]
        for est_name, alpha_val in [("LinearRegression", 0.0), ("Ridge", 1.0)]:
            pipe, rec = _fit_and_eval(
                train_df, valid_df, feats, alpha_val, "direct", b0_strict, b0_all, n_time_runs=N_TIME_RUNS
            )
            row = {
                "feature_set": fs,
                "n_features": len(feats),
                "model": est_name,
                "alpha": alpha_val,
                "target_mode": "direct",
                **rec,
            }
            prog_rows.append(row)
            if fs == "f4" and est_name == "LinearRegression":
                joblib.dump(pipe, CLEAN_MODELS_DIR / "v1_linear_f4.joblib")
                v1_f4_rec = row

    prog_df = pd.DataFrame(prog_rows)
    prog_df.to_csv(CLEAN_REPORTS_DIR / "v1_feature_progression.csv", index=False, encoding="utf-8")
    _plot_fig1_progression(prog_df, b0_strict, b0_all, CLEAN_REPORTS_DIR / "fig1_v1_feature_progression.png")
    print(
        f"[Exp 3A Saved] V1_Linear_f4 valid_strict={v1_f4_rec['valid_mae_openaq_strict']:.4f} | "
        f"valid_all={v1_f4_rec['valid_mae_all']:.4f}"
    )

    # 2. Exp 3B: coarse & fine Ridge alpha scan (select on openaq_strict, NO boundary expansion)
    coarse_rows: List[Dict[str, Any]] = []
    fine_rows: List[Dict[str, Any]] = []
    best_alphas: Dict[str, float] = {}
    ridge_v2_rec: Dict[str, Any] = {}

    for fs in ["f4", "g1_5"]:
        feats = FEATURE_SETS[fs]
        for tmode in ["direct", "residual"]:
            c_local: List[Dict[str, Any]] = []
            for a in ALPHA_COARSE_GRID:
                _, rec = _fit_and_eval(
                    train_df, valid_df, feats, float(a), tmode, b0_strict, b0_all, n_time_runs=1
                )
                row = {
                    "feature_set": fs,
                    "n_features": len(feats),
                    "target_mode": tmode,
                    "alpha": float(a),
                    "model": "LinearRegression" if float(a) == 0.0 else "Ridge",
                    **rec,
                }
                coarse_rows.append(row)
                c_local.append(row)

            c_df_local = pd.DataFrame(c_local)
            a_coarse = float(c_df_local.loc[c_df_local["valid_mae_openaq_strict"].idxmin(), "alpha"])

            if a_coarse == 0.0:
                fine_alphas = [0.0] + list(np.logspace(-7, -3, 29))
            else:
                lo = max(1e-7, a_coarse / 10.0)
                hi = min(1e4, a_coarse * 10.0)
                fine_alphas = list(np.logspace(np.log10(lo), np.log10(hi), 30))

            f_local: List[Dict[str, Any]] = []
            for a in fine_alphas:
                _, rec = _fit_and_eval(
                    train_df, valid_df, feats, float(a), tmode, b0_strict, b0_all, n_time_runs=1
                )
                row = {
                    "feature_set": fs,
                    "n_features": len(feats),
                    "target_mode": tmode,
                    "alpha": float(a),
                    "model": "LinearRegression" if float(a) == 0.0 else "Ridge",
                    **rec,
                }
                fine_rows.append(row)
                f_local.append(row)

            f_df_local = pd.DataFrame(f_local)
            best_row = f_df_local.loc[f_df_local["valid_mae_openaq_strict"].idxmin()]
            a_star = float(best_row["alpha"])
            best_alphas[f"{fs}_{tmode}"] = a_star
            print(
                f"[Exp 3B {fs}/{tmode}] alpha*={a_star:.6g} | "
                f"valid_strict={best_row['valid_mae_openaq_strict']:.4f} | valid_all={best_row['valid_mae_all']:.4f}"
            )

            if fs == "g1_5" and tmode == "residual":
                pipe_r2, rec_r2 = _fit_and_eval(
                    train_df, valid_df, feats, a_star, "residual", b0_strict, b0_all, n_time_runs=N_TIME_RUNS
                )
                joblib.dump(pipe_r2, CLEAN_MODELS_DIR / "ridge_v2_g1_5.joblib")
                ridge_v2_rec = {"feature_set": "g1_5", "n_features": len(feats), "alpha": a_star, "target_mode": "residual", **rec_r2}

    coarse_df = pd.DataFrame(coarse_rows)
    fine_df = pd.DataFrame(fine_rows)
    coarse_df.to_csv(CLEAN_REPORTS_DIR / "v1_ridge_alpha_coarse.csv", index=False, encoding="utf-8")
    fine_df.to_csv(CLEAN_REPORTS_DIR / "v1_ridge_alpha_fine.csv", index=False, encoding="utf-8")
    _plot_fig2_validation_curve(coarse_df, b0_strict, CLEAN_REPORTS_DIR / "fig2_ridge_validation_curve.png")
    _plot_fig3_alpha_zoom(fine_df, CLEAN_REPORTS_DIR / "fig3_ridge_alpha_zoom.png")

    # 3. Per-group tuned Ridge (g1..g1_5, residual) for fair fig4 comparison
    grp_rows: List[Dict[str, Any]] = []
    for fs in RIDGE_GROUP_SETS:
        feats = FEATURE_SETS[fs]
        cand_rows: List[Dict[str, Any]] = []
        for a in ALPHA_GROUP_GRID:
            _, rec = _fit_and_eval(
                train_df, valid_df, feats, float(a), "residual", b0_strict, b0_all, n_time_runs=1
            )
            cand_rows.append({"feature_set": fs, "n_features": len(feats), "alpha": float(a), "target_mode": "residual", **rec})
        cdf = pd.DataFrame(cand_rows)
        best_r = cdf.loc[cdf["valid_mae_openaq_strict"].idxmin()].to_dict()
        grp_rows.append(best_r)
        print(
            f"[Group Tuned {fs:4s}] alpha*={best_r['alpha']:8.4g} | "
            f"valid_strict={best_r['valid_mae_openaq_strict']:.4f} | valid_all={best_r['valid_mae_all']:.4f}"
        )

    pd.DataFrame(grp_rows).to_csv(CLEAN_REPORTS_DIR / "v1_ridge_groups_tuned.csv", index=False, encoding="utf-8")

    # Save metadata for Script 2 & Script 3
    b0_dual = evaluate_valid_dual(valid_df, y_b0, b0_strict, b0_all)
    meta_out = {
        "b0_persistence_valid": {**b0_dual, "fit_time_sec": 0.0},
        "v1_linear_f4_valid": v1_f4_rec,
        "ridge_v2_g1_5_valid": ridge_v2_rec,
        "best_alphas": best_alphas,
    }
    (CLEAN_MODELS_DIR / "clean_linear_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print("=== V3-CLEAN SCRIPT 1 COMPLETE ===")


if __name__ == "__main__":
    main()

