"""exp_extra_checks.py

Run 4 independent Valid-only supplementary experiments (does not alter V3-Clean files):
  1. Ridge (L2) vs Lasso (L1) vs ElasticNet (L1+L2) on g1_5 + validation curve figure
  2. A/B test keeping cams_pm10 (79 vs 78 features) on OLS and default LightGBM
  3. Permutation Importance for Ridge_V2_g1_5 on Valid openaq_strict + Top 15 figure
  4. Verify learning_rate = 0.07 vs 0.05 at Step 5 Staged Tuning
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_common import (
    CLEAN_REPORTS_DIR,
    DEFAULT_DATA_DIR,
    FEATURE_SETS,
    assert_test_locked,
    configure_plot_axes,
    get_eval_masks,
    lock_test_split,
    prepare_train_valid,
)

warnings.filterwarnings("ignore")

# Enforce Test lock at entry
lock_test_split()
assert_test_locked()

plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["axes.unicode_minus"] = False

DPI = 300
OUT_DIR = CLEAN_REPORTS_DIR / "extra_checks"
TARGET_COL = "target_next"
NOW_COL = "pm25_now"
FEATURES_G1_5 = list(FEATURE_SETS["g1_5"])
EXTRA_COL_CAMS = "cams_pm10"


def eval_residual(
    y_true: np.ndarray,
    pm25_now: np.ndarray,
    pred_delta: np.ndarray,
    mask_strict: np.ndarray,
) -> tuple[float, float]:
    """Reconstruct pm25_now + delta, clip at 0.0, and return (mae_strict, mae_all)."""
    y_pred = np.clip(pm25_now + pred_delta, 0.0, None)
    mae_strict = float(mean_absolute_error(y_true[mask_strict], y_pred[mask_strict]))
    mae_all = float(mean_absolute_error(y_true, y_pred))
    return mae_strict, mae_all


def build_linear_pipe(model) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, _ = prepare_train_valid(data_dir=DEFAULT_DATA_DIR, lag_reanalysis_hours=0)
    assert len(FEATURES_G1_5) == 78, f"Expected 78 g1_5 features, got {len(FEATURES_G1_5)}."
    assert EXTRA_COL_CAMS in train_df.columns and EXTRA_COL_CAMS in valid_df.columns, (
        f"Missing column {EXTRA_COL_CAMS}"
    )

    mask_tr_strict = get_eval_masks(train_df)["openaq_strict"]
    mask_va_strict = get_eval_masks(valid_df)["openaq_strict"]

    X_tr = train_df[FEATURES_G1_5]
    y_tr = train_df[TARGET_COL].to_numpy(dtype=float)
    now_tr = train_df[NOW_COL].to_numpy(dtype=float)
    dy_tr = y_tr - now_tr

    X_va = valid_df[FEATURES_G1_5]
    y_va = valid_df[TARGET_COL].to_numpy(dtype=float)
    now_va = valid_df[NOW_COL].to_numpy(dtype=float)
    dy_va = y_va - now_va

    print(
        f"Loaded Train={len(train_df)} | Valid={len(valid_df)} "
        f"(openaq_strict={int(mask_va_strict.sum())})"
    )

    # ==========================================================================
    # EXP 1: Ridge (L2) vs Lasso (L1) vs ElasticNet (L1+L2) on g1_5 (residual)
    # ==========================================================================
    print("\n=== [EXP 1] Ridge (L2) vs Lasso (L1) vs ElasticNet (L1+L2) on g1_5 ===")
    alphas = np.logspace(-4, 4, 17)
    rows_exp1 = []

    # Use LinearRegression() for exact OLS parity on rank-deficient g1_5
    pipe_ols = build_linear_pipe(LinearRegression())
    pipe_ols.fit(X_tr, dy_tr)
    ols_strict, ols_all = eval_residual(y_va, now_va, pipe_ols.predict(X_va), mask_va_strict)
    print(f"Baseline OLS (alpha=0): Valid MAE strict={ols_strict:.4f} | all={ols_all:.4f}")

    for a in alphas:
        m_r = build_linear_pipe(Ridge(alpha=float(a))).fit(X_tr, dy_tr)
        r_s, r_a = eval_residual(y_va, now_va, m_r.predict(X_va), mask_va_strict)

        m_l = build_linear_pipe(
            Lasso(alpha=float(a), max_iter=10000, random_state=42, precompute=True)
        ).fit(X_tr, dy_tr)
        l_s, l_a = eval_residual(y_va, now_va, m_l.predict(X_va), mask_va_strict)
        l_nnz = int(np.sum(np.abs(m_l.named_steps["model"].coef_) > 1e-8))

        m_e = build_linear_pipe(
            ElasticNet(alpha=float(a), l1_ratio=0.5, max_iter=10000, random_state=42, precompute=True)
        ).fit(X_tr, dy_tr)
        e_s, e_a = eval_residual(y_va, now_va, m_e.predict(X_va), mask_va_strict)
        e_nnz = int(np.sum(np.abs(m_e.named_steps["model"].coef_) > 1e-8))

        rows_exp1.append(
            {
                "alpha": float(a),
                "ridge_strict": r_s,
                "ridge_all": r_a,
                "lasso_strict": l_s,
                "lasso_all": l_a,
                "lasso_nonzero": l_nnz,
                "enet_strict": e_s,
                "enet_all": e_a,
                "enet_nonzero": e_nnz,
            }
        )

    df_exp1 = pd.DataFrame(rows_exp1)
    df_exp1.to_csv(OUT_DIR / "exp1_l1_l2_enet.csv", index=False, encoding="utf-8")
    print(
        df_exp1[["alpha", "ridge_strict", "lasso_strict", "enet_strict", "lasso_nonzero", "enet_nonzero"]].to_string(
            index=False
        )
    )

    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=DPI)
    fig.patch.set_facecolor("white")
    log_a = np.log10(df_exp1["alpha"])
    ax.plot(log_a, df_exp1["ridge_strict"], marker="o", linewidth=1.9, markersize=4.5, label="Ridge (L2)")
    ax.plot(log_a, df_exp1["lasso_strict"], marker="s", linewidth=1.9, markersize=4.5, label="Lasso (L1)")
    ax.plot(log_a, df_exp1["enet_strict"], marker="^", linewidth=1.9, markersize=4.5, label="ElasticNet (L1+L2, ratio=0.5)")
    ax.axhline(ols_strict, color="#64748b", linestyle="--", linewidth=1.3, label=f"OLS (alpha=0): {ols_strict:.4f}")
    y_all_exp1 = np.concatenate([df_exp1["ridge_strict"], df_exp1["lasso_strict"], df_exp1["enet_strict"], [ols_strict]])
    configure_plot_axes(ax, y_all_exp1, pad_bottom_frac=0.15, pad_top_frac=0.18)
    ax.set_xlabel("log10(alpha)", fontsize=9.5)
    ax.set_ylabel("Valid MAE openaq_strict (ug/m3)", fontsize=9.5)
    ax.set_title("Doi chung dieu chuan L2 (Ridge), L1 (Lasso) va L1+L2 (ElasticNet) tren g1_5 (residual)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.3, loc="best", frameon=True, facecolor="white")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_extra1_l1_l2_enet.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ==========================================================================
    # EXP 2: A/B Test keeping cams_pm10 (79 vs 78 features)
    # ==========================================================================
    print("\n=== [EXP 2] A/B Test keeping cams_pm10 (79 vs 78 features) ===")
    feats_79 = FEATURES_G1_5 + [EXTRA_COL_CAMS]
    rows_exp2 = []

    for label, cols in [
        ("g1_5 (78 features, |corr|<0.95)", FEATURES_G1_5),
        ("g1_5 + cams_pm10 (79 features)", feats_79),
    ]:
        p_ols = build_linear_pipe(LinearRegression()).fit(train_df[cols], dy_tr)
        s_ols, a_ols = eval_residual(y_va, now_va, p_ols.predict(valid_df[cols]), mask_va_strict)
        max_coef = float(np.max(np.abs(p_ols.named_steps["model"].coef_)))

        lgb_def = lgb.LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=31,
            min_child_samples=20,
            objective="regression_l1",
            random_state=42,
            n_jobs=4,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        lgb_def.fit(
            train_df[cols],
            dy_tr,
            eval_set=[(valid_df.loc[mask_va_strict, cols], dy_va[mask_va_strict])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        s_lgb, a_lgb = eval_residual(y_va, now_va, lgb_def.predict(valid_df[cols]), mask_va_strict)

        rows_exp2.append(
            {
                "config": label,
                "n_features": len(cols),
                "ols_valid_strict": s_ols,
                "ols_valid_all": a_ols,
                "ols_max_abs_coef": max_coef,
                "lgbm_valid_strict": s_lgb,
                "lgbm_valid_all": a_lgb,
                "lgbm_best_iter": int(lgb_def.best_iteration_),
            }
        )

    df_exp2 = pd.DataFrame(rows_exp2)
    df_exp2.to_csv(OUT_DIR / "exp2_cams_pm10_ab.csv", index=False, encoding="utf-8")
    print(df_exp2.to_string(index=False))

    # ==========================================================================
    # EXP 3: Permutation Importance for Ridge_V2_g1_5 on Valid openaq_strict
    # ==========================================================================
    print("\n=== [EXP 3] Permutation Importance for Ridge_V2_g1_5 on Valid openaq_strict ===")
    rng = np.random.default_rng(42)
    n_repeats = 10
    X_va_strict = X_va.loc[mask_va_strict].copy()
    y_va_strict = y_va[mask_va_strict]
    now_va_strict = now_va[mask_va_strict]

    base_pred = np.clip(now_va_strict + pipe_ols.predict(X_va_strict), 0.0, None)
    base_mae = float(mean_absolute_error(y_va_strict, base_pred))

    perm_rows = []
    for col in FEATURES_G1_5:
        deltas = []
        orig_vals = X_va_strict[col].to_numpy().copy()
        for _ in range(n_repeats):
            X_va_strict[col] = rng.permutation(orig_vals)
            p = np.clip(now_va_strict + pipe_ols.predict(X_va_strict), 0.0, None)
            deltas.append(float(mean_absolute_error(y_va_strict, p)) - base_mae)
        X_va_strict[col] = orig_vals
        perm_rows.append(
            {
                "feature": col,
                "delta_mae_mean": float(np.mean(deltas)),
                "delta_mae_std": float(np.std(deltas)),
            }
        )

    df_exp3 = pd.DataFrame(perm_rows).sort_values("delta_mae_mean", ascending=False).reset_index(drop=True)
    df_exp3.to_csv(OUT_DIR / "exp3_ridge_perm_importance.csv", index=False, encoding="utf-8")
    print("Top 15 features for Ridge_V2_g1_5 (Permutation Importance on Valid openaq_strict):")
    print(df_exp3.head(15).to_string(index=False))

    top15 = df_exp3.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=DPI)
    fig.patch.set_facecolor("white")
    ax.barh(top15["feature"], top15["delta_mae_mean"], xerr=top15["delta_mae_std"], color="#2563eb", capsize=2.5)
    max_x = float((top15["delta_mae_mean"] + top15["delta_mae_std"]).max())
    ax.set_xlim(0.0, max_x * 1.18)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("Muc tang Valid MAE openaq_strict khi xao tron (ug/m3)", fontsize=9.5)
    ax.set_title("Top 15 dac trung dong gop cho Ridge_V2_g1_5 (Permutation Importance, 10 repeats)", fontsize=10.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_extra3_ridge_perm_importance.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # ==========================================================================
    # EXP 4: Verify learning_rate = 0.07 vs 0.05 (Step 5 Staged Tuning)
    # ==========================================================================
    print("\n=== [EXP 4] LightGBM Step 5: learning_rate = 0.07 vs 0.05 ===")
    rows_exp4 = []
    for lr in [0.07, 0.05]:
        t0 = time.perf_counter()
        model_lr = lgb.LGBMRegressor(
            n_estimators=5000,
            learning_rate=lr,
            max_depth=-1,
            num_leaves=63,
            min_child_samples=50,
            colsample_bytree=0.8,
            subsample=1.0,
            subsample_freq=0,
            reg_lambda=0.0,
            reg_alpha=0.0,
            objective="regression_l1",
            random_state=42,
            n_jobs=4,
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        model_lr.fit(
            X_tr,
            dy_tr,
            eval_set=[(X_va.loc[mask_va_strict], dy_va[mask_va_strict])],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(80, verbose=False)],
        )
        elapsed = time.perf_counter() - t0
        va_s, va_a = eval_residual(y_va, now_va, model_lr.predict(X_va), mask_va_strict)
        tr_s, _ = eval_residual(y_tr, now_tr, model_lr.predict(X_tr), mask_tr_strict)

        rows_exp4.append(
            {
                "learning_rate": lr,
                "best_iteration": int(model_lr.best_iteration_),
                "train_mae_strict": tr_s,
                "valid_mae_strict": va_s,
                "valid_mae_all": va_a,
                "fit_time_sec": elapsed,
            }
        )

    df_exp4 = pd.DataFrame(rows_exp4)
    df_exp4.to_csv(OUT_DIR / "exp4_lgbm_lr007.csv", index=False, encoding="utf-8")
    print(df_exp4.to_string(index=False))
    print(f"\nDone! All outputs saved under '{OUT_DIR}'.")


if __name__ == "__main__":
    main()

