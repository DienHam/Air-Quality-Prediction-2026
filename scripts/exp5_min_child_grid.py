"""exp5_min_child_grid.py

Step 2 Staged Tuning supplementary scan on min_child_samples (Valid-only):
  - Coarse grid (step 20): [10, 30, 50, 70, 90, 110, 130, 150]
  - Fine zoom grid (30..70): [30, 40, 45, 50, 55, 60, 70]
  - Two side-by-side linear X-axis subplots (300 dpi, useOffset=False, padded ylim).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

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
COARSE_GRID = [10, 30, 50, 70, 90, 110, 130, 150]
FINE_GRID = [30, 40, 45, 50, 55, 60, 70]


def run_min_child_grid(
    grid: List[int],
    X_tr: pd.DataFrame,
    dy_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    now_va: np.ndarray,
    dy_va: np.ndarray,
    mask_va_strict: np.ndarray,
) -> pd.DataFrame:
    """Train LightGBM for each min_child_samples value with ES on Valid openaq_strict."""
    rows: List[Dict[str, Any]] = []
    X_va_strict = X_va.loc[mask_va_strict]
    dy_va_strict = dy_va[mask_va_strict]

    for mcs in grid:
        t0 = time.perf_counter()
        model = lgb.LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.05,
            max_depth=-1,
            num_leaves=63,
            min_child_samples=mcs,
            colsample_bytree=1.0,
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
        model.fit(
            X_tr,
            dy_tr,
            eval_set=[(X_va_strict, dy_va_strict)],
            eval_metric="l1",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        elapsed = time.perf_counter() - t0
        y_pred = np.clip(now_va + model.predict(X_va), 0.0, None)
        mae_strict = float(mean_absolute_error(y_va[mask_va_strict], y_pred[mask_va_strict]))
        mae_all = float(mean_absolute_error(y_va, y_pred))

        rows.append(
            {
                "min_child_samples": int(mcs),
                "best_iteration": int(model.best_iteration_),
                "valid_mae_strict": mae_strict,
                "valid_mae_all": mae_all,
                "fit_time_sec": float(elapsed),
            }
        )
        print(
            f"  mcs={mcs:3d} | best_iter={int(model.best_iteration_):4d} | "
            f"valid_strict={mae_strict:.4f} | valid_all={mae_all:.4f} | time={elapsed:.2f}s"
        )
    return pd.DataFrame(rows)


def _plot_coarse_and_fine(df_coarse: pd.DataFrame, df_fine: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=DPI, sharey=False)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0], df_coarse, COARSE_GRID, "#2563eb", "o", "min_child_samples (step 20)", "(a) Quet tho: 10 - 150"),
        (axes[1], df_fine, FINE_GRID, "#0f766e", "s", "min_child_samples (zoom region)", "(b) Quet min (Zoom quanh day): 30 - 70"),
    ]

    for ax, df_in, ticks, color, marker, xlabel, title in panels:
        x_vals = df_in["min_child_samples"].to_numpy(dtype=float)
        y_vals = df_in["valid_mae_strict"].to_numpy(dtype=float)

        ax.plot(x_vals, y_vals, marker=marker, linewidth=2.1, markersize=6.0, color=color, label="Valid MAE (openaq_strict)")
        best_row = df_in.loc[df_in["valid_mae_strict"].idxmin()]
        bx = float(best_row["min_child_samples"])
        by = float(best_row["valid_mae_strict"])
        ax.scatter([bx], [by], color="#dc2626", s=85, zorder=5, label=f"Min: {int(bx)} ({by:.4f})")

        configure_plot_axes(ax, y_vals, pad_bottom_frac=0.18, pad_top_frac=0.25)
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        for xv, yv in zip(x_vals, y_vals):
            ax.text(
                xv,
                yv + 0.04 * span,
                f"{yv:.4f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=color,
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.75),
            )

        ax.set_xticks(ticks)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Valid MAE openaq_strict (ug/m3)", fontsize=9.5)
        ax.set_title(title, fontsize=10.3, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="white")

    plt.suptitle(
        "EXP 5: Quet tho & Quet min min_child_samples (num_leaves=63, max_depth=-1, lr=0.05)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df, valid_df, _ = prepare_train_valid(data_dir=DEFAULT_DATA_DIR, lag_reanalysis_hours=0)
    feats = list(FEATURE_SETS["g1_5"])
    mask_va_strict = get_eval_masks(valid_df)["openaq_strict"]

    X_tr = train_df[feats]
    dy_tr = (train_df["target_next"] - train_df["pm25_now"]).to_numpy(dtype=float)

    X_va = valid_df[feats]
    y_va = valid_df["target_next"].to_numpy(dtype=float)
    now_va = valid_df["pm25_now"].to_numpy(dtype=float)
    dy_va = y_va - now_va

    all_points = sorted(set(COARSE_GRID) | set(FINE_GRID))
    print(f"Running EXP 5 for {len(all_points)} unique min_child_samples points: {all_points}")
    df_all = run_min_child_grid(all_points, X_tr, dy_tr, X_va, y_va, now_va, dy_va, mask_va_strict)

    df_coarse = df_all[df_all["min_child_samples"].isin(COARSE_GRID)].reset_index(drop=True)
    df_fine = df_all[df_all["min_child_samples"].isin(FINE_GRID)].reset_index(drop=True)

    df_all.to_csv(OUT_DIR / "exp5_min_child_all.csv", index=False, encoding="utf-8")
    _plot_coarse_and_fine(df_coarse, df_fine, OUT_DIR / "fig_extra5_min_child_coarse_fine.png")

    print("\n=== [COARSE GRID: step 20] ===")
    print(df_coarse.to_string(index=False))
    print("\n=== [FINE / ZOOM GRID: 30-70] ===")
    print(df_fine.to_string(index=False))
    print(f"\nSaved CSV & figure in '{OUT_DIR}'.")


if __name__ == "__main__":
    main()

