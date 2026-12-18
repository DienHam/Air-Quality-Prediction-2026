"""Clean Script 3 (One-Shot Test Evaluation): Evaluate 5 locked V3-Clean models on test.parquet.

Strict rules:
- Run ONCE after clean_1_linear.py and clean_2_lgbm.py complete.
- Never modifies or tunes any parameter.
- Evaluates the exact 5 consistent models:
  B0_Persistence, V1_Linear_f4, LightGBM_V1_f4, Ridge_V2_g1_5, LightGBM_V3_g1_5.
- Zero overfit_gap columns; 300 dpi plots; UTF-8 file writes; pure ASCII stdout.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v3_common import (
    CLEAN_MODELS_DIR,
    CLEAN_REPORTS_DIR,
    DEFAULT_DATA_DIR,
    FEATURE_SETS,
    PROJECT_ROOT,
    TIMEZONE,
    breakdown_by_station_and_source,
    configure_plot_axes,
    get_eval_masks,
    prepare_train_valid_test,
    regression_metrics,
    unlock_test_split_for_final_eval,
)

plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["axes.unicode_minus"] = False

DPI = 300
CLIP_MIN = 0.0
MODEL_ORDER = [
    "B0_Persistence",
    "V1_Linear_f4",
    "LightGBM_V1_f4",
    "Ridge_V2_g1_5",
    "LightGBM_V3_g1_5",
]
BREAKDOWN_MODELS = ["B0_Persistence", "Ridge_V2_g1_5", "LightGBM_V3_g1_5"]


def _sha256_prefix(path: Path, length: int = 12) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:length]


def _git_short_head() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _compute_overall_test_summary(
    test_df: pd.DataFrame,
    preds_by_model: Dict[str, np.ndarray],
    fit_times: Dict[str, float],
) -> pd.DataFrame:
    masks = get_eval_masks(test_df)
    y_true_all = test_df["target_next"].to_numpy(dtype=float)

    scopes = [
        ("openaq_strict", masks["openaq_strict"]),
        ("all_sources", masks["all_mixed"]),
    ]

    b0_mae_by_scope: Dict[str, float] = {}
    b0_pred = preds_by_model["B0_Persistence"]
    for scope_name, mask in scopes:
        b0_mae_by_scope[scope_name] = regression_metrics(y_true_all[mask], b0_pred[mask])["mae"]

    rows: List[Dict[str, Any]] = []
    for scope_name, mask in scopes:
        y_true = y_true_all[mask]
        b0_mae = b0_mae_by_scope[scope_name]
        for mname in MODEL_ORDER:
            m = regression_metrics(y_true, preds_by_model[mname][mask], b0_mae=b0_mae)
            rows.append(
                {
                    "model": mname,
                    "eval_scope": scope_name,
                    "n_samples": int(m["n"]),
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "bias": m["bias"],
                    "mae_ge_50": m["mae_ge_50"],
                    "r2": m["r2"],
                    "skill_vs_b0": m["skill_vs_b0"],
                    "fit_time_sec": fit_times[mname],
                }
            )
    return pd.DataFrame(rows)


def _compute_hour_and_delta_breakdown(
    test_df: pd.DataFrame,
    preds_by_model: Dict[str, np.ndarray],
) -> pd.DataFrame:
    y_true = test_df["target_next"].to_numpy(dtype=float)
    pm25_now = test_df["pm25_now"].to_numpy(dtype=float)
    b0_pred = preds_by_model["B0_Persistence"]

    hours = pd.to_datetime(test_df["hour"]).dt.tz_convert(TIMEZONE).dt.hour.to_numpy()
    abs_delta = np.abs(y_true - pm25_now)

    buckets: List[Tuple[str, str, np.ndarray]] = [
        ("hour_group", "20h-08h (Night)", (hours >= 20) | (hours <= 8)),
        ("hour_group", "09h-19h (Day)", (hours >= 9) & (hours <= 19)),
        ("delta_bin", "0-2", (abs_delta >= 0.0) & (abs_delta < 2.0)),
        ("delta_bin", "2-5", (abs_delta >= 2.0) & (abs_delta < 5.0)),
        ("delta_bin", "5-10", (abs_delta >= 5.0) & (abs_delta < 10.0)),
        ("delta_bin", "10-20", (abs_delta >= 10.0) & (abs_delta < 20.0)),
        ("delta_bin", ">20", abs_delta >= 20.0),
    ]

    rows: List[Dict[str, Any]] = []
    for btype, blabel, mask in buckets:
        if int(mask.sum()) == 0:
            continue
        b0_mae = regression_metrics(y_true[mask], b0_pred[mask])["mae"]
        for mname in BREAKDOWN_MODELS:
            m = regression_metrics(y_true[mask], preds_by_model[mname][mask], b0_mae=b0_mae)
            rows.append(
                {
                    "breakdown_type": btype,
                    "bucket": blabel,
                    "model": mname,
                    "n_samples": int(m["n"]),
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "bias": m["bias"],
                    "b0_mae": b0_mae,
                    "skill_vs_b0": m["skill_vs_b0"],
                }
            )
    return pd.DataFrame(rows)


def _plot_fig8_station_bars(station_df: pd.DataFrame, out_path: Path) -> None:
    ref = station_df[station_df["model"] == BREAKDOWN_MODELS[0]].sort_values(
        "pct_openaq_strict", ascending=False
    )
    stations = ref["station_name"].tolist()
    pct_map = dict(zip(ref["station_name"], ref["pct_openaq_strict"]))

    x = np.arange(len(stations))
    width = 0.25
    colors = ["#6b7280", "#2563eb", "#0f766e"]
    labels_short = {
        "B0_Persistence": "B0 Persistence",
        "Ridge_V2_g1_5": "Ridge V2 (g1_5)",
        "LightGBM_V3_g1_5": "LightGBM V3 (g1_5)",
    }

    fig, ax = plt.subplots(figsize=(11.8, 5.6), dpi=DPI)
    fig.patch.set_facecolor("white")

    all_vals: List[float] = [0.0]
    for idx, mname in enumerate(BREAKDOWN_MODELS):
        sub = station_df[station_df["model"] == mname].set_index("station_name")
        vals = [float(sub.loc[st, "mae"]) for st in stations]
        all_vals.extend(vals)
        bars = ax.bar(
            x + (idx - 1) * width,
            vals,
            width=width,
            color=colors[idx],
            label=labels_short[mname],
            edgecolor="white",
            linewidth=0.6,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.14,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.0,
            )

    configure_plot_axes(ax, all_vals, pad_bottom_frac=0.0, pad_top_frac=0.22)
    ax.set_ylim(0.0, ax.get_ylim()[1])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{st}\n({pct_map[st]:.1f}% OpenAQ)" for st in stations], fontsize=9.0)
    ax.set_ylabel("Test MAE (ug/m3)", fontsize=10.0)
    ax.set_title("Test MAE across 6 Hanoi Stations (All Sources)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(frameon=True, facecolor="white", loc="upper right", ncol=3, fontsize=8.8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_fig9_feature_importance(booster: lgb.Booster, features: List[str], out_path: Path) -> pd.DataFrame:
    gains = booster.feature_importance(importance_type="gain").astype(float)
    splits = booster.feature_importance(importance_type="split").astype(int)
    total_gain = float(gains.sum()) if float(gains.sum()) > 0 else 1.0

    imp_df = pd.DataFrame(
        {
            "feature": features,
            "gain": gains,
            "gain_pct": (gains / total_gain) * 100.0,
            "split": splits,
        }
    ).sort_values("gain", ascending=False, kind="mergesort").reset_index(drop=True)
    imp_df.insert(0, "rank", np.arange(1, len(imp_df) + 1))

    top15 = imp_df.head(15).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.8, 6.2), dpi=DPI)
    fig.patch.set_facecolor("white")

    y = np.arange(len(top15))
    g_vals = top15["gain"].to_numpy(dtype=float)
    pct_vals = top15["gain_pct"].to_numpy(dtype=float)
    bars = ax.barh(y, g_vals, color="#0284c7", edgecolor="white", linewidth=0.5)
    max_gain = float(g_vals.max()) if len(g_vals) else 1.0

    for bar, g, pct in zip(bars, g_vals, pct_vals):
        ax.text(
            g + max_gain * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{g:,.0f} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(top15["feature"].tolist(), fontsize=9.0)
    ax.set_xlabel("Total Split Gain", fontsize=10.0)
    ax.set_title("LightGBM V3 (g1_5) - Top 15 Features by Total Split Gain", fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlim(0.0, max_gain * 1.25)
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return imp_df


def _plot_fig10_timeseries(
    test_df: pd.DataFrame,
    preds_by_model: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    hours_naive = pd.to_datetime(test_df["hour"]).dt.tz_convert(TIMEZONE).dt.tz_localize(None)
    t_start = pd.Timestamp("2026-11-05 00:00:00")
    t_end = pd.Timestamp("2026-11-15 00:00:00")
    mask = (test_df["station_name"] == "DHBK") & (hours_naive >= t_start) & (hours_naive <= t_end)
    idx = np.flatnonzero(mask.to_numpy())
    idx = idx[np.argsort(hours_naive.iloc[idx].to_numpy())]

    ts = hours_naive.iloc[idx]
    y_true = test_df["target_next"].to_numpy(dtype=float)[idx]
    y_b0 = preds_by_model["B0_Persistence"][idx]
    y_ridge = preds_by_model["Ridge_V2_g1_5"][idx]
    y_lgb = preds_by_model["LightGBM_V3_g1_5"][idx]

    fig, ax = plt.subplots(figsize=(12.4, 5.2), dpi=DPI)
    fig.patch.set_facecolor("white")

    ax.plot(ts, y_true, label="Actual PM2.5 (t+1)", color="#111827", linewidth=1.8)
    ax.plot(ts, y_b0, label="B0 Persistence", color="#9ca3af", linewidth=1.1, linestyle=":")
    ax.plot(ts, y_ridge, label="Ridge V2 (g1_5)", color="#2563eb", linewidth=1.2, linestyle="--", alpha=0.9)
    ax.plot(ts, y_lgb, label="LightGBM V3 (g1_5)", color="#0f766e", linewidth=1.6, alpha=0.95)

    all_y = np.concatenate([y_true, y_b0, y_ridge, y_lgb])
    configure_plot_axes(ax, all_y, pad_bottom_frac=0.05, pad_top_frac=0.22)
    ax.set_ylim(max(0.0, ax.get_ylim()[0]), ax.get_ylim()[1])
    ax.set_title(
        "Test Timeseries Sample - DHBK (2026-11-05 to 2026-11-15, Asia/Ho_Chi_Minh)",
        fontsize=11.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("PM2.5 (ug/m3)", fontsize=10.0)
    ax.set_xlabel("Timestamp (Asia/Ho_Chi_Minh)", fontsize=10.0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.legend(frameon=True, facecolor="white", loc="upper left", ncol=4, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _df_to_md(df: pd.DataFrame, cols: List[str] | None = None) -> str:
    use_cols = cols if cols is not None else list(df.columns)
    sub = df[use_cols].copy()
    header = "| " + " | ".join(use_cols) + " |"
    sep = "| " + " | ".join(["---"] * len(use_cols)) + " |"
    lines = [header, sep]
    for _, row in sub.iterrows():
        cells = []
        for c in use_cols:
            v = row[c]
            if isinstance(v, (bool, np.bool_)):
                cells.append(str(bool(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append("NaN" if np.isnan(v) else f"{float(v):.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _write_summary_all(repro_info: Dict[str, Any]) -> None:
    valid_5 = pd.read_csv(CLEAN_REPORTS_DIR / "valid_summary_5models.csv")
    v1_prog = pd.read_csv(CLEAN_REPORTS_DIR / "v1_feature_progression.csv")
    v1_grp = pd.read_csv(CLEAN_REPORTS_DIR / "v1_ridge_groups_tuned.csv")
    ab_df = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_ablation_setup.csv")
    lgb_grp = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_feature_groups.csv")
    s1 = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step1_depth_leaves.csv")
    s2 = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step2_min_child.csv")
    s3a = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step3a_colsample.csv")
    s3b = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step3b_subsample.csv")
    s4a = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step4a_reg_lambda.csv")
    s4b = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step4b_reg_alpha.csv")
    s5 = pd.read_csv(CLEAN_REPORTS_DIR / "lgbm_step5_lr.csv")
    best_cfg = json.loads((CLEAN_REPORTS_DIR / "lgbm_v3_best_config.json").read_text(encoding="utf-8"))

    t_overall = pd.read_csv(CLEAN_REPORTS_DIR / "test_summary_overall.csv")
    t_stations = pd.read_csv(CLEAN_REPORTS_DIR / "test_breakdown_6stations.csv")
    t_sources = pd.read_csv(CLEAN_REPORTS_DIR / "test_breakdown_4sources.csv")
    t_hour_delta = pd.read_csv(CLEAN_REPORTS_DIR / "test_breakdown_hour_delta.csv")

    lines: List[str] = [
        "# V3-Clean Unified Summary (Valid -> Test)",
        "",
        "- Chuẩn chọn duy nhất: `argmin valid_mae_openaq_strict` (`pm25_source == 'openaq'` & `next_source == 'openaq'`).",
        "- Không dùng `overfit_gap`, không mở rộng biên lưới, không gộp Train+Valid.",
        "",
        "## 1. Tổng hợp 5 mô hình trên tập Valid",
        _df_to_md(valid_5),
        "",
        "## 2. Linear/OLS & Ridge (Valid-Only)",
        "### 2.1 Thí nghiệm 3A — Feature progression (`f3..g1_5`, `direct`)",
        _df_to_md(
            v1_prog,
            ["feature_set", "n_features", "model", "alpha", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all", "valid_skill_openaq_strict", "fit_time_sec"],
        ),
        "",
        "### 2.2 Ridge theo nhóm `g1..g1_5` (tuned `alpha` theo `openaq_strict`, `residual`)",
        _df_to_md(
            v1_grp,
            ["feature_set", "n_features", "alpha", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all", "valid_skill_openaq_strict"],
        ),
        "",
        "## 3. LightGBM Ablation, Nhóm đặc trưng & Staged Tuning 5 bước (Valid)",
        "### 3.1 Ablation khung bài toán (`g1_5`, `n_estimators=3000`, `early_stopping=50` trên `openaq_strict`)",
        _df_to_md(
            ab_df,
            ["target_mode", "objective", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_rmse_openaq_strict", "valid_mae_all", "valid_skill_openaq_strict"],
        ),
        "",
        "### 3.2 `LightGBM_V1_f4` & 5 nhóm đặc trưng (`g1..g1_5`, `residual`, `regression_l1`)",
        _df_to_md(
            lgb_grp,
            ["feature_set", "n_features", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all", "valid_skill_openaq_strict"],
        ),
        "",
        "### 3.3 Bước 1: `max_depth` x `num_leaves` (Top 10 theo `valid_mae_openaq_strict`)",
        _df_to_md(
            s1.sort_values("valid_mae_openaq_strict").head(10),
            ["max_depth", "num_leaves", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all", "valid_rmse_openaq_strict"],
        ),
        "",
        "### 3.4 Bước 2: `min_child_samples`",
        _df_to_md(
            s2,
            ["min_child_samples", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all", "valid_rmse_openaq_strict"],
        ),
        "",
        "### 3.5 Bước 3a (`colsample_bytree`) & Bước 3b (`subsample`)",
        _df_to_md(
            s3a,
            ["param_value", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all"],
        ),
        "",
        _df_to_md(
            s3b,
            ["param_value", "subsample_freq", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all"],
        ),
        "",
        "### 3.6 Bước 4a (`reg_lambda`) & Bước 4b (`reg_alpha`)",
        _df_to_md(
            s4a,
            ["param_value", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all"],
        ),
        "",
        _df_to_md(
            s4b,
            ["param_value", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all"],
        ),
        "",
        "### 3.7 Bước 5: `learning_rate` (`n_estimators=5000`, `early_stopping=80`)",
        _df_to_md(
            s5,
            ["learning_rate", "best_iteration", "train_mae_openaq_strict", "valid_mae_openaq_strict", "valid_mae_all", "fit_time_sec"],
        ),
        "",
        "### 3.8 Cấu hình chốt `lgbm_v3_best_config.json`",
        "```json",
        json.dumps(best_cfg, indent=2),
        "```",
        "",
        "## 4. Đánh giá 1 lần trên tập Test",
        "### 4.1 `test_summary_overall.csv`",
        _df_to_md(t_overall),
        "",
        "### 4.2 `test_breakdown_6stations.csv`",
        _df_to_md(t_stations),
        "",
        "### 4.3 `test_breakdown_4sources.csv`",
        _df_to_md(t_sources),
        "",
        "### 4.4 `test_breakdown_hour_delta.csv`",
        _df_to_md(t_hour_delta),
        "",
        "## 5. Thông tin tái lập (`reproducibility_info.json`)",
        "```json",
        json.dumps(repro_info, indent=2),
        "```",
        "",
    ]
    (CLEAN_REPORTS_DIR / "SUMMARY_ALL.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    unlock_test_split_for_final_eval()
    _, _, test_df, meta = prepare_train_valid_test(data_dir=DEFAULT_DATA_DIR)

    lin_meta = json.loads((CLEAN_MODELS_DIR / "clean_linear_meta.json").read_text(encoding="utf-8"))
    best_lgb_cfg = json.loads((CLEAN_REPORTS_DIR / "lgbm_v3_best_config.json").read_text(encoding="utf-8"))

    v1_lin_pipe = joblib.load(CLEAN_MODELS_DIR / "v1_linear_f4.joblib")
    ridge_v2_pipe = joblib.load(CLEAN_MODELS_DIR / "ridge_v2_g1_5.joblib")
    lgb_v1_booster = lgb.Booster(model_file=str(CLEAN_MODELS_DIR / "lgbm_v1_f4.txt"))
    lgb_v3_booster = lgb.Booster(model_file=str(CLEAN_MODELS_DIR / "lgbm_v3_g1_5.txt"))

    test_now = test_df["pm25_now"].to_numpy(dtype=float)
    preds_by_model: Dict[str, np.ndarray] = {
        "B0_Persistence": np.clip(test_now, CLIP_MIN, None),
        "V1_Linear_f4": np.clip(v1_lin_pipe.predict(test_df[FEATURE_SETS["f4"]]), CLIP_MIN, None),
        "LightGBM_V1_f4": np.clip(test_now + lgb_v1_booster.predict(test_df[FEATURE_SETS["f4"]]), CLIP_MIN, None),
        "Ridge_V2_g1_5": np.clip(test_now + ridge_v2_pipe.predict(test_df[FEATURE_SETS["g1_5"]]), CLIP_MIN, None),
        "LightGBM_V3_g1_5": np.clip(test_now + lgb_v3_booster.predict(test_df[FEATURE_SETS["g1_5"]]), CLIP_MIN, None),
    }

    fit_times: Dict[str, float] = {
        "B0_Persistence": 0.0,
        "V1_Linear_f4": float(lin_meta["v1_linear_f4_valid"]["fit_time_sec"]),
        "LightGBM_V1_f4": float(best_lgb_cfg["lightgbm_v1_f4_fit_time_sec_3runs"]),
        "Ridge_V2_g1_5": float(lin_meta["ridge_v2_g1_5_valid"]["fit_time_sec"]),
        "LightGBM_V3_g1_5": float(best_lgb_cfg["fit_time_sec_3runs"]),
    }

    overall_df = _compute_overall_test_summary(test_df, preds_by_model, fit_times)
    overall_df.to_csv(CLEAN_REPORTS_DIR / "test_summary_overall.csv", index=False, encoding="utf-8")

    y_true = test_df["target_next"].to_numpy(dtype=float)
    st_frames: List[pd.DataFrame] = []
    src_frames: List[pd.DataFrame] = []
    for mname in BREAKDOWN_MODELS:
        by_st, by_src = breakdown_by_station_and_source(test_df, y_true, preds_by_model[mname])
        by_st.insert(0, "model", mname)
        by_src.insert(0, "model", mname)
        st_frames.append(by_st)
        src_frames.append(by_src)

    station_df = pd.concat(st_frames, ignore_index=True)
    source_df = pd.concat(src_frames, ignore_index=True)
    station_df.to_csv(CLEAN_REPORTS_DIR / "test_breakdown_6stations.csv", index=False, encoding="utf-8")
    source_df.to_csv(CLEAN_REPORTS_DIR / "test_breakdown_4sources.csv", index=False, encoding="utf-8")

    hour_delta_df = _compute_hour_and_delta_breakdown(test_df, preds_by_model)
    hour_delta_df.to_csv(CLEAN_REPORTS_DIR / "test_breakdown_hour_delta.csv", index=False, encoding="utf-8")

    # 3 Test figures (300 dpi)
    _plot_fig8_station_bars(station_df, CLEAN_REPORTS_DIR / "fig8_test_by_station.png")
    _plot_fig9_feature_importance(lgb_v3_booster, FEATURE_SETS["g1_5"], CLEAN_REPORTS_DIR / "fig9_lgbm_feature_importance.png")
    _plot_fig10_timeseries(test_df, preds_by_model, CLEAN_REPORTS_DIR / "fig10_test_timeseries_sample.png")

    repro_info = {
        "python": platform.python_version(),
        "packages": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
        },
        "splits_v2_sha256_12": {
            nm: _sha256_prefix(DEFAULT_DATA_DIR / nm, 12)
            for nm in ["train.parquet", "valid.parquet", "test.parquet"]
        },
        "git_commit": _git_short_head(),
    }
    (CLEAN_REPORTS_DIR / "reproducibility_info.json").write_text(
        json.dumps(repro_info, indent=2), encoding="utf-8"
    )

    _write_summary_all(repro_info)

    # Required ASCII stdout prints
    valid_5 = pd.read_csv(CLEAN_REPORTS_DIR / "valid_summary_5models.csv")
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)

    print("=== lgbm_v3_best_config.json ===")
    print(json.dumps(best_lgb_cfg, indent=2))
    print("\n=== valid_summary_5models.csv ===")
    print(valid_5.to_string(index=False))
    print("\n=== test_summary_overall.csv ===")
    print(overall_df.to_string(index=False))


if __name__ == "__main__":
    main()

