"""
Final evaluation, multi-dimensional error analysis, V1 coefficient visualization,
LightGBM feature importance & TreeSHAP interpretability plots, and comprehensive
Vietnamese report generation for Section 3.4 (V1 Linear/Ridge) & Section 3.5 (V2 LightGBM).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, load_and_prepare_data
from eval_utils import (
    evaluate_by_group,
    evaluate_by_station,
    evaluate_predictions,
    get_eval_masks,
)

plt.rcParams["font.family"] = "Segoe UI"
plt.rcParams["axes.unicode_minus"] = False

MODEL_ORDER = [
    "B1_Seasonal_24h",
    "B2b_MA_24h",
    "B2a_MA_3h",
    "B0_Persistence",
    "V1_Linear_Doc",
    "V1_Linear",
    "V1_Ridge",
    "LightGBM_V1",
    "LightGBM_V2",
]


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def _plot_model_comparison(test_strict: pd.DataFrame, out_path: Path) -> None:
    sub = (
        test_strict.set_index("model")
        .reindex([m for m in MODEL_ORDER if m in test_strict["model"].values])
        .reset_index()
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=220)
    fig.patch.set_facecolor("white")

    colors = []
    for m in sub["model"]:
        if m.startswith("B"):
            colors.append("#94a3b8")
        elif m.startswith("V1_"):
            colors.append("#2563eb")
        elif m == "LightGBM_V1":
            colors.append("#5eead4")
        else:
            colors.append("#0f766e")

    y_pos = np.arange(len(sub))

    # Panel A: MAE
    ax = axes[0]
    bars = ax.barh(y_pos, sub["mae"], color=colors, height=0.65)
    b0_mae = float(sub.loc[sub["model"] == "B0_Persistence", "mae"].iloc[0])
    ax.axvline(b0_mae, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Mốc B0 = {b0_mae:.2f}")
    for bar, val, sk in zip(bars, sub["mae"], sub["skill_vs_b0"]):
        txt = f"{val:.2f} ({sk*100:+.1f}%)" if not np.isnan(sk) else f"{val:.2f}"
        ax.text(
            val + 0.25,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6),
            zorder=5,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"], fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, sub["mae"].max() * 1.28)
    ax.set_xlabel("MAE (µg/m³) — thấp hơn là tốt hơn", fontsize=9.2)
    ax.set_title("A. So sánh MAE trên Test (OpenAQ chặt) & Skill vs B0", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.2, loc="lower right")

    # Panel B: RMSE
    ax = axes[1]
    bars2 = ax.barh(y_pos, sub["rmse"], color=colors, height=0.65)
    b0_rmse = float(sub.loc[sub["model"] == "B0_Persistence", "rmse"].iloc[0])
    ax.axvline(b0_rmse, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Mốc B0 = {b0_rmse:.2f}")
    for bar, val, r2 in zip(bars2, sub["rmse"], sub["r2"]):
        ax.text(
            val + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} (R²={r2:.3f})",
            va="center",
            fontsize=8.1,
            color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6),
            zorder=5,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([""] * len(sub))
    ax.invert_yaxis()
    ax.set_xlim(0, sub["rmse"].max() * 1.30)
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
    models = ["B0_Persistence", "V1_Linear", "V1_Ridge", "LightGBM_V1", "LightGBM_V2"]
    labels = ["B0 Persist.", "V1 Linear", "V1 Ridge", "LightGBM V1", "LightGBM V2"]
    colors = ["#94a3b8", "#60a5fa", "#1d4ed8", "#5eead4", "#0f766e"]

    sub = st_df[(st_df["subset"] == "openaq_strict") & (st_df["model"].isin(models))]
    stations = ["DHBK", "OceanPark", "Nhan Chinh", "Minh Khai", "Luu Quang Vu"]
    stations = [s for s in stations if s in sub["station_name"].unique()]

    x = np.arange(len(stations))
    w = 0.15
    fig, ax = plt.subplots(figsize=(11.5, 4.6), dpi=220)
    fig.patch.set_facecolor("white")

    for i, (m, lb, col) in enumerate(zip(models, labels, colors)):
        vals = []
        for s in stations:
            row = sub[(sub["station_name"] == s) & (sub["model"] == m)]
            vals.append(float(row["mae"].iloc[0]) if len(row) else np.nan)
        offset = (i - (len(models) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, width=w, label=lb, color=col, zorder=3)
        if m in ("B0_Persistence", "V1_Ridge", "LightGBM_V2"):
            for b, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(
                        b.get_x() + b.get_width() / 2,
                        v + 0.18,
                        f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.3,
                        fontweight="bold",
                        color="#0f172a",
                    )

    ax.set_xticks(x)
    st_ns = {s: int(sub[sub["station_name"] == s]["n"].iloc[0]) for s in stations}
    ax.set_xticklabels([f"{s}\n(n={st_ns[s]})" for s in stations], fontsize=9.0, fontweight="bold")
    ax.set_ylabel("MAE trên Test OpenAQ chặt (µg/m³)", fontsize=9.5)
    ax.set_title(
        "So sánh MAE theo từng trạm quan trắc (Test OpenAQ chặt — Nguyễn Văn Cừ 0% OpenAQ)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylim(0, sub["mae"].max() * 1.18)
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(ncol=5, fontsize=8.3, loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_error_by_hour(hr_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.2), dpi=220)
    fig.patch.set_facecolor("white")

    styles = [
        ("B0_Persistence", "B0 Persistence", "#64748b", "--o", 1.8),
        ("V1_Linear", "V1 Linear", "#60a5fa", "-.", 1.5),
        ("V1_Ridge", "V1 Ridge", "#1d4ed8", "-s", 1.8),
        ("LightGBM_V1", "LightGBM V1", "#2dd4bf", "-.", 1.5),
        ("LightGBM_V2", "LightGBM V2", "#0f766e", "-^", 2.2),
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
    for col in ["V1_Ridge", "LightGBM_V2"]:
        merged[col] = preds_test[col].to_numpy()
    merged["hour_naive"] = merged["hour"].dt.tz_localize(None)

    start_ts = pd.Timestamp("2026-11-05 00:00:00")
    end_ts = pd.Timestamp("2026-11-15 23:00:00")

    fig, axes = plt.subplots(2, 1, figsize=(12.0, 6.2), dpi=220, sharex=True)
    fig.patch.set_facecolor("white")

    for ax, st in zip(axes, ["DHBK", "OceanPark"]):
        sub = (
            merged[(merged["station_name"] == st) & (merged["hour_naive"] >= start_ts) & (merged["hour_naive"] <= end_ts)]
            .sort_values("hour_naive")
        )
        sub_oaq = sub[(sub["pm25_source"] == "openaq") & (sub["next_source"] == "openaq")]
        mae_b0 = float(np.mean(np.abs(sub_oaq["pm25_now"] - sub_oaq["target_next"]))) if len(sub_oaq) else np.nan
        mae_v1 = float(np.mean(np.abs(sub_oaq["V1_Ridge"] - sub_oaq["target_next"]))) if len(sub_oaq) else np.nan
        mae_lgb = float(np.mean(np.abs(sub_oaq["LightGBM_V2"] - sub_oaq["target_next"]))) if len(sub_oaq) else np.nan

        ax.plot(sub["hour_naive"], sub["target_next"], color="#0f172a", linewidth=1.8, label=r"Thực tế ($y_{t+1}$)", zorder=4)
        ax.plot(sub["hour_naive"], sub["pm25_now"], color="#94a3b8", linewidth=1.1, linestyle="--", label=f"B0 Persistence (MAE={mae_b0:.2f})", zorder=2)
        ax.plot(sub["hour_naive"], sub["V1_Ridge"], color="#2563eb", linewidth=1.25, alpha=0.85, label=f"V1 Ridge (MAE={mae_v1:.2f})", zorder=3)
        ax.plot(sub["hour_naive"], sub["LightGBM_V2"], color="#0f766e", linewidth=1.5, alpha=0.95, label=f"LightGBM V2 (MAE={mae_lgb:.2f})", zorder=3)

        ax.set_title(f"Trạm {st} — Cửa sổ Test 10 ngày (05–15/11/2026)", fontsize=10.0, fontweight="bold", loc="left")
        ax.set_ylabel("PM2.5 (µg/m³)", fontsize=9.0)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(ncol=4, fontsize=8.0, loc="upper right", frameon=True, facecolor="white")

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[-1].set_xlabel("Ngày (tháng 11/2026)", fontsize=9.2)
    plt.suptitle("Đối chiếu Chuỗi thời gian Dự báo t+1: Thực tế vs B0 vs V1 Ridge vs LightGBM V2", fontsize=11.0, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_v1_coefficients(coef_df: pd.DataFrame, out_path: Path) -> None:
    sub = coef_df[coef_df["model"].isin(["V1_Linear", "V1_Ridge"])].copy()
    feats = ["pm25_now", "pm25_lag1_clean", "pm25_lag24_clean", "wind_speed_10m"]
    feats = [f for f in feats if f in sub["feature"].unique()]

    x = np.arange(len(feats))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=220)
    fig.patch.set_facecolor("white")

    for i, (m, col, lb) in enumerate([
        ("V1_Linear", "#60a5fa", "V1 Linear (OLS)"),
        ("V1_Ridge", "#1d4ed8", "V1 Ridge"),
    ]):
        msub = sub[sub["model"] == m].set_index("feature")
        vals = [float(msub.loc[f, "coef_std"]) if f in msub.index else 0.0 for f in feats]
        offset = (i - 0.5) * w
        bars = ax.bar(x + offset, vals, width=w, label=lb, color=col, zorder=3)
        for b, v in zip(bars, vals):
            va = "bottom" if v >= 0 else "top"
            dy = 0.25 if v >= 0 else -0.25
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + dy,
                f"{v:+.2f}",
                ha="center",
                va=va,
                fontsize=7.8,
                fontweight="bold",
                color="#0f172a",
            )

    ax.axhline(0.0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(feats, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Hệ số chuẩn hóa (Standardized Coef.)", fontsize=9.2)
    ax.set_title("Trọng số chuẩn hóa của V1 Linear & V1 Ridge (ý nghĩa vật lý)", fontsize=10.4, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=8.6, loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_lgbm_importance_and_shap(
    test_df: pd.DataFrame,
    lgbm_meta: dict,
    fi_df: pd.DataFrame,
    reports_dir: Path,
) -> None:
    info = lgbm_meta["LightGBM_V2"]
    booster = lgb.Booster(model_file=str(PROJECT_ROOT / info["model_path"]))
    feats = info["features"]
    cat_list = info["station_categories"]

    # 1. Feature Importance (Gain vs Split, Top 15)
    top_gain = fi_df.sort_values("gain", ascending=False).head(15)
    top_split = fi_df.sort_values("split", ascending=False).head(15)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=220)
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.barh(top_gain["feature"][::-1], top_gain["gain"][::-1], color="#0f766e", height=0.68)
    ax.set_title("A. LightGBM V2 — Top 15 Feature Importance (Gain)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Total Gain", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.barh(top_split["feature"][::-1], top_split["split"][::-1], color="#2563eb", height=0.68)
    ax.set_title("B. LightGBM V2 — Top 15 Feature Importance (Split Count)", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Split Count", fontsize=9.0)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(w_pad=2.5)
    plt.savefig(reports_dir / "feature_importance_lgbm.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # 2. TreeSHAP on representative OpenAQ Test sample (n=1,500)
    te_strict = test_df.loc[get_eval_masks(test_df)["openaq_strict"]].copy()
    sample_df = te_strict.sample(n=min(1500, len(te_strict)), random_state=42).reset_index(drop=True)

    X_lgb = sample_df[feats].copy()
    if "station_name" in X_lgb.columns:
        X_lgb["station_name"] = pd.Categorical(X_lgb["station_name"], categories=cat_list)

    explainer = shap.TreeExplainer(booster)
    shap_vals = explainer.shap_values(X_lgb)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]

    X_disp = X_lgb.copy()
    if "station_name" in X_disp.columns:
        X_disp["station_name"] = X_disp["station_name"].cat.codes

    plt.figure(figsize=(9.5, 5.8), dpi=220)
    shap.summary_plot(shap_vals, X_disp, max_display=15, show=False)
    plt.title(
        f"TreeSHAP Summary — LightGBM V2 ({info['target_mode']} target, Test OpenAQ)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    plt.tight_layout()
    plt.savefig(reports_dir / "shap_summary_lgbm.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close("all")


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
    reports_dir = PROJECT_ROOT / "reports" / "v1_v2_lgbm"
    train_df, valid_df, test_df, data_info = load_and_prepare_data()

    pv1_va = pd.read_parquet(reports_dir / "preds_v1_valid.parquet")
    pv1_te = pd.read_parquet(reports_dir / "preds_v1_test.parquet")
    plgb_va = pd.read_parquet(reports_dir / "preds_lgbm_valid.parquet")
    plgb_te = pd.read_parquet(reports_dir / "preds_lgbm_test.parquet")

    for df_left, df_right in [(pv1_va, plgb_va), (pv1_te, plgb_te)]:
        assert (df_left["hour"] == df_right["hour"]).all() and (df_left["location_id"] == df_right["location_id"]).all()

    preds_valid = pv1_va.merge(plgb_va, on=["hour", "location_id"])
    preds_test = pv1_te.merge(plgb_te, on=["hour", "location_id"])

    with open(reports_dir / "v1_meta.json", "r", encoding="utf-8") as f:
        v1_meta = json.load(f)
    with open(reports_dir / "lgbm_meta.json", "r", encoding="utf-8") as f:
        lgbm_meta = json.load(f)

    coef_df = pd.read_csv(reports_dir / "v1_coefficients.csv")
    fi_df = pd.read_csv(reports_dir / "lgbm_feature_importance.csv")

    notes_map = {k: v["notes"] for k, v in v1_meta.items()}
    for k, v in lgbm_meta.items():
        notes_map[k] = f"{v['target_mode']}|{v['objective']}|{v['train_regime']}|iter={v['best_iteration']}"

    model_cols = [c for c in preds_test.columns if c not in ("hour", "location_id")]
    va_rows = [evaluate_predictions(valid_df, preds_valid[c].to_numpy(), c, "valid", notes_map.get(c, "")) for c in model_cols]
    te_rows = [evaluate_predictions(test_df, preds_test[c].to_numpy(), c, "test", notes_map.get(c, "")) for c in model_cols]

    metrics_valid = pd.concat(va_rows, ignore_index=True)
    metrics_test = pd.concat(te_rows, ignore_index=True)
    metrics_valid.to_csv(reports_dir / "metrics_valid.csv", index=False)
    metrics_test.to_csv(reports_dir / "metrics_test.csv", index=False)

    # Breakdowns by station, hour of day, season on Test (openaq_strict)
    st_rows = [evaluate_by_station(test_df, preds_test[c].to_numpy(), c, "openaq_strict") for c in model_cols]
    hr_rows = [evaluate_by_group(test_df, preds_test[c].to_numpy(), c, "hour_of_day", "openaq_strict") for c in model_cols]
    se_rows = [evaluate_by_group(test_df, preds_test[c].to_numpy(), c, "is_dry_season", "openaq_strict") for c in model_cols]

    st_df = pd.concat(st_rows, ignore_index=True)
    hr_df = pd.concat(hr_rows, ignore_index=True)
    se_df = pd.concat(se_rows, ignore_index=True)
    st_df.to_csv(reports_dir / "metrics_by_station.csv", index=False)
    hr_df.to_csv(reports_dir / "metrics_by_hour.csv", index=False)
    se_df.to_csv(reports_dir / "metrics_by_season.csv", index=False)

    # Label source proportions on train / valid / test
    src_ratios = {}
    for split_nm, sub_df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        vc = sub_df["pm25_source"].value_counts(normalize=True).to_dict()
        src_ratios[split_nm] = {str(k): round(float(v) * 100, 2) for k, v in vc.items()}

    exp_meta = {
        "git_commit": _git_hash(),
        "seed": 42,
        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "shap": shap.__version__,
        },
        "data_info": data_info,
        "source_ratios_percent": src_ratios,
        "v1_models": v1_meta,
        "lgbm_models": lgbm_meta,
    }
    with open(reports_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(exp_meta, f, indent=2)

    # Plots
    te_strict = metrics_test[metrics_test["subset"] == "openaq_strict"].copy()
    _plot_model_comparison(te_strict, reports_dir / "model_comparison.png")
    _plot_station_comparison(st_df, reports_dir / "station_comparison.png")
    _plot_error_by_hour(hr_df, reports_dir / "error_by_hour.png")
    _plot_timeseries_sample(test_df, preds_test, reports_dir / "timeseries_test_sample.png")
    _plot_v1_coefficients(coef_df, reports_dir / "v1_coefficients.png")
    _plot_lgbm_importance_and_shap(test_df, lgbm_meta, fi_df, reports_dir)

    # Markdown report
    te_oaq_t = metrics_test[metrics_test["subset"] == "openaq_t"].copy()
    te_mixed = metrics_test[metrics_test["subset"] == "all_mixed"].copy()

    def _fmt_table(df_in: pd.DataFrame, include_notes: bool = True) -> pd.DataFrame:
        cols = ["model", "n", "mae", "rmse", "r2", "skill_vs_b0"] + (["notes"] if include_notes else [])
        t = df_in[cols].copy()
        t["skill_vs_b0"] = t["skill_vs_b0"].apply(lambda x: f"{x*100:+.2f}%" if not np.isnan(x) else "—")
        return t

    st_piv = (
        st_df[st_df["model"].isin(["B0_Persistence", "V1_Linear_Doc", "V1_Linear", "V1_Ridge", "LightGBM_V1", "LightGBM_V2"])]
        .pivot(index="station_name", columns="model", values="mae")
        .reindex(columns=["B0_Persistence", "V1_Linear_Doc", "V1_Linear", "V1_Ridge", "LightGBM_V1", "LightGBM_V2"])
        .sort_values("B0_Persistence", ascending=False)
        .reset_index()
    )

    se_piv = (
        se_df[se_df["model"].isin(["B0_Persistence", "V1_Linear", "V1_Ridge", "LightGBM_V1", "LightGBM_V2"])]
        .pivot(index="model", columns="is_dry_season", values="mae")
        .reindex(["B0_Persistence", "V1_Linear", "V1_Ridge", "LightGBM_V1", "LightGBM_V2"])
        .rename(columns={0: "Mùa mưa (tháng 9–10)", 1: "Mùa khô (tháng 11)"})
        .reset_index()
    )

    top10_fi = fi_df.head(10).copy()
    lgbm_v2_info = lgbm_meta["LightGBM_V2"]
    lgbm_v2_params = lgbm_v2_info["params"]

    md_lines = [
        "# Báo cáo Thực nghiệm — Mục 3.4 (V1 Linear/Ridge) & Mục 3.5 (V2 LightGBM)",
        "",
        f"- **Git commit:** `{exp_meta['git_commit']}` | **Seed:** `42`",
        f"- **Thư viện:** `scikit-learn {sklearn.__version__}`, `lightgbm {lgb.__version__}`, `shap {shap.__version__}`, `pandas {pd.__version__}`",
        (
            f"- **Dữ liệu sau làm sạch:** loại **{data_info['cleaned_negative_pm25_now']} dòng `-9999.0`** tại trạm Lưu Quang Vũ (tập Train) "
            f"và **{data_info['cleaned_negative_pm25_next']} dòng `pm25_next < 0`** + các dòng `pm25_next = NaN` cuối tập Test."
        ),
        (
            f"  - Train: `{data_info['rows']['train']:,}` dòng ({data_info['time_ranges']['train'][0]} → {data_info['time_ranges']['train'][1]}), "
            f"trong đó `{data_info['openaq_strict_rows']['train']:,}` dòng `openaq -> openaq` "
            f"(nguồn t: OpenAQ `{src_ratios['train'].get('openaq', 0):.1f}%`, OpenWeather `{src_ratios['train'].get('openweather', 0):.1f}%`, CAMS `{src_ratios['train'].get('cams_openmeteo', 0):.1f}%`)."
        ),
        (
            f"  - Valid: `{data_info['rows']['valid']:,}` dòng ({data_info['time_ranges']['valid'][0]} → {data_info['time_ranges']['valid'][1]}), "
            f"trong đó `{data_info['openaq_strict_rows']['valid']:,}` dòng `openaq -> openaq`."
        ),
        (
            f"  - Test: `{data_info['rows']['test']:,}` dòng ({data_info['time_ranges']['test'][0]} → {data_info['time_ranges']['test'][1]}), "
            f"trong đó `{data_info['openaq_strict_rows']['test']:,}` dòng `openaq -> openaq` "
            f"(nguồn t: OpenAQ `{src_ratios['test'].get('openaq', 0):.1f}%`, OpenWeather `{src_ratios['test'].get('openweather', 0):.1f}%`, CAMS `{src_ratios['test'].get('cams_openmeteo', 0):.1f}%`)."
        ),
        "- **Nguyên tắc chống rò rỉ (Leakage-free):**",
        "  - Chia dữ liệu hoàn toàn theo thời gian (`train` → `valid` → `test`), không có dòng trùng hoặc chồng lấn giờ giữa các tập.",
        "  - `SimpleImputer` và `StandardScaler` cho V1 chỉ `fit` trên tập `train`.",
        "  - Toàn bộ ablation, chọn `alpha` cho Ridge, chọn `target_mode` / `objective` / `train_regime`, early stopping và tuning siêu tham số của LightGBM chỉ dùng `valid` (`openaq_strict`); tập `test` chỉ chấm **1 lần** sau khi khóa cấu hình.",
        "  - Lưu ý giới hạn vật lý: biến thời tiết ERA5 trong archive là dữ liệu tái phân tích tại cùng giờ `t` (tương tự tài liệu `docs/mo-hinh-va-quy-trinh-train.md` mục 5.5); nếu triển khai realtime cần thay bằng weather forecast.",
        "",
        "---",
        "",
        "## 1. Bảng kết quả CHÍNH THỨC trên tập Test (`openaq_strict`: `t` và `t+1` đều OpenAQ, `n = 4,424`)",
        "",
        _df_to_md_table(_fmt_table(te_strict)),
        "",
        "## 2. Đối chiếu trên Test theo cờ `pm25_source == \"openaq\"` tại `t` (`openaq_t`, `n = 4,515`)",
        "",
        _df_to_md_table(_fmt_table(te_oaq_t, include_notes=False)),
        "",
        "## 3. Thí nghiệm phụ (Ablation Mixed — toàn bộ 6 trạm, `n = 9,096`)",
        "> *Lưu ý: Trên toàn bộ 6 trạm, 49.6% mẫu Test có nguồn OpenWeather và 0.8% từ CAMS; trạm Nguyễn Văn Cừ có 0% OpenAQ trên Valid & Test.*",
        "",
        _df_to_md_table(_fmt_table(te_mixed, include_notes=False)),
        "",
        "## 4. Phân tích V1 (Mục 3.4 — Hồi quy tuyến tính & Ridge)",
        "",
        "Các hệ số của mô hình V1 sau khi khóa cấu hình (trong không gian chuẩn hóa `coef_std` và đơn vị gốc `coef_raw`):",
        "",
        _df_to_md_table(coef_df[["model", "target_mode", "feature", "coef_std", "coef_raw", "effective_coef_raw_next"]]),
        "",
        "## 5. Cấu hình LightGBM V2 tối ưu trên Valid (Mục 3.5)",
        "",
        f"- **Target mode:** `{lgbm_v2_info['target_mode']}` | **Objective:** `{lgbm_v2_info['objective']}` | **Train regime:** `{lgbm_v2_info['train_regime']}` | **Best iteration:** `{lgbm_v2_info['best_iteration']}`",
        (
            f"- **Siêu tham số chính:** `num_leaves={lgbm_v2_params['num_leaves']}`, `max_depth={lgbm_v2_params['max_depth']}`, "
            f"`learning_rate={lgbm_v2_params['learning_rate']}`, `min_child_samples={lgbm_v2_params['min_child_samples']}`, "
            f"`subsample={lgbm_v2_params['subsample']}`, `colsample_bytree={lgbm_v2_params['colsample_bytree']}`, "
            f"`reg_alpha={lgbm_v2_params['reg_alpha']}`, `reg_lambda={lgbm_v2_params['reg_lambda']}`"
        ),
        "",
        "### Top 10 Feature Importance (Gain) của LightGBM V2",
        "",
        _df_to_md_table(top10_fi),
        "",
        "## 6. Phân tích MAE theo từng trạm (Test `openaq_strict`, µg/m³)",
        "",
        _df_to_md_table(st_piv),
        "",
        "## 7. Phân tích MAE theo mùa trên tập Test (`openaq_strict`, µg/m³)",
        "",
        _df_to_md_table(se_piv),
        "",
        "## 8. Biểu đồ đã xuất trong `reports/v1_v2_lgbm/`",
        "- `model_comparison.png` — So sánh MAE, RMSE, R² & Skill vs B0",
        "- `station_comparison.png` — MAE theo từng trạm",
        "- `error_by_hour.png` — MAE theo giờ trong ngày (0–23h)",
        "- `timeseries_test_sample.png` — Chuỗi thời gian Thực tế vs Dự báo (ĐHBK & OceanPark, 10 ngày tháng 11)",
        "- `v1_coefficients.png` — Hệ số chuẩn hóa của V1 Linear & V1 Ridge",
        "- `feature_importance_lgbm.png` — Top 15 Feature Importance (Gain vs Split) của LightGBM V2",
        "- `shap_summary_lgbm.png` — Giải thích vật lý bằng TreeSHAP cho LightGBM V2",
    ]

    with open(reports_dir / "KET_QUA_V1_LINEAR_V2_LIGHTGBM.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n=== FINAL TEST REPORT (openaq_strict) ===")
    print(te_strict[["model", "n", "mae", "rmse", "r2", "skill_vs_b0"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

