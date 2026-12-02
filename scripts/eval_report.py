"""
Final evaluation, valid-only ensemble blending, multi-dimensional error analysis,
native TreeSHAP interpretability plots, and comprehensive Markdown report generation.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import catboost
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, load_and_prepare_data
from eval_utils import (
    evaluate_by_group,
    evaluate_by_station,
    evaluate_predictions,
    get_eval_masks,
    regression_metrics,
)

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


def _find_best_blend_weight(y_true: np.ndarray, p_xgb: np.ndarray, p_cat: np.ndarray) -> float:
    best_w, best_mae = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 41):
        mae = float(np.mean(np.abs(w * p_xgb + (1.0 - w) * p_cat - y_true)))
        if mae < best_mae:
            best_mae = mae
            best_w = float(w)
    return round(best_w, 4)


def _plot_model_comparison(test_strict: pd.DataFrame, out_path: Path) -> None:
    order = [
        "B1_Seasonal_24h",
        "B2b_MA_24h",
        "B2a_MA_3h",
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

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=220)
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
    # Panel 1: MAE
    ax = axes[0]
    bars = ax.barh(y_pos, sub["mae"], color=colors, height=0.65)
    b0_mae = float(sub.loc[sub["model"] == "B0_Persistence", "mae"].iloc[0])
    ax.axvline(b0_mae, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Mốc B0 = {b0_mae:.2f}")
    for bar, val, sk in zip(bars, sub["mae"], sub["skill_vs_b0"]):
        txt = f"{val:.2f} ({sk*100:+.1f}%)" if not np.isnan(sk) else f"{val:.2f}"
        ax.text(
            val + 0.25, bar.get_y() + bar.get_height() / 2, txt,
            va="center", fontsize=8.2, fontweight="bold", color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6), zorder=5,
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

    # Panel 2: RMSE
    ax = axes[1]
    bars2 = ax.barh(y_pos, sub["rmse"], color=colors, height=0.65)
    b0_rmse = float(sub.loc[sub["model"] == "B0_Persistence", "rmse"].iloc[0])
    ax.axvline(b0_rmse, color="#b91c1c", linestyle="--", linewidth=1.1, label=f"Mốc B0 = {b0_rmse:.2f}")
    for bar, val, r2 in zip(bars2, sub["rmse"], sub["r2"]):
        ax.text(
            val + 0.3, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} (R²={r2:.3f})", va="center", fontsize=8.1, color="#0f172a",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6), zorder=5,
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
    ax.set_xticklabels([f"{s}\n(n={st_ns[s]})" for s in stations], fontsize=9.0, fontweight="bold")
    ax.set_ylabel("MAE trên Test OpenAQ chặt (µg/m³)", fontsize=9.5)
    ax.set_title("So sánh MAE theo từng trạm quan trắc (Test OpenAQ chặt — Nguyễn Văn Cừ 0% OpenAQ)", fontsize=10.5, fontweight="bold", pad=10)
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

    # Pick a clean 10-day dry-season window in November 2026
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
) -> None:
    # Load locked V3 models
    xgb_info = xgb_meta["XGBoost_V3"]
    cat_info = cat_meta["CatBoost_V3"]

    xgb_model = xgb.XGBRegressor()
    xgb_model.load_model(str(PROJECT_ROOT / xgb_info["model_path"]))
    xgb_feats = xgb_info["features"]

    cat_model = CatBoostRegressor()
    cat_model.load_model(str(PROJECT_ROOT / cat_info["model_path"]))
    cat_feats = cat_info["features"]
    cat_cols = cat_info["cat_features"]

    # 1. Feature Importance side-by-side (Top 15)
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

    # 2. Native TreeSHAP on representative OpenAQ Test sample (n=1,500)
    te_strict = test_df.loc[get_eval_masks(test_df)["openaq_strict"]].copy()
    sample_df = te_strict.sample(n=min(1500, len(te_strict)), random_state=42).reset_index(drop=True)

    # XGBoost native TreeSHAP via pred_contribs=True
    X_xgb = sample_df[xgb_feats].copy()
    if "station_name" in X_xgb.columns:
        X_xgb["station_name"] = X_xgb["station_name"].astype("category")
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

    # CatBoost native TreeSHAP via get_feature_importance(type='ShapValues')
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
    train_df, valid_df, test_df, data_info = load_and_prepare_data()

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

    # Merge all predictions (strict row order verified)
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

    # Valid-only blending weight optimization (openaq_strict)
    va_strict = get_eval_masks(valid_df)["openaq_strict"]
    y_va_strict = valid_df.loc[va_strict, "target_next"].to_numpy(dtype=float)

    w_v2 = _find_best_blend_weight(
        y_va_strict,
        preds_valid.loc[va_strict, "XGBoost_V2"].to_numpy(),
        preds_valid.loc[va_strict, "CatBoost_V2"].to_numpy(),
    )
    w_v3 = _find_best_blend_weight(
        y_va_strict,
        preds_valid.loc[va_strict, "XGBoost_V3"].to_numpy(),
        preds_valid.loc[va_strict, "CatBoost_V3"].to_numpy(),
    )

    preds_valid["Ensemble_V2"] = w_v2 * preds_valid["XGBoost_V2"] + (1.0 - w_v2) * preds_valid["CatBoost_V2"]
    preds_test["Ensemble_V2"] = w_v2 * preds_test["XGBoost_V2"] + (1.0 - w_v2) * preds_test["CatBoost_V2"]

    preds_valid["Ensemble_V3"] = w_v3 * preds_valid["XGBoost_V3"] + (1.0 - w_v3) * preds_valid["CatBoost_V3"]
    preds_test["Ensemble_V3"] = w_v3 * preds_test["XGBoost_V3"] + (1.0 - w_v3) * preds_test["CatBoost_V3"]

    model_cols = [c for c in preds_valid.columns if c not in ("hour", "location_id")]

    valid_rows, test_rows = [], []
    station_rows, hour_rows, season_rows = [], [], []
    for m in model_cols:
        note = ""
        if m == "Ensemble_V2":
            note = f"{w_v2:.2f}*XGB_V2 + {1-w_v2:.2f}*Cat_V2 (weight tuned on valid)"
        elif m == "Ensemble_V3":
            note = f"{w_v3:.2f}*XGB_V3 + {1-w_v3:.2f}*Cat_V3 (weight tuned on valid)"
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

    # Save reproducibility metadata
    exp_meta = {
        "git_commit": _git_hash(),
        "seed": 42,
        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgb.__version__,
            "catboost": catboost.__version__,
            "shap": shap.__version__,
        },
        "data_info": data_info,
        "ensemble_weights_valid_tuned": {
            "Ensemble_V2": {"xgb": w_v2, "catboost": round(1.0 - w_v2, 4)},
            "Ensemble_V3": {"xgb": w_v3, "catboost": round(1.0 - w_v3, 4)},
        },
        "xgboost_locked": xgb_meta,
        "catboost_locked": cat_meta,
    }
    with open(reports_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(exp_meta, f, indent=2)

    # Generate all plots
    test_strict = metrics_test[metrics_test["subset"] == "openaq_strict"].copy()
    _plot_model_comparison(test_strict, reports_dir / "model_comparison.png")
    _plot_station_comparison(metrics_station, reports_dir / "station_comparison.png")
    _plot_error_by_hour(metrics_hour, reports_dir / "error_by_hour.png")
    _plot_timeseries_sample(test_df, preds_test, reports_dir / "timeseries_test_sample.png")
    _plot_feature_importance_and_shap(test_df, xgb_meta, cat_meta, reports_dir)

    # Generate clean Vietnamese Markdown report ready for IT3160 report
    key_models = [
        "B0_Persistence", "B1_Seasonal_24h", "B2a_MA_3h",
        "V1_Ridge_OpenAQTrain",
        "XGBoost_V1", "CatBoost_V1",
        "XGBoost_V2", "CatBoost_V2", "Ensemble_V2",
        "XGBoost_V3", "CatBoost_V3", "Ensemble_V3",
    ]
    tbl_strict = test_strict[test_strict["model"].isin(key_models)][["model", "n", "mae", "rmse", "r2", "skill_vs_b0", "notes"]].copy()
    tbl_strict["skill_vs_b0"] = tbl_strict["skill_vs_b0"].map(lambda x: f"{x*100:+.2f}%")

    test_oaq_t = metrics_test[(metrics_test["subset"] == "openaq_t") & (metrics_test["model"].isin(key_models))][["model", "n", "mae", "rmse", "r2", "skill_vs_b0"]].copy()
    test_oaq_t["skill_vs_b0"] = test_oaq_t["skill_vs_b0"].map(lambda x: f"{x*100:+.2f}%")

    test_mixed = metrics_test[(metrics_test["subset"] == "all_mixed") & (metrics_test["model"].isin(key_models))][["model", "n", "mae", "rmse", "r2", "skill_vs_b0"]].copy()
    test_mixed["skill_vs_b0"] = test_mixed["skill_vs_b0"].map(lambda x: f"{x*100:+.2f}%")

    st_piv = (
        metrics_station[(metrics_station["subset"] == "openaq_strict") & (metrics_station["model"].isin(["B0_Persistence", "V1_Ridge_OpenAQTrain", "XGBoost_V2", "CatBoost_V2", "XGBoost_V3", "CatBoost_V3", "Ensemble_V3"]))]
        .pivot(index="station_name", columns="model", values="mae")
        .reindex(["DHBK", "OceanPark", "Nhan Chinh", "Minh Khai", "Luu Quang Vu"])
        .reset_index()
    )
    st_piv = st_piv[["station_name", "B0_Persistence", "V1_Ridge_OpenAQTrain", "XGBoost_V2", "CatBoost_V2", "XGBoost_V3", "CatBoost_V3", "Ensemble_V3"]]

    sea_piv = (
        metrics_season[metrics_season["model"].isin(["B0_Persistence", "V1_Ridge_OpenAQTrain", "XGBoost_V2", "CatBoost_V2", "XGBoost_V3", "CatBoost_V3", "Ensemble_V3"])]
        .pivot(index="model", columns="is_dry_season", values="mae")
        .rename(columns={0: "Mùa mưa (tháng 9–10)", 1: "Mùa khô (tháng 11)"})
        .reindex(["B0_Persistence", "V1_Ridge_OpenAQTrain", "XGBoost_V2", "CatBoost_V2", "XGBoost_V3", "CatBoost_V3", "Ensemble_V3"])
        .reset_index()
    )

    md = f"""# Báo cáo Kết quả Thực nghiệm — XGBoost & CatBoost (PM2.5 t+1 Hà Nội)

- **Git commit:** `{exp_meta['git_commit']}` | **Seed:** `42`
- **Thư viện:** `xgboost {xgb.__version__}`, `catboost {catboost.__version__}`, `scikit-learn {sklearn.__version__}`, `shap {shap.__version__}`
- **Dữ liệu sau làm sạch:** loại **57 dòng `-9999.0`** tại trạm Lưu Quang Vũ (tập Train) và **6 dòng `pm25_next = NaN`** cuối tập Test.
  - Train: `{data_info['rows']['train']:,}` dòng ({data_info['time_ranges']['train'][0]} → {data_info['time_ranges']['train'][1]}), trong đó `{data_info['openaq_strict_rows']['train']:,}` dòng `openaq -> openaq`.
  - Valid: `{data_info['rows']['valid']:,}` dòng ({data_info['time_ranges']['valid'][0]} → {data_info['time_ranges']['valid'][1]}), trong đó `{data_info['openaq_strict_rows']['valid']:,}` dòng `openaq -> openaq` (100% mùa mưa).
  - Test: `{data_info['rows']['test']:,}` dòng ({data_info['time_ranges']['test'][0]} → {data_info['time_ranges']['test'][1]}), trong đó `{data_info['openaq_strict_rows']['test']:,}` dòng `openaq -> openaq`.
- **Nguyên tắc chống rò rỉ:** Toàn bộ ablation, tinh chỉnh siêu tham số và trọng số Ensemble (`Ensemble_V2`: `{w_v2:.2f}` XGB + `{1-w_v2:.2f}` Cat; `Ensemble_V3`: `{w_v3:.2f}` XGB + `{1-w_v3:.2f}` Cat) đều chọn **duy nhất trên `valid` (`openaq_strict`)**; tập `test` chỉ chấm **1 lần** sau khi khóa cấu hình.

---

## 1. Bảng kết quả CHÍNH THỨC trên tập Test (`openaq_strict`: `t` và `t+1` đều OpenAQ, `n = 4,424`)

{_df_to_md_table(tbl_strict)}

## 2. Đối chiếu trên Test theo cờ `pm25_source == "openaq"` tại `t` (`openaq_t`, `n = 4,515`)

{_df_to_md_table(test_oaq_t)}

## 3. Thí nghiệm phụ (Ablation Mixed — toàn bộ 6 trạm, `n = 9,096`)
> *Lưu ý: Tỉ lệ nguồn trên tập Test là 49.6% OpenAQ, 49.6% OpenWeather, 0.8% CAMS. Trạm Nguyễn Văn Cừ có 0% OpenAQ trên Valid & Test.*

{_df_to_md_table(test_mixed)}

## 4. Phân tích MAE theo từng trạm (Test `openaq_strict`, µg/m³)

{_df_to_md_table(st_piv)}

## 5. Phân tích MAE theo mùa trên tập Test (`openaq_strict`, µg/m³)

{_df_to_md_table(sea_piv)}

## 6. Biểu đồ đã xuất trong `reports/models/`
- `model_comparison.png` — So sánh MAE, RMSE, R² & Skill vs B0
- `station_comparison.png` — MAE theo từng trạm
- `error_by_hour.png` — MAE theo giờ trong ngày (0–23h)
- `timeseries_test_sample.png` — Chuỗi thời gian Thực tế vs Dự báo (ĐHBK & OceanPark, 10 ngày tháng 11)
- `feature_importance.png` — Top 15 Feature Importance (XGBoost Gain vs CatBoost PredictionValuesChange)
- `shap_summary_xgb.png` & `shap_summary_cat.png` — Giải thích vật lý bằng TreeSHAP
"""
    (reports_dir / "KET_QUA_THU_NGHIEM.md").write_text(md, encoding="utf-8")

    print("=== FINAL TEST REPORT (openaq_strict) ===")
    print(tbl_strict.to_string(index=False))
    print(f"\nEnsemble weights (tuned on valid): V2_xgb={w_v2:.2f}, V3_xgb={w_v3:.2f}")
    print("All CSVs, plots, and KET_QUA_THU_NGHIEM.md saved to:", reports_dir)


if __name__ == "__main__":
    main()
