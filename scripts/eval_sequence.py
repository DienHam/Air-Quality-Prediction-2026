"""Evaluation metrics, breakdown tables, and diagnostic plots for V4 sequence models."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, mae_b0: float | None = None) -> dict:
    """Compute MAE, RMSE, sample count, and skill vs B0 persistence."""
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "mae": np.nan, "rmse": np.nan, "skill_vs_b0": np.nan}
    err = y_pred[mask] - y_true[mask]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    skill = float(1.0 - mae / mae_b0) if (mae_b0 is not None and mae_b0 > 0) else np.nan
    return {"n": n, "mae": mae, "rmse": rmse, "skill_vs_b0": skill}


def _evaluate_group(df: pd.DataFrame, group_cols: list[str], model_cols: list[str]) -> pd.DataFrame:
    """Evaluate all models + B0 grouped by specified metadata columns."""
    rows = []
    for keys, sub in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y_true = sub["y_true"].to_numpy()
        b0_res = compute_metrics(y_true, sub["B0_persistence"].to_numpy())
        mae_b0 = b0_res["mae"]

        base_info = dict(zip(group_cols, keys))
        for col in model_cols:
            y_pred = sub[col].to_numpy()
            # Recompute B0 MAE on the exact valid mask of col (important for B1 with edge NaNs).
            valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
            if col == "B1_seasonal":
                b0_on_mask = compute_metrics(y_true[valid_mask], sub["B0_persistence"].to_numpy()[valid_mask])["mae"]
            else:
                b0_on_mask = mae_b0
            res = compute_metrics(y_true, y_pred, mae_b0=b0_on_mask)
            rows.append({**base_info, "model": col, **res})
    return pd.DataFrame(rows)


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def generate_reports(
    pred_df: pd.DataFrame,
    histories: dict[str, list[dict]],
    audit: dict,
    feature_names: list[str],
    run_args: dict,
    out_dir: Path,
) -> dict[str, pd.DataFrame]:
    """Save metrics CSVs, test predictions, reproducibility JSON, and diagnostic plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pred_df.copy()
    target_dt = pd.to_datetime(df["target_hour"])
    df["hour_of_day"] = target_dt.dt.hour
    df["season"] = np.where(target_dt.dt.month.isin([11, 12, 1, 2, 3, 4]), "dry_11_4", "rainy_5_10")

    baseline_cols = ["B0_persistence", "B1_seasonal", "B2_ma3h", "B2_ma24h"]
    seq_cols = [c for c in df.columns if c.startswith("V4_")]
    model_cols = baseline_cols + seq_cols

    def _summarize_subset(sub: pd.DataFrame, subset_label: str) -> pd.DataFrame:
        y_true = sub["y_true"].to_numpy()
        b0_full = compute_metrics(y_true, sub["B0_persistence"].to_numpy())["mae"]
        records = []
        for col in model_cols:
            y_pred = sub[col].to_numpy()
            mask = np.isfinite(y_true) & np.isfinite(y_pred)
            b0_ref = compute_metrics(y_true[mask], sub["B0_persistence"].to_numpy()[mask])["mae"] if col == "B1_seasonal" else b0_full
            res = compute_metrics(y_true, y_pred, mae_b0=b0_ref)
            records.append({"subset": subset_label, "model": col, **res})
        return pd.DataFrame(records)

    overall_parts = [_summarize_subset(df, "all")]
    if "pm25_source_next" in df.columns and (df["pm25_source_next"] != "openaq").any():
        oaq_sub = df[df["pm25_source_next"] == "openaq"]
        if len(oaq_sub) > 0:
            overall_parts.append(_summarize_subset(oaq_sub, "openaq_only"))
    metrics_test = pd.concat(overall_parts, ignore_index=True)

    # For breakdowns, prefer official OpenAQ labels if mixed labels exist.
    eval_df = df[df["pm25_source_next"] == "openaq"] if (df["pm25_source_next"] == "openaq").any() else df
    by_station = _evaluate_group(eval_df, ["location_id", "station_name"], model_cols)
    by_hour = _evaluate_group(eval_df, ["hour_of_day"], model_cols)
    by_season = _evaluate_group(eval_df, ["season"], model_cols)

    metrics_test.to_csv(out_dir / "metrics_test.csv", index=False)
    by_station.to_csv(out_dir / "metrics_by_station.csv", index=False)
    by_hour.to_csv(out_dir / "metrics_by_hour.csv", index=False)
    by_season.to_csv(out_dir / "metrics_by_season.csv", index=False)
    df.to_parquet(out_dir / "test_predictions.parquet", index=False)

    metadata = {
        "audit": audit,
        "features": feature_names,
        "run_args": run_args,
        "git_commit": _git_commit_hash(),
        "versions": {
            "torch": torch.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    _plot_training_curves(histories, out_dir / "training_curves.png")
    _plot_mae_by_station(by_station, out_dir / "mae_by_station.png")
    _plot_mae_by_hour(by_hour, out_dir / "mae_by_hour.png")
    _plot_sample_timeseries(eval_df, seq_cols, out_dir / "forecast_sample_timeseries.png")

    return {
        "metrics_test": metrics_test,
        "metrics_by_station": by_station,
        "metrics_by_hour": by_hour,
        "metrics_by_season": by_season,
    }


def generate_valid_only_reports(
    valid_summary: pd.DataFrame,
    histories: dict[str, list[dict]],
    audit: dict,
    feature_names: list[str],
    run_args: dict,
    out_dir: Path,
) -> pd.DataFrame:
    """Save validation-only metrics, metadata JSON, and training curves without touching test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_summary.to_csv(out_dir / "metrics_valid.csv", index=False)

    metadata = {
        "audit": audit,
        "features": feature_names,
        "run_args": run_args,
        "git_commit": _git_commit_hash(),
        "versions": {
            "torch": torch.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    _plot_training_curves(histories, out_dir / "training_curves.png")
    return valid_summary


def _plot_training_curves(histories: dict[str, list[dict]], path: Path) -> None:
    if not histories:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, hist in histories.items():
        epochs = [h["epoch"] for h in hist]
        tr_loss = [h["train_mae"] for h in hist]
        va_loss = [h["valid_mae"] for h in hist]
        ax.plot(epochs, tr_loss, linestyle="--", alpha=0.6, label=f"{name} train")
        ax.plot(epochs, va_loss, linewidth=2, label=f"{name} valid")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MAE (ug/m3)")
    ax.set_title("V4 Sequence Models Training & Validation MAE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_mae_by_station(by_station: pd.DataFrame, path: Path) -> None:
    if by_station.empty:
        return
    keep = ["B0_persistence"] + [m for m in by_station["model"].unique() if m.startswith("V4_")]
    piv = by_station[by_station["model"].isin(keep)].pivot(index="station_name", columns="model", values="mae")
    ax = piv.plot(kind="bar", figsize=(9, 4.8))
    ax.set_ylabel("Test MAE (ug/m3)")
    ax.set_title("Test MAE by Station (B0 vs V4 Sequence Models)")
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_mae_by_hour(by_hour: pd.DataFrame, path: Path) -> None:
    if by_hour.empty:
        return
    keep = ["B0_persistence"] + [m for m in by_hour["model"].unique() if m.startswith("V4_")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m in keep:
        sub = by_hour[by_hour["model"] == m].sort_values("hour_of_day")
        ax.plot(sub["hour_of_day"], sub["mae"], marker="o", markersize=3, label=m)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Target Hour (Asia/Ho_Chi_Minh)")
    ax.set_ylabel("Test MAE (ug/m3)")
    ax.set_title("Test MAE by Hour of Day")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close()


def _plot_sample_timeseries(eval_df: pd.DataFrame, seq_cols: list[str], path: Path) -> None:
    if eval_df.empty:
        return
    # Pick the station with the most test rows and show the last 14 days (336 hours).
    best_st = eval_df["station_name"].value_counts().index[0]
    sub = eval_df[eval_df["station_name"] == best_st].sort_values("target_hour").tail(336)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(sub["target_hour"], sub["y_true"], color="black", linewidth=1.6, label="Observed (y)")
    ax.plot(sub["target_hour"], sub["B0_persistence"], color="gray", linestyle=":", alpha=0.8, label="B0 Persistence")
    for col in seq_cols:
        ax.plot(sub["target_hour"], sub[col], linewidth=1.2, alpha=0.9, label=col)
    ax.set_title(f"PM2.5 t+1 Test Forecast — {best_st} (last {len(sub)} valid hours)")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
