"""
Score saved test predictions on OpenAQ-strict rows of three stations only:
Nhan Chinh, DHBK and OceanPark. No model is retrained.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, load_and_prepare_data
from eval_utils import get_eval_masks

IMPORTED = PROJECT_ROOT / "reports" / "imported_models"
OUT_DIR = PROJECT_ROOT / "reports" / "ensemble_v4"
STATION_KEYS = ("Nhan Chinh", "DHBK", "OceanPark")
KEYS = ["hour", "location_id"]


def _plain(name: str) -> str:
    table = str.maketrans("ĐđâấầẩẫậÂ", "DdaaaaaaA")
    return name.translate(table).replace(" ", "").lower()


def load_strict_test() -> pd.DataFrame:
    _, _, test_df, _ = load_and_prepare_data()
    strict = test_df.loc[get_eval_masks(test_df)["openaq_strict"]]
    strict = strict[["hour", "location_id", "station_name", "pm25_now", "target_next"]]
    return strict.sort_values(KEYS).reset_index(drop=True)


def attach_predictions(base: pd.DataFrame) -> pd.DataFrame:
    out = base.rename(columns={"pm25_now": "B0"}).copy()

    # Foundation CSVs carry no keys; they were written in (hour, location_id) order.
    for name, stem in [
        ("TimesFM-3", "timesfm3"),
        ("Chronos-2", "chronos2"),
        ("DLinear", "dlinear"),
        ("iTransformer", "itransformer"),
        ("PatchTST", "patchtst"),
    ]:
        csv = pd.read_csv(IMPORTED / "foundation" / f"preds_{stem}_test.csv")
        if len(csv) != len(out):
            raise ValueError(f"{name}: {len(csv)} rows, expected {len(out)}")
        if not (
            np.allclose(csv["y_true"], out["target_next"], atol=1e-4)
            and np.allclose(csv["b0"], out["B0"], atol=1e-4)
        ):
            raise ValueError(f"{name}: row order does not match the test set")
        out[name] = csv["y_pred"].to_numpy()

    def merge(path: Path, columns: dict, hour_col: str = "hour") -> None:
        nonlocal out
        frame = pd.read_parquet(path).rename(columns={hour_col: "hour", **columns})
        frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert(out["hour"].dt.tz)
        out = out.merge(frame[KEYS + list(columns.values())], on=KEYS, how="left", validate="one_to_one")

    merge(OUT_DIR / "preds_test.parquet", {c: c for c in ["XGBoost_V4", "CatBoost_V4", "Ensemble_V4"]})
    retrained = PROJECT_ROOT / "reports" / "ensemble_v4_3st" / "preds_test.parquet"
    if retrained.exists():
        merge(retrained, {c: f"{c}_3st" for c in ["XGBoost_V4", "CatBoost_V4", "Ensemble_V4"]})
    merge(IMPORTED / "xgb" / "preds_xgb_test.parquet", {"XGBoost_V3": "XGBoost_V3"})
    merge(IMPORTED / "xgb" / "preds_cat_test.parquet", {"CatBoost_V3": "CatBoost_V3"})
    # Locked 3-station V3 weight from origin/xgboost_catboost experiment_metadata.json.
    out["Ensemble_V3"] = 0.6053 * out["XGBoost_V3"] + 0.3947 * out["CatBoost_V3"]
    merge(IMPORTED / "lgbm" / "preds_lgbm_test.parquet", {"LightGBM_V2": "LightGBM_V2"})
    merge(
        IMPORTED / "v4" / "test_predictions.parquet",
        {"V4_LSTM": "LSTM", "V4_NBEATS": "N-BEATS", "V4_TFT": "TFT"},
        hour_col="t_hour",
    )
    return out


def score(frame: pd.DataFrame, model: str) -> dict:
    err = frame[model] - frame["target_next"]
    mae = err.abs().mean()
    b0_mae = (frame["B0"] - frame["target_next"]).abs().mean()
    return {
        "model": model,
        "n": int(err.notna().sum()),
        "mae": mae,
        "rmse": float(np.sqrt((err**2).mean())),
        "skill_vs_b0": 1.0 - mae / b0_mae,
    }


def day_bootstrap(frame: pd.DataFrame, model_a: str, model_b: str, n_boot: int = 5000) -> tuple:
    """MAE(a) - MAE(b) with a 95% interval, resampling whole days."""
    diff = (frame[model_a] - frame["target_next"]).abs() - (frame[model_b] - frame["target_next"]).abs()
    daily = diff.groupby(frame["hour"].dt.date).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(42)
    picks = rng.integers(0, len(daily), size=(n_boot, len(daily)))
    sample = daily[picks].sum(axis=1)
    low, high = np.percentile(sample[:, 0] / sample[:, 1], [2.5, 97.5])
    return diff.mean(), low, high, len(daily)


def main() -> None:
    frame = attach_predictions(load_strict_test())
    wanted = [_plain(k) for k in STATION_KEYS]
    keep = frame["station_name"].map(lambda s: any(k in _plain(s) for k in wanted))
    subset = frame.loc[keep].reset_index(drop=True)
    print("Stations:", subset["station_name"].value_counts().to_dict())

    models = [c for c in frame.columns if c not in ("hour", "location_id", "station_name", "target_next")]
    missing = subset[models].isna().sum()
    if missing.any():
        print("Missing predictions:", missing[missing > 0].to_dict())

    overall = pd.DataFrame([score(subset, m) for m in models]).sort_values("mae")
    all_stations = {m: score(frame, m)["mae"] for m in models}
    overall["mae_all_stations"] = overall["model"].map(all_stations)
    overall.to_csv(OUT_DIR / "metrics_3_stations.csv", index=False)
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    by_station = pd.DataFrame(
        {name: {m: score(part, m)["mae"] for m in models} for name, part in subset.groupby("station_name")}
    ).loc[overall["model"]]
    by_station.to_csv(OUT_DIR / "metrics_3_stations_by_station.csv", index_label="model")
    print(by_station.to_string(float_format=lambda x: f"{x:.4f}"))

    pairs = [("Ensemble_V4", other) for other in ["TimesFM-3", "Chronos-2", "Ensemble_V3"]]
    if "Ensemble_V4_3st" in subset.columns:
        pairs += [("Ensemble_V4_3st", other) for other in ["Ensemble_V4", "TimesFM-3", "Chronos-2"]]
    for model, other in pairs:
        delta, low, high, days = day_bootstrap(subset, model, other)
        print(f"{model} - {other}: {delta:+.4f} [{low:+.4f}, {high:+.4f}] over {days} days")


if __name__ == "__main__":
    main()
