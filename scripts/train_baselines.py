"""
Train and evaluate Baselines (B0 Persistence, B1 Seasonal, B2a/B2b Moving Average)
and V1 Linear/Ridge models on valid and test splits.
Saves predictions to reports/models/preds_baselines.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, get_feature_sets, load_and_prepare_data
from eval_utils import evaluate_predictions, get_eval_masks


def main() -> None:
    out_dir = PROJECT_ROOT / "reports" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df, info = load_and_prepare_data()
    fsets = get_feature_sets()

    preds_valid = pd.DataFrame({"hour": valid_df["hour"], "location_id": valid_df["location_id"]})
    preds_test = pd.DataFrame({"hour": test_df["hour"], "location_id": test_df["location_id"]})

    # 1. Heuristic baselines (no fitting)
    preds_valid["B0_Persistence"] = valid_df["pm25_now"].to_numpy()
    preds_test["B0_Persistence"] = test_df["pm25_now"].to_numpy()

    preds_valid["B1_Seasonal_24h"] = valid_df["pm25_lag24_clean"].to_numpy()
    preds_test["B1_Seasonal_24h"] = test_df["pm25_lag24_clean"].to_numpy()

    preds_valid["B2a_MA_3h"] = valid_df["roll_mean_3h"].to_numpy()
    preds_test["B2a_MA_3h"] = test_df["roll_mean_3h"].to_numpy()

    preds_valid["B2b_MA_24h"] = valid_df["roll_mean_24h"].to_numpy()
    preds_test["B2b_MA_24h"] = test_df["roll_mean_24h"].to_numpy()

    # 2. V1 Ridge — (a) with pm25_now + lag1 + lag24 + wind_speed_10m, (b) doc literal lag1+lag24+wind
    tr_oaq = get_eval_masks(train_df)["openaq_strict"]

    for name, cols, mask_tr, note in [
        ("V1_Ridge_DocLagOnly", fsets["V1_doc"], np.ones(len(train_df), dtype=bool), "Only lag1(t-1), lag24, wind"),
        ("V1_Ridge_AllTrain", fsets["V1"], np.ones(len(train_df), dtype=bool), "pm25_now(t), lag1, lag24, wind (all train)"),
        ("V1_Ridge_OpenAQTrain", fsets["V1"], tr_oaq, "pm25_now(t), lag1, lag24, wind (OpenAQ train)"),
    ]:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0)),
            ]
        )
        pipe.fit(train_df.loc[mask_tr, cols], train_df.loc[mask_tr, "target_next"])
        preds_valid[name] = np.clip(pipe.predict(valid_df[cols]), 0.0, None)
        preds_test[name] = np.clip(pipe.predict(test_df[cols]), 0.0, None)

    # Evaluate all baselines
    all_rows = []
    for col in [c for c in preds_valid.columns if c not in ("hour", "location_id")]:
        all_rows.append(evaluate_predictions(valid_df, preds_valid[col].to_numpy(), col, split_name="valid"))
        all_rows.append(evaluate_predictions(test_df, preds_test[col].to_numpy(), col, split_name="test"))

    res_df = pd.concat(all_rows, ignore_index=True)
    res_df.to_csv(out_dir / "metrics_baselines.csv", index=False)
    preds_valid.to_parquet(out_dir / "preds_baselines_valid.parquet", index=False)
    preds_test.to_parquet(out_dir / "preds_baselines_test.parquet", index=False)

    print("=== BASELINES SUMMARY (openaq_strict) ===")
    view = res_df[res_df["subset"] == "openaq_strict"][["split", "model", "n", "mae", "rmse", "r2", "skill_vs_b0"]]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
