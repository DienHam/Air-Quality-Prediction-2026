"""
Train and evaluate Baselines (B0 Persistence, B1 Seasonal t-23, B1_Lag24_Offset,
B2a MA_3h, B2b MA_24h, B2c EWMA alpha=0.9) and V1 Linear/Ridge models strictly
trained on the 3 high-coverage OpenAQ stations (Nhan Chinh, DHBK, OceanPark)
using splits_v2. Includes fine interior-bracketed Ridge alpha sweep on valid (openaq_main3).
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

from common_data import PROJECT_ROOT, PURE_OPENAQ_STATIONS, TRAINED_STATION_NAMES, get_feature_sets, load_and_prepare_data
from eval_utils import evaluate_predictions, get_eval_masks, regression_metrics


def main() -> None:
    out_dir = PROJECT_ROOT / "reports" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df, _ = load_and_prepare_data()
    fsets = get_feature_sets()

    # Strictly train on the 3 clean high-coverage stations only
    train_3st = train_df[train_df["location_id"].isin(PURE_OPENAQ_STATIONS)].reset_index(drop=True)
    assert set(train_3st["station_name"].unique()) == set(TRAINED_STATION_NAMES)
    assert len(train_3st) == 21144, f"Expected 21144 3-station train rows, got {len(train_3st)}"

    preds_valid = pd.DataFrame({"hour": valid_df["hour"], "location_id": valid_df["location_id"]})
    preds_test = pd.DataFrame({"hour": test_df["hour"], "location_id": test_df["location_id"]})

    # 1. Heuristic baselines (computed on regular 1h grid; no fitting)
    preds_valid["B0_Persistence"] = valid_df["pm25_now"].to_numpy()
    preds_test["B0_Persistence"] = test_df["pm25_now"].to_numpy()

    # Official B1 fixed in splits_v2: PM2.5(t-23), exact 24h before target t+1
    preds_valid["B1_Seasonal_24h"] = valid_df["pm25_lag23_clean"].to_numpy()
    preds_test["B1_Seasonal_24h"] = test_df["pm25_lag23_clean"].to_numpy()

    # Legacy 1-hour-offset B1 variant for empirical documentation (PM2.5(t-24))
    preds_valid["B1_Lag24_Offset"] = valid_df["pm25_lag24_clean"].to_numpy()
    preds_test["B1_Lag24_Offset"] = test_df["pm25_lag24_clean"].to_numpy()

    preds_valid["B2a_MA_3h"] = valid_df["roll_mean_3h"].to_numpy()
    preds_test["B2a_MA_3h"] = test_df["roll_mean_3h"].to_numpy()

    preds_valid["B2b_MA_24h"] = valid_df["roll_mean_24h"].to_numpy()
    preds_test["B2b_MA_24h"] = test_df["roll_mean_24h"].to_numpy()

    preds_valid["B2c_EWMA_09"] = valid_df["ewm_alpha_09"].to_numpy()
    preds_test["B2c_EWMA_09"] = test_df["ewm_alpha_09"].to_numpy()

    # 2. V1 Ridge — fine 1-factor alpha sweep on 3-station Valid (openaq_main3)
    tr_oaq = get_eval_masks(train_3st)["openaq_strict"]
    va_masks = get_eval_masks(valid_df)
    va_m3 = va_masks["openaq_main3"]
    va_strict = va_masks["openaq_strict"]

    b0_m3_mae = regression_metrics(
        valid_df.loc[va_m3, "target_next"].to_numpy(),
        valid_df.loc[va_m3, "pm25_now"].to_numpy(),
    )["mae"]
    b0_strict_mae = regression_metrics(
        valid_df.loc[va_strict, "target_next"].to_numpy(),
        valid_df.loc[va_strict, "pm25_now"].to_numpy(),
    )["mae"]

    alpha_grid = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
    ridge_sweep = []
    best_alpha, best_va_mae = 10.0, float("inf")
    for alpha in alpha_grid:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )
        pipe.fit(train_3st.loc[tr_oaq, fsets["V1"]], train_3st.loc[tr_oaq, "target_next"])
        p_va = np.clip(pipe.predict(valid_df[fsets["V1"]]), 0.0, None)
        m_m3 = regression_metrics(
            valid_df.loc[va_m3, "target_next"].to_numpy(),
            p_va[va_m3],
            b0_mae=b0_m3_mae,
        )
        m_st = regression_metrics(
            valid_df.loc[va_strict, "target_next"].to_numpy(),
            p_va[va_strict],
            b0_mae=b0_strict_mae,
        )
        ridge_sweep.append(
            {
                "alpha": alpha,
                "valid_main3_mae": m_m3["mae"],
                "valid_main3_rmse": m_m3["rmse"],
                "valid_main3_r2": m_m3["r2"],
                "valid_main3_skill_vs_b0": m_m3["skill_vs_b0"],
                "valid_openaq_mae": m_st["mae"],
                "valid_openaq_rmse": m_st["rmse"],
            }
        )
        if m_m3["mae"] < best_va_mae:
            best_va_mae = m_m3["mae"]
            best_alpha = alpha

    pd.DataFrame(ridge_sweep).to_csv(out_dir / "ablation_ridge_valid.csv", index=False)

    for name, cols, mask_tr, alpha in [
        ("V1_Ridge_DocLagOnly", fsets["V1_doc"], np.ones(len(train_3st), dtype=bool), best_alpha),
        ("V1_Ridge_AllTrain", fsets["V1"], np.ones(len(train_3st), dtype=bool), best_alpha),
        ("V1_Ridge_OpenAQTrain", fsets["V1"], tr_oaq, best_alpha),
    ]:
        pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )
        pipe.fit(train_3st.loc[mask_tr, cols], train_3st.loc[mask_tr, "target_next"])
        preds_valid[name] = np.clip(pipe.predict(valid_df[cols]), 0.0, None)
        preds_test[name] = np.clip(pipe.predict(test_df[cols]), 0.0, None)

    # Evaluate all baselines across all 5 masks
    all_rows = []
    for col in [c for c in preds_valid.columns if c not in ("hour", "location_id")]:
        note = f"3st_train|alpha={best_alpha}" if col.startswith("V1_Ridge") else ""
        all_rows.append(evaluate_predictions(valid_df, preds_valid[col].to_numpy(), col, split_name="valid", notes=note))
        all_rows.append(evaluate_predictions(test_df, preds_test[col].to_numpy(), col, split_name="test", notes=note))

    res_df = pd.concat(all_rows, ignore_index=True)
    res_df.to_csv(out_dir / "metrics_baselines.csv", index=False)
    preds_valid.to_parquet(out_dir / "preds_baselines_valid.parquet", index=False)
    preds_test.to_parquet(out_dir / "preds_baselines_test.parquet", index=False)

    print(f"=== BASELINES SUMMARY (3-station train | Ridge best alpha on valid main3 = {best_alpha}) ===")
    view = res_df[res_df["subset"] == "openaq_strict"][["split", "model", "n", "mae", "rmse", "r2", "skill_vs_b0"]]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
