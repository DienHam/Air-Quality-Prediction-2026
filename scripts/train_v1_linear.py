"""
Train and evaluate Baselines (B0 Persistence, B1 Seasonal, B2a/B2b Moving Average)
and Section 3.4 V1 Linear Regression / Ridge models for Hanoi PM2.5 t+1 forecasting.

ALL model selection (feature set, target mode, train regime, Ridge alpha)
strictly uses valid.parquet (openaq_strict mask); test.parquet is evaluated ONCE
after locking final configurations.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, get_feature_sets, load_and_prepare_data
from eval_utils import (
    evaluate_predictions,
    get_eval_masks,
    make_source_weights,
    regression_metrics,
)

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0, 500.0]


def _predict_pipe(
    pipe: Pipeline,
    df: pd.DataFrame,
    features: List[str],
    target_mode: str,
) -> np.ndarray:
    raw = pipe.predict(df[features])
    if target_mode == "residual":
        pred = df["pm25_now"].to_numpy(dtype=float) + raw
    else:
        pred = raw
    return np.clip(pred, 0.0, None)


def _fit_one_linear(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_set_name: str,
    features: List[str],
    estimator_name: str,
    alpha: float | None,
    target_mode: str,
    train_regime: str,
) -> Tuple[Pipeline, np.ndarray, Dict]:
    tr_masks = get_eval_masks(train_df)
    va_masks = get_eval_masks(valid_df)
    va_strict = va_masks["openaq_strict"]

    if train_regime == "openaq_strict_only":
        tr_sub = train_df.loc[tr_masks["openaq_strict"]].reset_index(drop=True)
        sw = None
    elif train_regime == "source_weighted":
        tr_sub = train_df
        sw = make_source_weights(tr_sub, owm_weight=0.25, cams_weight=0.10)
    elif train_regime == "all_uniform":
        tr_sub = train_df
        sw = None
    else:
        raise ValueError(f"Unknown train_regime: {train_regime}")

    X_tr = tr_sub[features]
    if target_mode == "residual":
        y_tr = (tr_sub["target_next"] - tr_sub["pm25_now"]).to_numpy(dtype=float)
    elif target_mode == "direct":
        y_tr = tr_sub["target_next"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    est = LinearRegression() if estimator_name == "LinearRegression" else Ridge(alpha=float(alpha))
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", est),
        ]
    )

    t0 = time.perf_counter()
    fit_kwargs = {"model__sample_weight": sw} if sw is not None else {}
    pipe.fit(X_tr, y_tr, **fit_kwargs)
    elapsed = time.perf_counter() - t0

    pred_va = _predict_pipe(pipe, valid_df, features, target_mode)

    b0_va_mae = regression_metrics(
        valid_df.loc[va_strict, "target_next"].to_numpy(),
        valid_df.loc[va_strict, "pm25_now"].to_numpy(),
    )["mae"]
    m_strict = regression_metrics(
        valid_df.loc[va_strict, "target_next"].to_numpy(),
        pred_va[va_strict],
        b0_mae=b0_va_mae,
    )
    m_all = regression_metrics(valid_df["target_next"].to_numpy(), pred_va)

    rec = {
        "feature_set": feature_set_name,
        "estimator": estimator_name,
        "alpha": float(alpha) if alpha is not None else np.nan,
        "target_mode": target_mode,
        "train_regime": train_regime,
        "n_features": len(features),
        "train_rows": len(tr_sub),
        "valid_openaq_mae": m_strict["mae"],
        "valid_openaq_rmse": m_strict["rmse"],
        "valid_openaq_r2": m_strict["r2"],
        "valid_skill_vs_b0": m_strict["skill_vs_b0"],
        "valid_mixed_mae": m_all["mae"],
        "fit_sec": round(elapsed, 4),
    }
    return pipe, pred_va, rec


def _extract_coefficients(
    model_name: str,
    pipe: Pipeline,
    features: List[str],
    target_mode: str,
) -> List[Dict]:
    imputer: SimpleImputer = pipe.named_steps["imputer"]
    scaler: StandardScaler = pipe.named_steps["scaler"]
    est = pipe.named_steps["model"]

    coefs_std = np.asarray(est.coef_, dtype=float).ravel()
    scales = np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_)
    coefs_raw = coefs_std / scales
    intercept_model = float(est.intercept_)
    intercept_raw = intercept_model - float(np.sum(coefs_raw * scaler.mean_))

    rows = []
    for idx, feat in enumerate(features):
        c_raw = float(coefs_raw[idx])
        eff_raw = c_raw + (1.0 if (target_mode == "residual" and feat == "pm25_now") else 0.0)
        rows.append(
            {
                "model": model_name,
                "target_mode": target_mode,
                "feature": feat,
                "train_median": float(imputer.statistics_[idx]),
                "train_mean": float(scaler.mean_[idx]),
                "train_std": float(scaler.scale_[idx]),
                "coef_std": float(coefs_std[idx]),
                "coef_raw": c_raw,
                "effective_coef_raw_next": eff_raw,
                "intercept_std_space": intercept_model,
                "intercept_raw_space": intercept_raw,
            }
        )
    return rows


def main() -> None:
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports" / "v1_v2_lgbm"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df, _ = load_and_prepare_data()
    fsets = get_feature_sets()

    # 1. Heuristic baselines (no fitting)
    preds_valid = pd.DataFrame({"hour": valid_df["hour"], "location_id": valid_df["location_id"]})
    preds_test = pd.DataFrame({"hour": test_df["hour"], "location_id": test_df["location_id"]})

    preds_valid["B0_Persistence"] = valid_df["pm25_now"].to_numpy(dtype=float)
    preds_test["B0_Persistence"] = test_df["pm25_now"].to_numpy(dtype=float)

    preds_valid["B1_Seasonal_24h"] = valid_df["pm25_lag24_clean"].to_numpy(dtype=float)
    preds_test["B1_Seasonal_24h"] = test_df["pm25_lag24_clean"].to_numpy(dtype=float)

    preds_valid["B2a_MA_3h"] = valid_df["roll_mean_3h"].to_numpy(dtype=float)
    preds_test["B2a_MA_3h"] = test_df["roll_mean_3h"].to_numpy(dtype=float)

    preds_valid["B2b_MA_24h"] = valid_df["roll_mean_24h"].to_numpy(dtype=float)
    preds_test["B2b_MA_24h"] = test_df["roll_mean_24h"].to_numpy(dtype=float)

    # 2. Systematic ablation for Section 3.4 V1 Linear Regression & Ridge on valid (openaq_strict)
    print("=== [V1 Linear/Ridge] Ablation on valid (openaq_strict) ===")
    ablation_records: List[Dict] = []

    v1_doc_lr_cands = []
    v1_lr_cands = []
    v1_ridge_cands = []

    for train_regime in ["openaq_strict_only", "source_weighted", "all_uniform"]:
        # V1_doc (direct only, since pm25_now is not in V1_doc)
        pipe, p_va, rec = _fit_one_linear(
            train_df, valid_df, "V1_doc", fsets["V1_doc"],
            "LinearRegression", None, "direct", train_regime,
        )
        ablation_records.append(rec)
        v1_doc_lr_cands.append((pipe, p_va, rec))

        for alpha in RIDGE_ALPHAS:
            pipe_r, p_va_r, rec_r = _fit_one_linear(
                train_df, valid_df, "V1_doc", fsets["V1_doc"],
                "Ridge", alpha, "direct", train_regime,
            )
            ablation_records.append(rec_r)

        # V1 (pm25_now, lag1, lag24, wind_speed_10m): direct & residual
        for target_mode in ["direct", "residual"]:
            pipe, p_va, rec = _fit_one_linear(
                train_df, valid_df, "V1", fsets["V1"],
                "LinearRegression", None, target_mode, train_regime,
            )
            ablation_records.append(rec)
            v1_lr_cands.append((pipe, p_va, rec))

            for alpha in RIDGE_ALPHAS:
                pipe_r, p_va_r, rec_r = _fit_one_linear(
                    train_df, valid_df, "V1", fsets["V1"],
                    "Ridge", alpha, target_mode, train_regime,
                )
                ablation_records.append(rec_r)
                v1_ridge_cands.append((pipe_r, p_va_r, rec_r))

    abl_df = pd.DataFrame(ablation_records).sort_values("valid_openaq_mae").reset_index(drop=True)
    abl_df.to_csv(reports_dir / "ablation_v1_linear_valid.csv", index=False)

    best_doc_lr = min(v1_doc_lr_cands, key=lambda x: x[2]["valid_openaq_mae"])
    best_v1_lr = min(v1_lr_cands, key=lambda x: x[2]["valid_openaq_mae"])
    best_v1_ridge = min(v1_ridge_cands, key=lambda x: x[2]["valid_openaq_mae"])

    locked = {
        "V1_Linear_Doc": (best_doc_lr[0], fsets["V1_doc"], best_doc_lr[2], models_dir / "v1_linear_doc.joblib"),
        "V1_Linear": (best_v1_lr[0], fsets["V1"], best_v1_lr[2], models_dir / "v1_linear.joblib"),
        "V1_Ridge": (best_v1_ridge[0], fsets["V1"], best_v1_ridge[2], models_dir / "v1_ridge.joblib"),
    }

    coef_rows: List[Dict] = []
    meta_out: Dict[str, Dict] = {}

    for name, (pipe, feats, rec, mpath) in locked.items():
        joblib.dump(pipe, mpath)
        preds_valid[name] = _predict_pipe(pipe, valid_df, feats, rec["target_mode"])
        preds_test[name] = _predict_pipe(pipe, test_df, feats, rec["target_mode"])
        coef_rows.extend(_extract_coefficients(name, pipe, feats, rec["target_mode"]))

        alpha_str = f"|alpha={rec['alpha']}" if not np.isnan(rec["alpha"]) else ""
        note = f"{rec['feature_set']}|{rec['estimator']}{alpha_str}|{rec['target_mode']}|{rec['train_regime']}"
        meta_out[name] = {
            "model_path": str(mpath.relative_to(PROJECT_ROOT)),
            "feature_set": rec["feature_set"],
            "features": feats,
            "estimator": rec["estimator"],
            "alpha": None if np.isnan(rec["alpha"]) else float(rec["alpha"]),
            "target_mode": rec["target_mode"],
            "train_regime": rec["train_regime"],
            "valid_openaq_mae": rec["valid_openaq_mae"],
            "valid_openaq_rmse": rec["valid_openaq_rmse"],
            "valid_openaq_r2": rec["valid_openaq_r2"],
            "valid_skill_vs_b0": rec["valid_skill_vs_b0"],
            "notes": note,
        }
        print(
            f"  [Locked {name}] {note} | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} "
            f"(skill={rec['valid_skill_vs_b0']*100:+.2f}%)"
        )

    coef_df = pd.DataFrame(coef_rows)
    coef_df.to_csv(reports_dir / "v1_coefficients.csv", index=False)

    # 3. Evaluate all Baselines + locked V1 models on valid & ONCE on test
    eval_rows = []
    model_cols = [c for c in preds_valid.columns if c not in ("hour", "location_id")]
    for col in model_cols:
        note = meta_out[col]["notes"] if col in meta_out else ""
        eval_rows.append(evaluate_predictions(valid_df, preds_valid[col].to_numpy(), col, split_name="valid", notes=note))
        eval_rows.append(evaluate_predictions(test_df, preds_test[col].to_numpy(), col, split_name="test", notes=note))

    res_df = pd.concat(eval_rows, ignore_index=True)
    res_df.to_csv(reports_dir / "metrics_v1.csv", index=False)
    preds_valid.to_parquet(reports_dir / "preds_v1_valid.parquet", index=False)
    preds_test.to_parquet(reports_dir / "preds_v1_test.parquet", index=False)
    with open(reports_dir / "v1_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== [V1 Linear/Ridge + Baselines] SUMMARY (openaq_strict) ===")
    view = res_df[res_df["subset"] == "openaq_strict"][
        ["split", "model", "n", "mae", "rmse", "r2", "skill_vs_b0", "notes"]
    ]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

