"""
Train, ablate, and tune Section 3.5 V2 LightGBM models (plus LightGBM_V1 reference)
for Hanoi PM2.5 t+1 forecasting.

ALL model selection, early stopping, and hyperparameter tuning strictly use
valid.parquet (openaq_strict mask); test.parquet is predicted ONCE with locked
configurations.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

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


def _prep_lgb_df(
    df: pd.DataFrame,
    features: List[str],
    station_categories: List[str],
) -> pd.DataFrame:
    out = df[features].copy()
    if "station_name" in out.columns:
        out["station_name"] = pd.Categorical(out["station_name"], categories=station_categories)
    return out


def _fit_one_lgb(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: List[str],
    target_mode: str,
    objective: str,
    train_regime: str,
    station_categories: List[str],
    params_override: Dict | None = None,
) -> Tuple[lgb.LGBMRegressor, np.ndarray, Dict]:
    """Fit a single LightGBM configuration and evaluate strictly on valid (openaq_strict)."""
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

    X_tr = _prep_lgb_df(tr_sub, features, station_categories)
    X_va_all = _prep_lgb_df(valid_df, features, station_categories)
    X_va_es = X_va_all.loc[va_strict]

    if target_mode == "residual":
        y_tr = (tr_sub["target_next"] - tr_sub["pm25_now"]).to_numpy(dtype=float)
        y_va_es = (
            valid_df.loc[va_strict, "target_next"] - valid_df.loc[va_strict, "pm25_now"]
        ).to_numpy(dtype=float)
    elif target_mode == "direct":
        y_tr = tr_sub["target_next"].to_numpy(dtype=float)
        y_va_es = valid_df.loc[va_strict, "target_next"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    params = {
        "n_estimators": 3000,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "objective": objective,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    if params_override:
        params.update(params_override)

    t0 = time.perf_counter()
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr,
        y_tr,
        sample_weight=sw,
        eval_set=[(X_va_es, y_va_es)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )
    elapsed = time.perf_counter() - t0

    raw_va = model.predict(X_va_all)
    pred_va = (
        (valid_df["pm25_now"].to_numpy(dtype=float) + raw_va)
        if target_mode == "residual"
        else raw_va
    )
    pred_va = np.clip(pred_va, 0.0, None)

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

    best_iter = int(getattr(model, "best_iteration_", None) or params["n_estimators"])
    rec = {
        "target_mode": target_mode,
        "objective": objective,
        "train_regime": train_regime,
        "n_features": len(features),
        "train_rows": len(tr_sub),
        "best_iteration": best_iter,
        "valid_openaq_mae": m_strict["mae"],
        "valid_openaq_rmse": m_strict["rmse"],
        "valid_openaq_r2": m_strict["r2"],
        "valid_skill_vs_b0": m_strict["skill_vs_b0"],
        "valid_mixed_mae": m_all["mae"],
        "fit_sec": round(elapsed, 2),
        "params": params,
    }
    return model, pred_va, rec


def _predict_lgb(
    model: lgb.LGBMRegressor,
    df: pd.DataFrame,
    features: List[str],
    target_mode: str,
    station_categories: List[str],
) -> np.ndarray:
    X = _prep_lgb_df(df, features, station_categories)
    raw = model.predict(X)
    pred = (df["pm25_now"].to_numpy(dtype=float) + raw) if target_mode == "residual" else raw
    return np.clip(pred, 0.0, None)


def main() -> None:
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports" / "v1_v2_lgbm"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df, _ = load_and_prepare_data()
    fsets = get_feature_sets()
    station_categories = sorted(train_df["station_name"].dropna().unique().tolist())

    ablation_records: List[Dict] = []

    # Phase 1: Structured Ablation on valid (openaq_strict)
    print("=== [LightGBM Phase 1] Structured Ablation on valid (openaq_strict) ===")

    v1_candidates = []
    for target_mode in ["direct", "residual"]:
        for objective in ["regression_l1", "huber"]:
            for regime in ["openaq_strict_only", "source_weighted", "all_uniform"]:
                mdl, p_va, rec = _fit_one_lgb(
                    train_df, valid_df, fsets["V1"],
                    target_mode, objective, regime, station_categories,
                )
                rec["stage"] = "ablation_V1"
                rec["feature_set"] = "V1"
                ablation_records.append(rec)
                v1_candidates.append((mdl, p_va, rec))
                print(
                    f"  [V1] {target_mode:8s} | {objective:13s} | {regime:18s} "
                    f"| Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']}"
                )

    v1_best = min(v1_candidates, key=lambda x: x[2]["valid_openaq_mae"])

    v2_candidates = []
    for target_mode in ["direct", "residual"]:
        for objective in ["regression_l1", "huber", "regression"]:
            for regime in ["openaq_strict_only", "source_weighted", "all_uniform"]:
                mdl, p_va, rec = _fit_one_lgb(
                    train_df, valid_df, fsets["V2"],
                    target_mode, objective, regime, station_categories,
                )
                rec["stage"] = "ablation_V2"
                rec["feature_set"] = "V2"
                ablation_records.append(rec)
                v2_candidates.append((mdl, p_va, rec))
                print(
                    f"  [V2] {target_mode:8s} | {objective:13s} | {regime:18s} "
                    f"| Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']}"
                )

    v2_candidates.sort(key=lambda x: x[2]["valid_openaq_mae"])
    best_v2_phase1 = v2_candidates[0]
    best_v2_cfg = best_v2_phase1[2]
    print(
        f"\n-> Winning Phase 1 LightGBM_V2 config: "
        f"{best_v2_cfg['target_mode']} | {best_v2_cfg['objective']} | {best_v2_cfg['train_regime']} "
        f"(Valid MAE={best_v2_cfg['valid_openaq_mae']:.4f})"
    )

    # Phase 2: Hyperparameter tuning for LightGBM_V2 strictly on valid (openaq_strict)
    print("\n=== [LightGBM Phase 2] Hyperparameter Tuning on valid (openaq_strict) ===")
    hp_grid = [
        {"num_leaves": 15, "max_depth": 5, "min_child_samples": 50, "subsample": 0.80, "colsample_bytree": 0.75, "reg_alpha": 1.0, "reg_lambda": 10.0, "learning_rate": 0.02},
        {"num_leaves": 23, "max_depth": 5, "min_child_samples": 30, "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 0.5, "reg_lambda": 5.0,  "learning_rate": 0.025},
        {"num_leaves": 31, "max_depth": 6, "min_child_samples": 40, "subsample": 0.80, "colsample_bytree": 0.70, "reg_alpha": 1.0, "reg_lambda": 10.0, "learning_rate": 0.02},
        {"num_leaves": 31, "max_depth": 6, "min_child_samples": 20, "subsample": 0.75, "colsample_bytree": 0.85, "reg_alpha": 0.0, "reg_lambda": 3.0,  "learning_rate": 0.025},
        {"num_leaves": 47, "max_depth": 7, "min_child_samples": 50, "subsample": 0.80, "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 15.0, "learning_rate": 0.02},
        {"num_leaves": 47, "max_depth": 7, "min_child_samples": 25, "subsample": 0.85, "colsample_bytree": 0.75, "reg_alpha": 0.5, "reg_lambda": 8.0,  "learning_rate": 0.02},
        {"num_leaves": 63, "max_depth": 8, "min_child_samples": 60, "subsample": 0.80, "colsample_bytree": 0.60, "reg_alpha": 2.0, "reg_lambda": 20.0, "learning_rate": 0.02},
        {"num_leaves": 31, "max_depth": -1, "min_child_samples": 40, "subsample": 0.80, "colsample_bytree": 0.70, "reg_alpha": 1.0, "reg_lambda": 12.0, "learning_rate": 0.02},
    ]

    best_v2 = best_v2_phase1
    for idx, hp in enumerate(hp_grid, 1):
        mdl, p_va, rec = _fit_one_lgb(
            train_df, valid_df, fsets["V2"],
            best_v2_cfg["target_mode"], best_v2_cfg["objective"], best_v2_cfg["train_regime"],
            station_categories, params_override=hp,
        )
        rec["stage"] = f"tune_V2_{idx}"
        rec["feature_set"] = "V2"
        ablation_records.append(rec)
        print(
            f"  [Tune V2 #{idx}] leaves={hp['num_leaves']} depth={hp['max_depth']} "
            f"mcs={hp['min_child_samples']} lam={hp['reg_lambda']} "
            f"| Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']}"
        )
        if rec["valid_openaq_mae"] < best_v2[2]["valid_openaq_mae"]:
            best_v2 = (mdl, p_va, rec)

    abl_df = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in ablation_records])
    abl_df.to_csv(reports_dir / "ablation_lgbm_valid.csv", index=False)

    # Phase 3: Lock winning LightGBM_V1 and LightGBM_V2, save models, predict ONCE on test
    locked = {
        "LightGBM_V1": (v1_best[0], fsets["V1"], v1_best[2], models_dir / "lgbm_v1.txt"),
        "LightGBM_V2": (best_v2[0], fsets["V2"], best_v2[2], models_dir / "lgbm_v2.txt"),
    }

    preds_valid = pd.DataFrame({"hour": valid_df["hour"], "location_id": valid_df["location_id"]})
    preds_test = pd.DataFrame({"hour": test_df["hour"], "location_id": test_df["location_id"]})
    meta_out: Dict[str, Dict] = {}
    eval_rows = []

    for name, (mdl, feats, rec, mpath) in locked.items():
        mdl.booster_.save_model(str(mpath))
        pv = _predict_lgb(mdl, valid_df, feats, rec["target_mode"], station_categories)
        pt = _predict_lgb(mdl, test_df, feats, rec["target_mode"], station_categories)
        preds_valid[name] = pv
        preds_test[name] = pt

        note = f"{rec['target_mode']}|{rec['objective']}|{rec['train_regime']}|iter={rec['best_iteration']}"
        eval_rows.append(evaluate_predictions(valid_df, pv, name, split_name="valid", notes=note))
        eval_rows.append(evaluate_predictions(test_df, pt, name, split_name="test", notes=note))

        meta_out[name] = {
            "model_path": str(mpath.relative_to(PROJECT_ROOT)),
            "feature_set": rec["feature_set"],
            "features": feats,
            "station_categories": station_categories,
            "target_mode": rec["target_mode"],
            "objective": rec["objective"],
            "train_regime": rec["train_regime"],
            "best_iteration": rec["best_iteration"],
            "valid_openaq_mae": rec["valid_openaq_mae"],
            "valid_openaq_rmse": rec["valid_openaq_rmse"],
            "valid_openaq_r2": rec["valid_openaq_r2"],
            "valid_skill_vs_b0": rec["valid_skill_vs_b0"],
            "params": rec["params"],
        }

    # Feature importance (gain & split) for LightGBM_V2
    booster_v2 = best_v2[0].booster_
    fi_df = pd.DataFrame(
        {
            "feature": booster_v2.feature_name(),
            "gain": booster_v2.feature_importance(importance_type="gain"),
            "split": booster_v2.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False).reset_index(drop=True)
    fi_df.to_csv(reports_dir / "lgbm_feature_importance.csv", index=False)

    preds_valid.to_parquet(reports_dir / "preds_lgbm_valid.parquet", index=False)
    preds_test.to_parquet(reports_dir / "preds_lgbm_test.parquet", index=False)
    pd.concat(eval_rows, ignore_index=True).to_csv(reports_dir / "metrics_lgbm.csv", index=False)
    with open(reports_dir / "lgbm_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== [LightGBM Phase 3] LOCKED MODELS SUMMARY (openaq_strict) ===")
    summary = pd.concat(eval_rows, ignore_index=True)
    view = summary[summary["subset"] == "openaq_strict"][
        ["split", "model", "mae", "rmse", "r2", "skill_vs_b0", "notes"]
    ]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()

