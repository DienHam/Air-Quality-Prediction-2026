"""
Train, ablate, and tune XGBoost models (V1, V2, V3) for Hanoi PM2.5 t+1 forecasting.
ALL model selection and tuning strictly uses valid.parquet (openaq_strict mask);
test.parquet is predicted ONCE with locked configurations.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, get_feature_sets, load_and_prepare_data
from eval_utils import evaluate_predictions, get_eval_masks, make_source_weights, regression_metrics


def _prep_xgb_df(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df[features].copy()
    if "station_name" in out.columns:
        out["station_name"] = out["station_name"].astype("category")
    return out


def _fit_one_xgb(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: List[str],
    target_mode: str,
    objective: str,
    train_regime: str,
    params_override: Dict | None = None,
) -> Tuple[xgb.XGBRegressor, np.ndarray, Dict]:
    """Fit a single XGBoost configuration and evaluate strictly on valid (openaq_strict)."""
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

    X_tr = _prep_xgb_df(tr_sub, features)
    X_va_all = _prep_xgb_df(valid_df, features)
    X_va_es = X_va_all.loc[va_strict]

    if target_mode == "residual":
        y_tr = (tr_sub["target_next"] - tr_sub["pm25_now"]).to_numpy(dtype=float)
        y_va_es = (valid_df.loc[va_strict, "target_next"] - valid_df.loc[va_strict, "pm25_now"]).to_numpy(dtype=float)
    elif target_mode == "direct":
        y_tr = tr_sub["target_next"].to_numpy(dtype=float)
        y_va_es = valid_df.loc[va_strict, "target_next"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    params = {
        "n_estimators": 2500,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 25,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.5,
        "reg_lambda": 5.0,
        "gamma": 0.05,
        "objective": objective,
        "eval_metric": "mae",
        "tree_method": "hist",
        "enable_categorical": True,
        "early_stopping_rounds": 80,
        "random_state": 42,
        "n_jobs": -1,
    }
    if params_override:
        params.update(params_override)

    t0 = time.perf_counter()
    model = xgb.XGBRegressor(**params)
    model.fit(
        X_tr,
        y_tr,
        sample_weight=sw,
        eval_set=[(X_va_es, y_va_es)],
        verbose=False,
    )
    elapsed = time.perf_counter() - t0

    raw_va = model.predict(X_va_all)
    pred_va = (valid_df["pm25_now"].to_numpy(dtype=float) + raw_va) if target_mode == "residual" else raw_va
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

    rec = {
        "target_mode": target_mode,
        "objective": objective,
        "train_regime": train_regime,
        "n_features": len(features),
        "train_rows": len(tr_sub),
        "best_iteration": int(getattr(model, "best_iteration", params["n_estimators"])),
        "valid_openaq_mae": m_strict["mae"],
        "valid_openaq_rmse": m_strict["rmse"],
        "valid_openaq_r2": m_strict["r2"],
        "valid_skill_vs_b0": m_strict["skill_vs_b0"],
        "valid_mixed_mae": m_all["mae"],
        "fit_sec": round(elapsed, 2),
        "params": params,
    }
    return model, pred_va, rec


def _predict_xgb(model: xgb.XGBRegressor, df: pd.DataFrame, features: List[str], target_mode: str) -> np.ndarray:
    X = _prep_xgb_df(df, features)
    raw = model.predict(X)
    pred = (df["pm25_now"].to_numpy(dtype=float) + raw) if target_mode == "residual" else raw
    return np.clip(pred, 0.0, None)


def main() -> None:
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df, _ = load_and_prepare_data()
    fsets = get_feature_sets()

    ablation_records = []

    print("=== [XGBoost Phase 1] Valid-Only Ablation (V1, V2, V3) ===")
    # 1. V1 minimal (Direct vs Residual)
    v1_best = None
    for tmode in ["direct", "residual"]:
        for obj in ["reg:absoluteerror", "reg:squarederror"]:
            mdl, p_va, rec = _fit_one_xgb(train_df, valid_df, fsets["V1"], tmode, obj, "all_uniform")
            rec["stage"] = "ablation_V1"
            rec["feature_set"] = "V1"
            ablation_records.append(rec)
            print(f"  [V1] {tmode:8s} | {obj:20s} | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | Skill={rec['valid_skill_vs_b0']*100:+.2f}% | iter={rec['best_iteration']}")
            if v1_best is None or rec["valid_openaq_mae"] < v1_best[2]["valid_openaq_mae"]:
                v1_best = (mdl, p_va, rec)

    # 2. V2 ablation: target_mode x objective x train_regime
    v2_candidates = []
    for tmode in ["direct", "residual"]:
        for obj in ["reg:absoluteerror", "reg:squarederror", "reg:pseudohubererror"]:
            for regime in ["all_uniform", "source_weighted", "openaq_strict_only"]:
                mdl, p_va, rec = _fit_one_xgb(train_df, valid_df, fsets["V2"], tmode, obj, regime)
                rec["stage"] = "ablation_V2"
                rec["feature_set"] = "V2"
                ablation_records.append(rec)
                v2_candidates.append((mdl, p_va, rec))
                print(
                    f"  [V2] {tmode:8s} | {obj:20s} | {regime:18s} | "
                    f"Valid OAQ MAE={rec['valid_openaq_mae']:.4f} (RMSE={rec['valid_openaq_rmse']:.4f}) | "
                    f"Skill={rec['valid_skill_vs_b0']*100:+.2f}% | iter={rec['best_iteration']}"
                )

    v2_candidates.sort(key=lambda x: x[2]["valid_openaq_mae"])
    best_v2_cfg = v2_candidates[0][2]
    print(f"--> Best V2 Ablation Config: {best_v2_cfg['target_mode']} | {best_v2_cfg['objective']} | {best_v2_cfg['train_regime']} (Valid MAE={best_v2_cfg['valid_openaq_mae']:.4f})")

    # 3. V3 ablation: test top 3 (target_mode, objective, regime) patterns on V3 spatial features
    v3_candidates = []
    seen_combos = set()
    for _, _, c in v2_candidates:
        combo = (c["target_mode"], c["objective"], c["train_regime"])
        if combo not in seen_combos:
            seen_combos.add(combo)
            mdl, p_va, rec = _fit_one_xgb(train_df, valid_df, fsets["V3"], *combo)
            rec["stage"] = "ablation_V3"
            rec["feature_set"] = "V3"
            ablation_records.append(rec)
            v3_candidates.append((mdl, p_va, rec))
            print(
                f"  [V3] {combo[0]:8s} | {combo[1]:20s} | {combo[2]:18s} | "
                f"Valid OAQ MAE={rec['valid_openaq_mae']:.4f} (RMSE={rec['valid_openaq_rmse']:.4f}) | "
                f"Skill={rec['valid_skill_vs_b0']*100:+.2f}% | iter={rec['best_iteration']}"
            )
        if len(seen_combos) >= 4:
            break

    v3_candidates.sort(key=lambda x: x[2]["valid_openaq_mae"])
    best_v3_cfg = v3_candidates[0][2]
    print(f"--> Best V3 Ablation Config: {best_v3_cfg['target_mode']} | {best_v3_cfg['objective']} | {best_v3_cfg['train_regime']} (Valid MAE={best_v3_cfg['valid_openaq_mae']:.4f})")

    # Phase 2: Focused Hyperparameter Tuning on Valid for winning V2 & V3 configs
    print("\n=== [XGBoost Phase 2] Valid-Only Hyperparameter Tuning (V2 & V3) ===")
    hp_grid = [
        {"max_depth": 4, "min_child_weight": 20, "subsample": 0.80, "colsample_bytree": 0.75, "reg_lambda": 5.0,  "reg_alpha": 0.5, "learning_rate": 0.025},
        {"max_depth": 5, "min_child_weight": 25, "subsample": 0.80, "colsample_bytree": 0.75, "reg_lambda": 8.0,  "reg_alpha": 0.5, "learning_rate": 0.025},
        {"max_depth": 5, "min_child_weight": 40, "subsample": 0.85, "colsample_bytree": 0.65, "reg_lambda": 12.0, "reg_alpha": 1.0, "learning_rate": 0.02},
        {"max_depth": 6, "min_child_weight": 35, "subsample": 0.80, "colsample_bytree": 0.70, "reg_lambda": 10.0, "reg_alpha": 1.0, "learning_rate": 0.02},
        {"max_depth": 6, "min_child_weight": 15, "subsample": 0.75, "colsample_bytree": 0.85, "reg_lambda": 3.0,  "reg_alpha": 0.0, "learning_rate": 0.025},
        {"max_depth": 7, "min_child_weight": 40, "subsample": 0.80, "colsample_bytree": 0.65, "reg_lambda": 15.0, "reg_alpha": 1.0, "learning_rate": 0.02},
        {"max_depth": 7, "min_child_weight": 25, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 8.0,  "reg_alpha": 0.5, "learning_rate": 0.02},
        {"max_depth": 8, "min_child_weight": 50, "subsample": 0.80, "colsample_bytree": 0.60, "reg_lambda": 20.0, "reg_alpha": 2.0, "learning_rate": 0.02},
    ]

    best_v2 = v2_candidates[0]
    for idx, hp in enumerate(hp_grid, 1):
        mdl, p_va, rec = _fit_one_xgb(
            train_df, valid_df, fsets["V2"],
            best_v2_cfg["target_mode"], best_v2_cfg["objective"], best_v2_cfg["train_regime"],
            params_override=hp,
        )
        rec["stage"] = f"tune_V2_{idx}"
        rec["feature_set"] = "V2"
        ablation_records.append(rec)
        print(f"  [Tune V2 #{idx}] d={hp['max_depth']} mcw={hp['min_child_weight']} lam={hp['reg_lambda']} | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']}")
        if rec["valid_openaq_mae"] < best_v2[2]["valid_openaq_mae"]:
            best_v2 = (mdl, p_va, rec)

    best_v3 = v3_candidates[0]
    for idx, hp in enumerate(hp_grid, 1):
        mdl, p_va, rec = _fit_one_xgb(
            train_df, valid_df, fsets["V3"],
            best_v3_cfg["target_mode"], best_v3_cfg["objective"], best_v3_cfg["train_regime"],
            params_override=hp,
        )
        rec["stage"] = f"tune_V3_{idx}"
        rec["feature_set"] = "V3"
        ablation_records.append(rec)
        print(f"  [Tune V3 #{idx}] d={hp['max_depth']} mcw={hp['min_child_weight']} lam={hp['reg_lambda']} | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']}")
        if rec["valid_openaq_mae"] < best_v3[2]["valid_openaq_mae"]:
            best_v3 = (mdl, p_va, rec)

    # Save ablation table (drop nested dict for clean CSV)
    abl_df = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in ablation_records])
    abl_df.to_csv(reports_dir / "ablation_xgb_valid.csv", index=False)

    # Phase 3: Lock winning V1, V2, V3 models, save them, predict ONCE on test
    locked = {
        "XGBoost_V1": (v1_best[0], fsets["V1"], v1_best[2], models_dir / "xgb_v1.json"),
        "XGBoost_V2": (best_v2[0], fsets["V2"], best_v2[2], models_dir / "xgb_v2.json"),
        "XGBoost_V3": (best_v3[0], fsets["V3"], best_v3[2], models_dir / "xgb_v3.json"),
    }

    preds_valid = pd.DataFrame({"hour": valid_df["hour"], "location_id": valid_df["location_id"]})
    preds_test = pd.DataFrame({"hour": test_df["hour"], "location_id": test_df["location_id"]})
    meta_out = {}
    eval_rows = []

    for name, (mdl, feats, rec, mpath) in locked.items():
        mdl.save_model(str(mpath))
        pv = _predict_xgb(mdl, valid_df, feats, rec["target_mode"])
        pt = _predict_xgb(mdl, test_df, feats, rec["target_mode"])
        preds_valid[name] = pv
        preds_test[name] = pt

        note = f"{rec['target_mode']}|{rec['objective']}|{rec['train_regime']}|iter={rec['best_iteration']}"
        eval_rows.append(evaluate_predictions(valid_df, pv, name, split_name="valid", notes=note))
        eval_rows.append(evaluate_predictions(test_df, pt, name, split_name="test", notes=note))

        meta_out[name] = {
            "model_path": str(mpath.relative_to(PROJECT_ROOT)),
            "feature_set": rec["feature_set"],
            "features": feats,
            "target_mode": rec["target_mode"],
            "objective": rec["objective"],
            "train_regime": rec["train_regime"],
            "best_iteration": rec["best_iteration"],
            "valid_openaq_mae": rec["valid_openaq_mae"],
            "valid_openaq_rmse": rec["valid_openaq_rmse"],
            "params": rec["params"],
        }

    preds_valid.to_parquet(reports_dir / "preds_xgb_valid.parquet", index=False)
    preds_test.to_parquet(reports_dir / "preds_xgb_test.parquet", index=False)
    pd.concat(eval_rows, ignore_index=True).to_csv(reports_dir / "metrics_xgb.csv", index=False)
    with open(reports_dir / "xgb_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== [XGBoost Phase 3] LOCKED MODELS SUMMARY (openaq_strict) ===")
    summary = pd.concat(eval_rows, ignore_index=True)
    view = summary[summary["subset"] == "openaq_strict"][["split", "model", "mae", "rmse", "r2", "skill_vs_b0", "notes"]]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
