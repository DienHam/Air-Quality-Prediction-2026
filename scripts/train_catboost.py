"""
Train, ablate, and tune CatBoost models (V1, V2, V3) for Hanoi PM2.5 t+1 forecasting.
Exploits CatBoost's Oblivious Trees, Ordered Target Statistics, and Automatic Feature
Combinations (station_name x hour_of_day). ALL selection strictly uses valid.parquet
(openaq_strict mask); test.parquet is predicted ONCE with locked configurations.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, get_feature_sets, load_and_prepare_data
from eval_utils import evaluate_predictions, get_eval_masks, make_source_weights, regression_metrics


def _prep_cat_df(df: pd.DataFrame, features: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    out = df[features].copy()
    cat_cols: List[str] = []
    if "station_name" in out.columns:
        out["station_name"] = out["station_name"].astype(str)
        cat_cols.append("station_name")
    if "hour_of_day" in out.columns:
        out["hour_of_day"] = out["hour_of_day"].astype(int)
        cat_cols.append("hour_of_day")
    return out, cat_cols


def _fit_one_cat(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: List[str],
    target_mode: str,
    loss_function: str,
    train_regime: str,
    params_override: Dict | None = None,
) -> Tuple[CatBoostRegressor, np.ndarray, Dict]:
    """Fit a single CatBoost configuration and evaluate strictly on valid (openaq_strict)."""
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

    X_tr, cat_cols = _prep_cat_df(tr_sub, features)
    X_va_all, _ = _prep_cat_df(valid_df, features)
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
        "iterations": 2000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 6.0,
        "random_strength": 1.5,
        "bagging_temperature": 0.8,
        "rsm": 0.75 if len(features) > 10 else 1.0,
        "border_count": 128,
        "max_ctr_complexity": 2,
        "loss_function": loss_function,
        "eval_metric": "MAE",
        "has_time": True,
        "random_seed": 42,
        "early_stopping_rounds": 70,
        "allow_writing_files": False,
        "thread_count": -1,
        "verbose": False,
    }
    if params_override:
        params.update(params_override)

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols, weight=sw)
    va_es_pool = Pool(X_va_es, y_va_es, cat_features=cat_cols)
    va_all_pool = Pool(X_va_all, cat_features=cat_cols)

    t0 = time.perf_counter()
    model = CatBoostRegressor(**params)
    model.fit(tr_pool, eval_set=va_es_pool, use_best_model=True)
    elapsed = time.perf_counter() - t0

    raw_va = model.predict(va_all_pool)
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
        "loss_function": loss_function,
        "train_regime": train_regime,
        "n_features": len(features),
        "cat_features": ",".join(cat_cols),
        "train_rows": len(tr_sub),
        "best_iteration": int(model.get_best_iteration()),
        "valid_openaq_mae": m_strict["mae"],
        "valid_openaq_rmse": m_strict["rmse"],
        "valid_openaq_r2": m_strict["r2"],
        "valid_skill_vs_b0": m_strict["skill_vs_b0"],
        "valid_mixed_mae": m_all["mae"],
        "fit_sec": round(elapsed, 2),
        "params": params,
    }
    return model, pred_va, rec


def _predict_cat(model: CatBoostRegressor, df: pd.DataFrame, features: List[str], target_mode: str) -> np.ndarray:
    X, cat_cols = _prep_cat_df(df, features)
    raw = model.predict(Pool(X, cat_features=cat_cols))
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

    print("=== [CatBoost Phase 1] Valid-Only Ablation (V1, V2, V3) ===", flush=True)
    # 1. V1 minimal (Direct vs Residual)
    v1_best = None
    for tmode in ["direct", "residual"]:
        mdl, p_va, rec = _fit_one_cat(train_df, valid_df, fsets["V1"], tmode, "MAE", "all_uniform")
        rec["stage"] = "ablation_V1"
        rec["feature_set"] = "V1"
        ablation_records.append(rec)
        print(f"  [V1] {tmode:8s} | MAE            | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | Skill={rec['valid_skill_vs_b0']*100:+.2f}% | iter={rec['best_iteration']} ({rec['fit_sec']}s)", flush=True)
        if v1_best is None or rec["valid_openaq_mae"] < v1_best[2]["valid_openaq_mae"]:
            v1_best = (mdl, p_va, rec)

    # 2. V2 structured ablation isolating: target_mode, loss_function, and train_regime
    v2_ablation_plan = [
        ("direct",   "MAE",            "all_uniform"),
        ("direct",   "MAE",            "openaq_strict_only"),
        ("residual", "MAE",            "all_uniform"),
        ("residual", "MAE",            "source_weighted"),
        ("residual", "MAE",            "openaq_strict_only"),
        ("residual", "RMSE",           "openaq_strict_only"),
        ("residual", "Huber:delta=10", "openaq_strict_only"),
    ]
    v2_candidates = []
    for tmode, loss_fn, regime in v2_ablation_plan:
        mdl, p_va, rec = _fit_one_cat(train_df, valid_df, fsets["V2"], tmode, loss_fn, regime)
        rec["stage"] = "ablation_V2"
        rec["feature_set"] = "V2"
        ablation_records.append(rec)
        v2_candidates.append((mdl, p_va, rec))
        print(
            f"  [V2] {tmode:8s} | {loss_fn:14s} | {regime:18s} | "
            f"Valid OAQ MAE={rec['valid_openaq_mae']:.4f} (RMSE={rec['valid_openaq_rmse']:.4f}) | "
            f"Skill={rec['valid_skill_vs_b0']*100:+.2f}% | iter={rec['best_iteration']} ({rec['fit_sec']}s)",
            flush=True,
        )

    v2_candidates.sort(key=lambda x: x[2]["valid_openaq_mae"])
    best_v2_cfg = v2_candidates[0][2]
    print(f"--> Best V2 Ablation Config: {best_v2_cfg['target_mode']} | {best_v2_cfg['loss_function']} | {best_v2_cfg['train_regime']} (Valid MAE={best_v2_cfg['valid_openaq_mae']:.4f})", flush=True)

    # 3. V3 ablation: test top 3 combos on V3 spatial features
    v3_candidates = []
    seen_combos = set()
    for _, _, c in v2_candidates:
        combo = (c["target_mode"], c["loss_function"], c["train_regime"])
        if combo not in seen_combos:
            seen_combos.add(combo)
            mdl, p_va, rec = _fit_one_cat(train_df, valid_df, fsets["V3"], *combo)
            rec["stage"] = "ablation_V3"
            rec["feature_set"] = "V3"
            ablation_records.append(rec)
            v3_candidates.append((mdl, p_va, rec))
            print(
                f"  [V3] {combo[0]:8s} | {combo[1]:14s} | {combo[2]:18s} | "
                f"Valid OAQ MAE={rec['valid_openaq_mae']:.4f} (RMSE={rec['valid_openaq_rmse']:.4f}) | "
                f"Skill={rec['valid_skill_vs_b0']*100:+.2f}% | iter={rec['best_iteration']} ({rec['fit_sec']}s)",
                flush=True,
            )
        if len(seen_combos) >= 3:
            break

    v3_candidates.sort(key=lambda x: x[2]["valid_openaq_mae"])
    best_v3_cfg = v3_candidates[0][2]
    print(f"--> Best V3 Ablation Config: {best_v3_cfg['target_mode']} | {best_v3_cfg['loss_function']} | {best_v3_cfg['train_regime']} (Valid MAE={best_v3_cfg['valid_openaq_mae']:.4f})", flush=True)

    # Phase 2: Focused Hyperparameter Tuning on Valid (high-precision lr=0.03, border_count=254)
    print("\n=== [CatBoost Phase 2] Valid-Only Hyperparameter Tuning (V2 & V3) ===", flush=True)
    hp_grid = [
        {"iterations": 3000, "early_stopping_rounds": 90, "depth": 6, "l2_leaf_reg": 3.0,  "random_strength": 1.0, "bagging_temperature": 0.6, "learning_rate": 0.035, "border_count": 254, "has_time": True},
        {"iterations": 3000, "early_stopping_rounds": 90, "depth": 7, "l2_leaf_reg": 6.0,  "random_strength": 1.5, "bagging_temperature": 0.8, "learning_rate": 0.035, "border_count": 254, "has_time": True},
        {"iterations": 3000, "early_stopping_rounds": 90, "depth": 7, "l2_leaf_reg": 10.0, "random_strength": 1.5, "bagging_temperature": 0.8, "learning_rate": 0.035, "border_count": 254, "has_time": False},
        {"iterations": 2800, "early_stopping_rounds": 90, "depth": 8, "l2_leaf_reg": 12.0, "random_strength": 1.5, "bagging_temperature": 0.8, "learning_rate": 0.035, "border_count": 128, "has_time": True},
        {"iterations": 1800, "early_stopping_rounds": 70, "depth": 6, "l2_leaf_reg": 6.0,  "random_strength": 1.0, "bagging_temperature": 0.8, "learning_rate": 0.045, "border_count": 128, "has_time": True, "boosting_type": "Ordered"},
    ]

    best_v2 = v2_candidates[0]
    for idx, hp in enumerate(hp_grid, 1):
        mdl, p_va, rec = _fit_one_cat(
            train_df, valid_df, fsets["V2"],
            best_v2_cfg["target_mode"], best_v2_cfg["loss_function"], best_v2_cfg["train_regime"],
            params_override=hp,
        )
        rec["stage"] = f"tune_V2_{idx}"
        rec["feature_set"] = "V2"
        ablation_records.append(rec)
        bt = hp.get("boosting_type", "Plain")
        print(f"  [Tune V2 #{idx}] d={hp['depth']} l2={hp['l2_leaf_reg']} ht={hp['has_time']} bt={bt} | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']} ({rec['fit_sec']}s)", flush=True)
        if rec["valid_openaq_mae"] < best_v2[2]["valid_openaq_mae"]:
            best_v2 = (mdl, p_va, rec)

    best_v3 = v3_candidates[0]
    for idx, hp in enumerate(hp_grid, 1):
        mdl, p_va, rec = _fit_one_cat(
            train_df, valid_df, fsets["V3"],
            best_v3_cfg["target_mode"], best_v3_cfg["loss_function"], best_v3_cfg["train_regime"],
            params_override=hp,
        )
        rec["stage"] = f"tune_V3_{idx}"
        rec["feature_set"] = "V3"
        ablation_records.append(rec)
        bt = hp.get("boosting_type", "Plain")
        print(f"  [Tune V3 #{idx}] d={hp['depth']} l2={hp['l2_leaf_reg']} ht={hp['has_time']} bt={bt} | Valid OAQ MAE={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']} ({rec['fit_sec']}s)", flush=True)
        if rec["valid_openaq_mae"] < best_v3[2]["valid_openaq_mae"]:
            best_v3 = (mdl, p_va, rec)

    abl_df = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in ablation_records])
    abl_df.to_csv(reports_dir / "ablation_cat_valid.csv", index=False)

    # Phase 3: Lock winning V1, V2, V3 models, save them, predict ONCE on test
    locked = {
        "CatBoost_V1": (v1_best[0], fsets["V1"], v1_best[2], models_dir / "cat_v1.cbm"),
        "CatBoost_V2": (best_v2[0], fsets["V2"], best_v2[2], models_dir / "cat_v2.cbm"),
        "CatBoost_V3": (best_v3[0], fsets["V3"], best_v3[2], models_dir / "cat_v3.cbm"),
    }

    preds_valid = pd.DataFrame({"hour": valid_df["hour"], "location_id": valid_df["location_id"]})
    preds_test = pd.DataFrame({"hour": test_df["hour"], "location_id": test_df["location_id"]})
    meta_out = {}
    eval_rows = []

    for name, (mdl, feats, rec, mpath) in locked.items():
        mdl.save_model(str(mpath))
        pv = _predict_cat(mdl, valid_df, feats, rec["target_mode"])
        pt = _predict_cat(mdl, test_df, feats, rec["target_mode"])
        preds_valid[name] = pv
        preds_test[name] = pt

        note = f"{rec['target_mode']}|{rec['loss_function']}|{rec['train_regime']}|iter={rec['best_iteration']}"
        eval_rows.append(evaluate_predictions(valid_df, pv, name, split_name="valid", notes=note))
        eval_rows.append(evaluate_predictions(test_df, pt, name, split_name="test", notes=note))

        meta_out[name] = {
            "model_path": str(mpath.relative_to(PROJECT_ROOT)),
            "feature_set": rec["feature_set"],
            "features": feats,
            "cat_features": rec["cat_features"].split(",") if rec["cat_features"] else [],
            "target_mode": rec["target_mode"],
            "loss_function": rec["loss_function"],
            "train_regime": rec["train_regime"],
            "best_iteration": rec["best_iteration"],
            "valid_openaq_mae": rec["valid_openaq_mae"],
            "valid_openaq_rmse": rec["valid_openaq_rmse"],
            "params": rec["params"],
        }

    preds_valid.to_parquet(reports_dir / "preds_cat_valid.parquet", index=False)
    preds_test.to_parquet(reports_dir / "preds_cat_test.parquet", index=False)
    pd.concat(eval_rows, ignore_index=True).to_csv(reports_dir / "metrics_cat.csv", index=False)
    with open(reports_dir / "cat_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== [CatBoost Phase 3] LOCKED MODELS SUMMARY (openaq_strict) ===", flush=True)
    summary = pd.concat(eval_rows, ignore_index=True)
    view = summary[summary["subset"] == "openaq_strict"][["split", "model", "mae", "rmse", "r2", "skill_vs_b0", "notes"]]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    main()
