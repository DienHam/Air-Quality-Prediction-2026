"""
Train, ablate, and perform fine-grained, bracketed One-Factor-at-a-Time (OFAT)
hyperparameter sensitivity analysis for CatBoost (V1, V2, V3) on splits_v2.

STRICT 3-STATION CLEAN TRAINING DESIGN:
- Training & early-stopping & OFAT & combination selection strictly use the 3 clean
  high-coverage OpenAQ stations: Nhan Chinh, DHBK, OceanPark (zero rows from Minh Khai,
  Luu Quang Vu, Nguyen Van Cu ever enter fit(), eval_set, or tuning selection).
- Test evaluation runs ONCE on ALL stations (primary benchmark openaq_strict n=4,424
  includes both the 3 trained stations n=3,987 and zero-shot unseen stations n=437).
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

from common_data import PROJECT_ROOT, PURE_OPENAQ_STATIONS, TRAINED_STATION_NAMES, get_feature_sets, load_and_prepare_data
from eval_utils import evaluate_predictions, get_eval_masks, make_source_weights, regression_metrics

# System / Problem-definition constants (not arbitrary tuning choices)
CAT_SYSTEM_FIXED = {
    "iterations": 3500,
    "early_stopping_rounds": 100,
    "eval_metric": "MAE",
    "border_count": 254,
    "max_ctr_complexity": 2,
    "has_time": True,
    "boosting_type": "Plain",
    "random_seed": 42,
    "allow_writing_files": False,
    "thread_count": -1,
    "verbose": False,
}

# ALL 7 loss / structural / regularization hyperparameters are tested in Phase 2 OFAT
CAT_CONTROL_HP = {
    "huber_delta": 5.0,
    "depth": 6,
    "l2_leaf_reg": 5.0,
    "random_strength": 1.0,
    "bagging_temperature": 1.0,
    "rsm": 0.80,
    "learning_rate": 0.05,
}

HP_KEYS = tuple(CAT_CONTROL_HP.keys())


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


def _hp_sig(hp_dict: Dict) -> Tuple:
    return tuple((k, round(float(hp_dict[k]), 8)) for k in HP_KEYS)


def _fit_one_cat(
    train_3st: pd.DataFrame,
    valid_df: pd.DataFrame,
    features: List[str],
    target_mode: str,
    loss_function: str,
    train_regime: str,
    params_override: Dict | None = None,
) -> Tuple[CatBoostRegressor, np.ndarray, Dict]:
    """Fit a single CatBoost configuration strictly on 3 clean stations; early-stop & select on valid openaq_main3."""
    tr_masks = get_eval_masks(train_3st)
    va_masks = get_eval_masks(valid_df)
    va_m3 = va_masks["openaq_main3"]
    va_strict = va_masks["openaq_strict"]

    if train_regime == "openaq_strict_only":
        tr_sub = train_3st.loc[tr_masks["openaq_strict"]].reset_index(drop=True)
        sw = None
    elif train_regime == "source_weighted":
        tr_sub = train_3st
        sw = make_source_weights(tr_sub, owm_weight=0.25, cams_weight=0.10)
    elif train_regime == "all_uniform":
        tr_sub = train_3st
        sw = None
    else:
        raise ValueError(f"Unknown train_regime: {train_regime}")

    X_tr, cat_cols = _prep_cat_df(tr_sub, features)
    X_va_all, _ = _prep_cat_df(valid_df, features)
    X_va_es = X_va_all.loc[va_m3]

    if target_mode == "residual":
        y_tr = (tr_sub["target_next"] - tr_sub["pm25_now"]).to_numpy(dtype=float)
        y_va_es = (valid_df.loc[va_m3, "target_next"] - valid_df.loc[va_m3, "pm25_now"]).to_numpy(dtype=float)
    elif target_mode == "direct":
        y_tr = tr_sub["target_next"].to_numpy(dtype=float)
        y_va_es = valid_df.loc[va_m3, "target_next"].to_numpy(dtype=float)
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    hp = dict(CAT_CONTROL_HP)
    if len(features) <= 10:
        hp["rsm"] = 1.0
    if params_override:
        for k, v in params_override.items():
            if k in hp:
                hp[k] = v

    resolved_loss = f"Huber:delta={hp['huber_delta']}" if loss_function == "HUBER_AUTO" else loss_function
    cb_params = {
        **CAT_SYSTEM_FIXED,
        "loss_function": resolved_loss,
        "depth": int(hp["depth"]),
        "l2_leaf_reg": float(hp["l2_leaf_reg"]),
        "random_strength": float(hp["random_strength"]),
        "bagging_temperature": float(hp["bagging_temperature"]),
        "rsm": float(hp["rsm"]),
        "learning_rate": float(hp["learning_rate"]),
    }

    tr_pool = Pool(X_tr, y_tr, cat_features=cat_cols, weight=sw)
    va_es_pool = Pool(X_va_es, y_va_es, cat_features=cat_cols)
    va_all_pool = Pool(X_va_all, cat_features=cat_cols)

    t0 = time.perf_counter()
    model = CatBoostRegressor(**cb_params)
    model.fit(tr_pool, eval_set=va_es_pool, use_best_model=True)
    elapsed = time.perf_counter() - t0

    raw_va = model.predict(va_all_pool)
    pred_va = (valid_df["pm25_now"].to_numpy(dtype=float) + raw_va) if target_mode == "residual" else raw_va
    pred_va = np.clip(pred_va, 0.0, None)

    b0_m3_mae = regression_metrics(
        valid_df.loc[va_m3, "target_next"].to_numpy(),
        valid_df.loc[va_m3, "pm25_now"].to_numpy(),
    )["mae"]
    b0_st_mae = regression_metrics(
        valid_df.loc[va_strict, "target_next"].to_numpy(),
        valid_df.loc[va_strict, "pm25_now"].to_numpy(),
    )["mae"]

    m_m3 = regression_metrics(valid_df.loc[va_m3, "target_next"].to_numpy(), pred_va[va_m3], b0_mae=b0_m3_mae)
    m_st = regression_metrics(valid_df.loc[va_strict, "target_next"].to_numpy(), pred_va[va_strict], b0_mae=b0_st_mae)
    m_all = regression_metrics(valid_df["target_next"].to_numpy(), pred_va)

    rec = {
        "target_mode": target_mode,
        "loss_function": resolved_loss,
        "train_regime": train_regime,
        "n_features": len(features),
        "cat_features": ",".join(cat_cols),
        "train_rows": len(tr_sub),
        **{k: hp[k] for k in HP_KEYS},
        "best_iteration": int(model.get_best_iteration()),
        "valid_main3_mae": m_m3["mae"],
        "valid_main3_rmse": m_m3["rmse"],
        "valid_main3_r2": m_m3["r2"],
        "valid_main3_skill_vs_b0": m_m3["skill_vs_b0"],
        "valid_openaq_mae": m_st["mae"],
        "valid_openaq_rmse": m_st["rmse"],
        "valid_mixed_mae": m_all["mae"],
        "fit_sec": round(elapsed, 2),
        "params": {**cb_params, "huber_delta": hp["huber_delta"]},
    }
    return model, pred_va, rec


def _predict_cat(model: CatBoostRegressor, df: pd.DataFrame, features: List[str], target_mode: str) -> np.ndarray:
    X, cat_cols = _prep_cat_df(df, features)
    raw = model.predict(Pool(X, cat_features=cat_cols))
    pred = (df["pm25_now"].to_numpy(dtype=float) + raw) if target_mode == "residual" else raw
    return np.clip(pred, 0.0, None)


def _next_step_value(val: float, direction: int, is_int: bool, lo: float, hi: float) -> float | int | None:
    if is_int:
        nxt = int(val) + direction
        if nxt < int(lo) or nxt > int(hi):
            return None
        return nxt
    if direction < 0:
        if val <= lo + 1e-12:
            return None
        if val < 1.0:
            cand = max(lo, round(val * 0.65, 3))
        elif val <= 5.0:
            cand = max(lo, round(val - 0.5, 3))
        else:
            cand = max(lo, round(val * 0.65, 2))
        return None if abs(cand - val) < 1e-9 else cand
    else:
        if val >= hi - 1e-12:
            return None
        if val == 0.0:
            cand = min(hi, 0.25)
        elif val < 1.0:
            cand = min(hi, round(val * 1.4, 3))
        else:
            cand = min(hi, round(val * 1.4, 2))
        return None if abs(cand - val) < 1e-9 else cand


def main() -> None:
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports" / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, valid_df, test_df, _ = load_and_prepare_data()
    fsets = get_feature_sets()

    # Strictly filter training set to the 3 clean high-coverage stations
    train_3st = train_df[train_df["location_id"].isin(PURE_OPENAQ_STATIONS)].reset_index(drop=True)
    assert len(train_3st) == 21144, f"Expected 21144 3-station train rows, got {len(train_3st)}"
    assert set(train_3st["station_name"].unique()) == set(TRAINED_STATION_NAMES)

    # =========================================================================
    # Phase 1: Controlled One-Factor Problem-Design Ablation (Valid openaq_main3)
    # =========================================================================
    print("=== [CatBoost Phase 1] 3-Station Design Ablation (Valid openaq_main3, n=4,276) ===", flush=True)
    design_plan = [
        ("D1_V1_Direct_All",        "V1", "direct",   "MAE",        "all_uniform",        "V1 minimal, direct, 3st all (21,144)"),
        ("D2_V1_Direct_OAQ",        "V1", "direct",   "MAE",        "openaq_strict_only", "V1 -> filter OpenAQ strict (19,081)"),
        ("D3_V1_Residual_OAQ",      "V1", "residual", "HUBER_AUTO", "openaq_strict_only", "V1 -> residual target delta_y"),
        ("D4_V2_Residual_OAQ",      "V2", "residual", "HUBER_AUTO", "openaq_strict_only", "Feature V1 -> V2 (87 features)"),
        ("D5_V3_Control",           "V3", "residual", "HUBER_AUTO", "openaq_strict_only", "Feature V2 -> V3 (97 features) [Control]"),
        ("D6_V3_Direct_OAQ",        "V3", "direct",   "HUBER_AUTO", "openaq_strict_only", "Target: residual -> direct vs D5"),
        ("D7_V3_Residual_All",      "V3", "residual", "HUBER_AUTO", "all_uniform",        "Regime: openaq_only -> all_uniform vs D5"),
        ("D8_V3_Residual_Weighted", "V3", "residual", "HUBER_AUTO", "source_weighted",    "Regime: openaq_only -> source_weighted vs D5"),
        ("D9_V3_Residual_MAE",      "V3", "residual", "MAE",        "openaq_strict_only", "Loss: Huber:5 -> pure MAE vs D5"),
        ("D10_V3_Residual_RMSE",    "V3", "residual", "RMSE",       "openaq_strict_only", "Loss: Huber:5 -> pure RMSE vs D5"),
    ]

    ablation_records = []
    design_runs: Dict[str, Tuple[CatBoostRegressor, np.ndarray, Dict]] = {}

    for run_id, fver, tmode, loss_fn, regime, desc in design_plan:
        mdl, p_va, rec = _fit_one_cat(train_3st, valid_df, fsets[fver], tmode, loss_fn, regime)
        rec["run_id"] = run_id
        rec["stage"] = "design_ablation"
        rec["feature_set"] = fver
        rec["note"] = desc
        ablation_records.append(rec)
        design_runs[run_id] = (mdl, p_va, rec)
        print(
            f"  [{run_id:24s}] Valid M3 MAE={rec['valid_main3_mae']:.4f} "
            f"(strict={rec['valid_openaq_mae']:.4f}, RMSE={rec['valid_main3_rmse']:.4f}) "
            f"| iter={rec['best_iteration']} ({rec['fit_sec']}s)",
            flush=True,
        )

    v1_best = min(
        [design_runs[k] for k in ("D1_V1_Direct_All", "D2_V1_Direct_OAQ", "D3_V1_Residual_OAQ")],
        key=lambda x: x[2]["valid_main3_mae"],
    )

    v3_design_keys = [k for k in design_runs if design_runs[k][2]["feature_set"] == "V3"]
    best_v3_design_key = min(v3_design_keys, key=lambda k: design_runs[k][2]["valid_main3_mae"])
    control_run = design_runs[best_v3_design_key]
    ctrl_cfg = control_run[2]
    loss_mode = "HUBER_AUTO" if str(ctrl_cfg["loss_function"]).startswith("Huber:") else str(ctrl_cfg["loss_function"])
    print(
        f"--> Winning V3 Design: {best_v3_design_key} "
        f"({ctrl_cfg['target_mode']} | {ctrl_cfg['loss_function']} | {ctrl_cfg['train_regime']}, "
        f"Valid M3 MAE={ctrl_cfg['valid_main3_mae']:.4f}, strict={ctrl_cfg['valid_openaq_mae']:.4f})",
        flush=True,
    )

    abl_df = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in ablation_records])
    abl_df.to_csv(reports_dir / "ablation_cat_valid.csv", index=False)

    run_cache: Dict[Tuple, Tuple[CatBoostRegressor, np.ndarray, Dict]] = {_hp_sig(ctrl_cfg["params"]): control_run}

    def _fit_cached(hp_override: Dict) -> Tuple[CatBoostRegressor, np.ndarray, Dict]:
        full_hp = {**CAT_CONTROL_HP, **hp_override}
        sig = _hp_sig(full_hp)
        if sig in run_cache:
            m, p, r = run_cache[sig]
            return m, p, dict(r)
        m, p, r = _fit_one_cat(
            train_3st, valid_df, fsets["V3"],
            ctrl_cfg["target_mode"], loss_mode, ctrl_cfg["train_regime"],
            params_override=full_hp,
        )
        run_cache[sig] = (m, p, r)
        return m, p, dict(r)

    # =========================================================================
    # Phase 2: Fine-Grained, Auto-Bracketed OFAT across ALL 7 Hyperparameters
    # =========================================================================
    print("\n=== [CatBoost Phase 2] Fine-Grained Bracketed OFAT (7 Hyperparameters, V3) ===", flush=True)
    sweeps = [
        ("huber_delta",         [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0],            False, 0.5,  30.0),
        ("depth",               [4, 5, 6, 7, 8, 9],                                     True,  2,    10),
        ("l2_leaf_reg",         [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0, 20.0, 30.0, 45.0], False, 0.1, 150.0),
        ("random_strength",     [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0],                   False, 0.0,  15.0),
        ("bagging_temperature", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0],                        False, 0.0,  10.0),
        ("rsm",                 [0.55, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00],       False, 0.30, 1.00),
        ("learning_rate",       [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12],       False, 0.005, 0.25),
    ]

    ofat_records = []
    ofat_runs: List[Tuple[CatBoostRegressor, np.ndarray, Dict]] = []
    best_per_param: Dict[str, Tuple[float | int, float]] = {}

    for pname, init_vals, is_int, lo, hi in sweeps:
        if pname == "huber_delta" and loss_mode != "HUBER_AUTO":
            continue
        ctrl_val = CAT_CONTROL_HP[pname]
        sweep_map: Dict[float, Dict] = {}

        def _eval_val(val: float | int, is_ext: bool = False) -> Dict:
            is_ctrl = abs(float(val) - float(ctrl_val)) < 1e-12
            mdl, p_va, rec = _fit_cached({pname: val})
            rec["stage"] = "ofat_sweep"
            rec["feature_set"] = "V3"
            rec["sweep_param"] = pname
            rec["sweep_value"] = val
            rec["is_control"] = is_ctrl
            rec["is_extension"] = is_ext
            rec["delta_vs_control_mae"] = rec["valid_main3_mae"] - ctrl_cfg["valid_main3_mae"]
            ofat_records.append(rec)
            ofat_runs.append((mdl, p_va, rec))
            sweep_map[float(val)] = rec
            tag = " [Control]" if is_ctrl else (" [Ext]" if is_ext else "")
            print(
                f"  [OFAT {pname:19s}={str(val):5s}{tag:10s}] "
                f"Valid M3 MAE={rec['valid_main3_mae']:.4f} (Δ={rec['delta_vs_control_mae']:+.4f}) "
                f"| strict={rec['valid_openaq_mae']:.4f} | iter={rec['best_iteration']} ({rec['fit_sec']}s)",
                flush=True,
            )
            return rec

        for val in init_vals:
            _eval_val(val, is_ext=False)

        # Auto-bracketing up to 3 extension steps on boundary argmin
        for _ in range(3):
            ordered_vals = sorted(sweep_map.keys())
            best_k = min(ordered_vals, key=lambda k: sweep_map[k]["valid_main3_mae"])
            if best_k == ordered_vals[0]:
                nxt = _next_step_value(best_k, -1, is_int, lo, hi)
                if nxt is None or float(nxt) in sweep_map:
                    break
                _eval_val(nxt, is_ext=True)
            elif best_k == ordered_vals[-1]:
                nxt = _next_step_value(best_k, +1, is_int, lo, hi)
                if nxt is None or float(nxt) in sweep_map:
                    break
                _eval_val(nxt, is_ext=True)
            else:
                break

        ordered_vals = sorted(sweep_map.keys())
        best_k = min(ordered_vals, key=lambda k: sweep_map[k]["valid_main3_mae"])
        best_r = sweep_map[best_k]
        bracketed = (best_k != ordered_vals[0]) and (best_k != ordered_vals[-1])
        best_per_param[pname] = (best_r["sweep_value"], best_r["valid_main3_mae"])
        print(
            f"  --> Best {pname} on Valid M3: {best_r['sweep_value']} "
            f"(MAE={best_r['valid_main3_mae']:.4f}, bracketed={bracketed})",
            flush=True,
        )

    # =========================================================================
    # Phase 3: Combination Verification (Control, Best_Single, Greedy, All_OFAT)
    # =========================================================================
    print("\n=== [CatBoost Phase 3] Combination Verification & Locking ===", flush=True)
    best_single_ofat = min(ofat_runs, key=lambda x: x[2]["valid_main3_mae"])
    active_keys = [k for k in HP_KEYS if k in best_per_param]

    combo_candidates: List[Tuple[str, Tuple[CatBoostRegressor, np.ndarray, Dict]]] = []

    ctrl_copy = (
        control_run[0], control_run[1],
        {**control_run[2], "stage": "combination_check", "sweep_param": "combination", "sweep_value": "Control", "is_control": True, "is_extension": False, "delta_vs_control_mae": 0.0},
    )
    combo_candidates.append(("Control", ctrl_copy))

    bso_copy = (
        best_single_ofat[0], best_single_ofat[1],
        {**best_single_ofat[2], "stage": "combination_check", "sweep_param": "combination", "sweep_value": f"Best_Single_OFAT({best_single_ofat[2]['sweep_param']}={best_single_ofat[2]['sweep_value']})", "is_control": False, "is_extension": False},
    )
    bso_copy[2]["delta_vs_control_mae"] = bso_copy[2]["valid_main3_mae"] - ctrl_cfg["valid_main3_mae"]
    combo_candidates.append(("Best_Single_OFAT", bso_copy))

    comb_all_hp = {k: best_per_param[k][0] for k in active_keys}
    m_all, p_all, r_all = _fit_cached(comb_all_hp)
    r_all.update({"stage": "combination_check", "feature_set": "V3", "sweep_param": "combination", "sweep_value": "Combined_All_OFAT", "is_control": False, "is_extension": False, "delta_vs_control_mae": r_all["valid_main3_mae"] - ctrl_cfg["valid_main3_mae"]})
    combo_candidates.append(("Combined_All_OFAT", (m_all, p_all, r_all)))

    # Greedy sequential acceptance starting from Control (ordered by single-factor MAE gain)
    param_gains = sorted(
        [(k, best_per_param[k][0], best_per_param[k][1] - ctrl_cfg["valid_main3_mae"]) for k in active_keys],
        key=lambda t: t[2],
    )
    greedy_hp = dict(CAT_CONTROL_HP)
    greedy_best_run = control_run
    greedy_best_mae = ctrl_cfg["valid_main3_mae"]
    accepted_steps = []
    for pname, best_val, single_delta in param_gains:
        if single_delta >= -1e-6 or abs(float(best_val) - float(greedy_hp[pname])) < 1e-12:
            continue
        trial_hp = {**greedy_hp, pname: best_val}
        m_t, p_t, r_t = _fit_cached(trial_hp)
        if r_t["valid_main3_mae"] < greedy_best_mae - 1e-6:
            greedy_hp = trial_hp
            greedy_best_run = (m_t, p_t, r_t)
            greedy_best_mae = r_t["valid_main3_mae"]
            accepted_steps.append(f"{pname}={best_val}")
            print(f"    [Greedy ACCEPT] +{pname}={best_val} -> Valid M3 MAE={greedy_best_mae:.4f}", flush=True)
        else:
            print(f"    [Greedy REJECT] +{pname}={best_val} -> Valid M3 MAE={r_t['valid_main3_mae']:.4f} (worse than {greedy_best_mae:.4f})", flush=True)

    g_rec = dict(greedy_best_run[2])
    g_rec.update({"stage": "combination_check", "feature_set": "V3", "sweep_param": "combination", "sweep_value": "Greedy_Sequential", "is_control": False, "is_extension": False, "delta_vs_control_mae": g_rec["valid_main3_mae"] - ctrl_cfg["valid_main3_mae"], "accepted_steps": ", ".join(accepted_steps) or "none"})
    combo_candidates.append(("Greedy_Sequential", (greedy_best_run[0], greedy_best_run[1], g_rec)))

    for cname, (_, _, rc) in combo_candidates:
        ofat_records.append(rc)
        hp_str = " ".join(f"{k}={rc[k]}" for k in HP_KEYS)
        print(
            f"  [{cname:20s}] Valid M3 MAE={rc['valid_main3_mae']:.4f} (Δ={rc['delta_vs_control_mae']:+.4f}) "
            f"| strict={rc['valid_openaq_mae']:.4f} | RMSE={rc['valid_main3_rmse']:.4f} | iter={rc['best_iteration']} | {hp_str}",
            flush=True,
        )

    winner_name, best_v3 = min(combo_candidates, key=lambda kv: kv[1][2]["valid_main3_mae"])
    best_v3_hp = {k: best_v3[2][k] for k in HP_KEYS}
    print(f"--> LOCKED CatBoost_V3: {winner_name} (Valid M3 MAE={best_v3[2]['valid_main3_mae']:.4f}, strict={best_v3[2]['valid_openaq_mae']:.4f})", flush=True)

    # V2 comparison: V2 Control (D4) vs V2 with locked V3 hyperparams (strictly on valid_main3_mae)
    v2_ctrl_run = design_runs["D4_V2_Residual_OAQ"]
    if _hp_sig(best_v3[2]["params"]) == _hp_sig(v2_ctrl_run[2]["params"]):
        best_v2 = v2_ctrl_run
    else:
        v2_locked_hp_run = _fit_one_cat(
            train_3st, valid_df, fsets["V2"],
            ctrl_cfg["target_mode"], loss_mode, ctrl_cfg["train_regime"],
            params_override=best_v3_hp,
        )
        v2_locked_hp_run[2]["feature_set"] = "V2"
        best_v2 = min([v2_ctrl_run, v2_locked_hp_run], key=lambda x: x[2]["valid_main3_mae"])
    print(
        f"--> LOCKED CatBoost_V2: Valid M3 MAE={best_v2[2]['valid_main3_mae']:.4f} "
        f"(strict={best_v2[2]['valid_openaq_mae']:.4f}, depth={best_v2[2]['depth']}, lr={best_v2[2]['learning_rate']}, iter={best_v2[2]['best_iteration']})",
        flush=True,
    )

    ofat_df = pd.DataFrame([{k: v for k, v in r.items() if k != "params"} for r in ofat_records])
    ofat_df.to_csv(reports_dir / "ofat_cat_valid.csv", index=False)

    # Save locked models and generate single-shot test predictions across ALL 6 stations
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

        note = f"3st|{rec['target_mode']}|{rec['loss_function']}|{rec['train_regime']}|iter={rec['best_iteration']}"
        eval_rows.append(evaluate_predictions(valid_df, pv, name, split_name="valid", notes=note))
        eval_rows.append(evaluate_predictions(test_df, pt, name, split_name="test", notes=note))

        meta_out[name] = {
            "model_path": str(mpath.relative_to(PROJECT_ROOT)),
            "trained_stations": TRAINED_STATION_NAMES,
            "feature_set": rec["feature_set"],
            "features": feats,
            "cat_features": rec["cat_features"].split(",") if rec["cat_features"] else [],
            "target_mode": rec["target_mode"],
            "loss_function": rec["loss_function"],
            "train_regime": rec["train_regime"],
            "train_rows": int(rec["train_rows"]),
            "best_iteration": int(rec["best_iteration"]),
            "fit_sec": float(rec["fit_sec"]),
            "valid_main3_mae": float(rec["valid_main3_mae"]),
            "valid_main3_rmse": float(rec["valid_main3_rmse"]),
            "valid_openaq_mae": float(rec["valid_openaq_mae"]),
            "valid_openaq_rmse": float(rec["valid_openaq_rmse"]),
            "selection_source": winner_name if name == "CatBoost_V3" else "valid_best",
            "params": rec["params"],
        }

    preds_valid.to_parquet(reports_dir / "preds_cat_valid.parquet", index=False)
    preds_test.to_parquet(reports_dir / "preds_cat_test.parquet", index=False)
    pd.concat(eval_rows, ignore_index=True).to_csv(reports_dir / "metrics_cat.csv", index=False)
    with open(reports_dir / "cat_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== [CatBoost Summary] LOCKED 3-STATION MODELS ON VALID & TEST (openaq_strict) ===", flush=True)
    summary = pd.concat(eval_rows, ignore_index=True)
    view = summary[summary["subset"].isin(["openaq_strict", "openaq_main3", "openaq_unseen"])][
        ["split", "subset", "model", "n", "mae", "rmse", "r2", "skill_vs_b0"]
    ]
    print(view.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)


if __name__ == "__main__":
    main()
