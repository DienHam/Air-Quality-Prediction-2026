"""
Retune XGBoost and CatBoost on V3 spatial features, then build Ensemble V4.

Selection uses valid OpenAQ-strict MAE only. Test is scored once after the
locked configs and blend weight are chosen.
"""
from __future__ import annotations

import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import PROJECT_ROOT, PURE_OPENAQ_STATIONS, get_feature_sets, load_and_prepare_data
from eval_utils import evaluate_by_station, evaluate_predictions, get_eval_masks, make_source_weights, regression_metrics

SEED = 42
# --three-stations: train, select and test on Nhan Chinh, DHBK and OceanPark only.
THREE_STATIONS = "--three-stations" in sys.argv
STATION_IDS = PURE_OPENAQ_STATIONS if THREE_STATIONS else None
RUN_NAME = "ensemble_v4_3st" if THREE_STATIONS else "ensemble_v4"
REPORT_DIR = PROJECT_ROOT / "reports" / RUN_NAME
MODEL_DIR = PROJECT_ROOT / "models" / RUN_NAME
# Test MAE of earlier models on the same OpenAQ-strict rows, for side-by-side reading.
REFERENCE = (
    {
        "ensemble_v4_all_station_train_test_mae": 6.0063,
        "ensemble_v3_test_mae": 5.594344222778636,
        "timesfm3_test_mae": 5.7656,
        "chronos2_test_mae": 5.8238,
        "b0_test_mae": 8.1732,
    }
    if THREE_STATIONS
    else {
        "ensemble_v3_test_mae": 5.569651887347543,
        "timesfm3_test_mae": 5.7092,
        "chronos2_test_mae": 5.8125,
        "b0_test_mae": 7.874820865836745,
    }
)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def _prep_xgb(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df[features].copy()
    if "station_name" in out.columns:
        out["station_name"] = out["station_name"].astype("category")
    return out


def _prep_cat(df: pd.DataFrame, features: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    out = df[features].copy()
    cat_cols: List[str] = []
    if "station_name" in out.columns:
        out["station_name"] = out["station_name"].astype(str)
        cat_cols.append("station_name")
    if "hour_of_day" in out.columns:
        out["hour_of_day"] = out["hour_of_day"].astype(int)
        cat_cols.append("hour_of_day")
    return out, cat_cols


def _target(df: pd.DataFrame, mode: str) -> np.ndarray:
    y = df["target_next"].to_numpy(dtype=float)
    if mode == "residual":
        return y - df["pm25_now"].to_numpy(dtype=float)
    if mode == "direct":
        return y
    raise ValueError(mode)


def _decode(df: pd.DataFrame, raw: np.ndarray, mode: str) -> np.ndarray:
    pred = df["pm25_now"].to_numpy(dtype=float) + raw if mode == "residual" else raw
    return np.clip(pred, 0.0, None)


def _strict_mae(df: pd.DataFrame, pred: np.ndarray) -> Dict[str, float]:
    mask = get_eval_masks(df)["openaq_strict"]
    b0 = regression_metrics(df.loc[mask, "target_next"].to_numpy(), df.loc[mask, "pm25_now"].to_numpy())
    return regression_metrics(df.loc[mask, "target_next"].to_numpy(), pred[mask], b0_mae=b0["mae"])


class Tuner:
    def __init__(self) -> None:
        self.train_df, self.valid_df, self.test_df, self.info = load_and_prepare_data(station_ids=STATION_IDS)
        self.features = get_feature_sets()["V3"]
        self.trials: List[Dict[str, Any]] = []
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self._load_trials()

    def _load_trials(self) -> None:
        path = REPORT_DIR / "tuning_trials.csv"
        if not path.exists():
            return
        frame = pd.read_csv(path)
        self.trials = frame.where(pd.notna(frame), None).to_dict(orient="records")
        print(f"Resumed {len(self.trials)} completed trials", flush=True)

    def _stage_done(self, stage: str) -> bool:
        return any(row.get("stage") == stage for row in self.trials)

    def _best_in_stage(self, stage: str) -> Dict[str, Any]:
        rows = [r for r in self.trials if r.get("stage") == stage and float(r["valid_openaq_mae"]) < 20]
        return min(rows, key=lambda r: float(r["valid_openaq_mae"]))

    def _train_slice(self, regime: str) -> Tuple[pd.DataFrame, np.ndarray | None]:
        masks = get_eval_masks(self.train_df)
        if regime == "openaq_strict_only":
            return self.train_df.loc[masks["openaq_strict"]].reset_index(drop=True), None
        if regime == "source_weighted":
            return self.train_df, make_source_weights(self.train_df, owm_weight=0.25, cams_weight=0.10)
        if regime == "all_uniform":
            return self.train_df, None
        raise ValueError(regime)

    def fit_xgb(self, cfg: Dict[str, Any]) -> Tuple[xgb.XGBRegressor, np.ndarray, Dict[str, Any]]:
        tr, sw = self._train_slice(cfg["train_regime"])
        va_strict = get_eval_masks(self.valid_df)["openaq_strict"]
        X_tr = _prep_xgb(tr, self.features)
        X_va = _prep_xgb(self.valid_df, self.features)
        params = {
            "n_estimators": cfg.get("n_estimators", 2500),
            "learning_rate": cfg.get("learning_rate", 0.04),
            "max_depth": cfg.get("max_depth", 7),
            "min_child_weight": cfg.get("min_child_weight", 25),
            "subsample": cfg.get("subsample", 0.85),
            "colsample_bytree": cfg.get("colsample_bytree", 0.75),
            "colsample_bylevel": cfg.get("colsample_bylevel", 1.0),
            "reg_alpha": cfg.get("reg_alpha", 0.5),
            "reg_lambda": cfg.get("reg_lambda", 8.0),
            "gamma": cfg.get("gamma", 0.05),
            "max_delta_step": cfg.get("max_delta_step", 0),
            "objective": cfg.get("objective", "reg:absoluteerror"),
            "eval_metric": "mae",
            "tree_method": "hist",
            "enable_categorical": True,
            "early_stopping_rounds": cfg.get("early_stopping_rounds", 80),
            "random_state": SEED,
            "n_jobs": -1,
        }
        t0 = time.perf_counter()
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_tr,
            _target(tr, cfg["target_mode"]),
            sample_weight=sw,
            eval_set=[(X_va.loc[va_strict], _target(self.valid_df.loc[va_strict], cfg["target_mode"]))],
            verbose=False,
        )
        pred = _decode(self.valid_df, model.predict(X_va), cfg["target_mode"])
        metrics = _strict_mae(self.valid_df, pred)
        rec = {
            "family": "xgboost",
            "stage": cfg["stage"],
            "target_mode": cfg["target_mode"],
            "objective": params["objective"],
            "train_regime": cfg["train_regime"],
            "best_iteration": int(getattr(model, "best_iteration", params["n_estimators"])),
            "valid_openaq_mae": metrics["mae"],
            "valid_openaq_rmse": metrics["rmse"],
            "valid_skill_vs_b0": metrics["skill_vs_b0"],
            "fit_sec": round(time.perf_counter() - t0, 2),
            "params": params,
        }
        rec.update({k: cfg[k] for k in cfg if k not in rec})
        self._log(rec)
        return model, pred, rec

    def _cat_trial_match(self, cfg: Dict[str, Any]) -> Dict[str, Any] | None:
        keys = [
            "stage",
            "target_mode",
            "loss_function",
            "train_regime",
            "learning_rate",
            "iterations",
            "depth",
            "l2_leaf_reg",
            "min_data_in_leaf",
            "random_strength",
            "bagging_temperature",
            "rsm",
            "border_count",
            "max_ctr_complexity",
            "has_time",
            "boosting_type",
        ]
        defaults = {
            "learning_rate": 0.05,
            "iterations": 2500,
            "depth": 7,
            "l2_leaf_reg": 10.0,
            "min_data_in_leaf": 1,
            "random_strength": 1.5,
            "bagging_temperature": 0.8,
            "rsm": 0.75,
            "border_count": 254,
            "max_ctr_complexity": 2,
            "has_time": False,
            "boosting_type": "Plain",
        }
        for row in self.trials:
            if row.get("family") != "catboost":
                continue
            ok = True
            for key in keys:
                left = cfg.get(key, defaults.get(key))
                right = row.get(key, defaults.get(key))
                if left is None or right is None:
                    continue
                if isinstance(left, float) or isinstance(right, float):
                    if abs(float(left) - float(right)) > 1e-9:
                        ok = False
                        break
                elif str(left) != str(right):
                    ok = False
                    break
            if ok:
                return row
        return None

    def fit_cat(self, cfg: Dict[str, Any]) -> Tuple[CatBoostRegressor | None, np.ndarray | None, Dict[str, Any]]:
        cached = self._cat_trial_match(cfg)
        if cached is not None and cfg.get("stage") != "cat_locked":
            print(
                f"  [catboost|{cfg['stage']}] cached valid MAE={float(cached['valid_openaq_mae']):.4f}",
                flush=True,
            )
            return None, None, cached
        tr, sw = self._train_slice(cfg["train_regime"])
        va_strict = get_eval_masks(self.valid_df)["openaq_strict"]
        X_tr, cat_cols = _prep_cat(tr, self.features)
        X_va, _ = _prep_cat(self.valid_df, self.features)
        params = {
            "iterations": cfg.get("iterations", 2500),
            "learning_rate": cfg.get("learning_rate", 0.05),
            "depth": cfg.get("depth", 7),
            "l2_leaf_reg": cfg.get("l2_leaf_reg", 10.0),
            "min_data_in_leaf": cfg.get("min_data_in_leaf", 1),
            "random_strength": cfg.get("random_strength", 1.5),
            "bagging_temperature": cfg.get("bagging_temperature", 0.8),
            "rsm": cfg.get("rsm", 0.75),
            "border_count": cfg.get("border_count", 254),
            "max_ctr_complexity": cfg.get("max_ctr_complexity", 2),
            "loss_function": cfg.get("loss_function", "Huber:delta=10"),
            "eval_metric": "MAE",
            "has_time": cfg.get("has_time", False),
            "boosting_type": cfg.get("boosting_type", "Plain"),
            "random_seed": SEED,
            "early_stopping_rounds": cfg.get("early_stopping_rounds", 80),
            "allow_writing_files": False,
            "thread_count": -1,
            "verbose": False,
        }
        t0 = time.perf_counter()
        model = CatBoostRegressor(**params)
        model.fit(
            Pool(X_tr, _target(tr, cfg["target_mode"]), cat_features=cat_cols, weight=sw),
            eval_set=Pool(
                X_va.loc[va_strict],
                _target(self.valid_df.loc[va_strict], cfg["target_mode"]),
                cat_features=cat_cols,
            ),
            use_best_model=True,
        )
        pred = _decode(self.valid_df, model.predict(Pool(X_va, cat_features=cat_cols)), cfg["target_mode"])
        metrics = _strict_mae(self.valid_df, pred)
        best_iter = int(model.get_best_iteration() or params["iterations"])
        rec = {
            "family": "catboost",
            "stage": cfg["stage"],
            "target_mode": cfg["target_mode"],
            "loss_function": params["loss_function"],
            "train_regime": cfg["train_regime"],
            "best_iteration": best_iter,
            "valid_openaq_mae": metrics["mae"],
            "valid_openaq_rmse": metrics["rmse"],
            "valid_skill_vs_b0": metrics["skill_vs_b0"],
            "fit_sec": round(time.perf_counter() - t0, 2),
            "params": params,
        }
        rec.update({k: cfg[k] for k in cfg if k not in rec})
        self._log(rec)
        return model, pred, rec

    def _log(self, rec: Dict[str, Any]) -> None:
        self.trials.append(rec)
        print(
            f"  [{rec['family']}|{rec['stage']}] valid MAE={rec['valid_openaq_mae']:.4f} "
            f"iter={rec['best_iteration']} {rec['fit_sec']}s",
            flush=True,
        )
        flat = [{k: v for k, v in row.items() if k != "params"} for row in self.trials]
        pd.DataFrame(flat).to_csv(REPORT_DIR / "tuning_trials.csv", index=False)

    def _best(self, family: str) -> Dict[str, Any]:
        rows = [r for r in self.trials if r["family"] == family and float(r["valid_openaq_mae"]) < 20]
        return min(rows, key=lambda r: float(r["valid_openaq_mae"]))

    def xgb_config_from_trials(self) -> Dict[str, Any]:
        winner = self._best_in_stage("xgb_ablation")
        locked = {
            "target_mode": winner["target_mode"],
            "objective": winner["objective"],
            "train_regime": winner["train_regime"],
            "learning_rate": 0.04,
            "n_estimators": 2500,
            "early_stopping_rounds": 80,
            "max_depth": int(winner.get("max_depth") or 7),
            "min_child_weight": float(winner.get("min_child_weight") or 25),
            "subsample": float(winner.get("subsample") or 0.85),
            "colsample_bytree": float(winner.get("colsample_bytree") or 0.75),
            "colsample_bylevel": 1.0,
            "reg_alpha": float(winner.get("reg_alpha") or 0.5),
            "reg_lambda": float(winner.get("reg_lambda") or 8.0),
            "gamma": float(winner.get("gamma") or 0.05),
            "max_delta_step": 0,
        }
        stage_keys = [
            ("xgb_depth", "max_depth", int),
            ("xgb_min_child", "min_child_weight", float),
            ("xgb_subsample", "subsample", float),
            ("xgb_colsample", "colsample_bytree", float),
            ("xgb_collevel", "colsample_bylevel", float),
            ("xgb_lambda", "reg_lambda", float),
            ("xgb_alpha", "reg_alpha", float),
            ("xgb_gamma", "gamma", float),
            ("xgb_delta", "max_delta_step", float),
        ]
        for stage, key, caster in stage_keys:
            if self._stage_done(stage):
                locked[key] = caster(self._best_in_stage(stage)[key])
        if self._stage_done("xgb_lr"):
            best_lr = self._best_in_stage("xgb_lr")
            locked["learning_rate"] = float(best_lr["learning_rate"])
            locked["n_estimators"] = 6000
            locked["early_stopping_rounds"] = 150
        return locked

    def tune_xgb(self) -> Dict[str, Any]:
        if self._stage_done("xgb_lr"):
            locked = self.xgb_config_from_trials()
            print(f"=== Reusing locked XGBoost search: {locked} ===", flush=True)
            return locked
        print("=== XGBoost: target / loss / train regime ===", flush=True)
        base = {
            "target_mode": "residual",
            "objective": "reg:absoluteerror",
            "train_regime": "openaq_strict_only",
            "learning_rate": 0.04,
            "n_estimators": 2500,
            "early_stopping_rounds": 80,
            "max_depth": 7,
            "min_child_weight": 25,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "reg_alpha": 0.5,
            "reg_lambda": 8.0,
            "gamma": 0.05,
        }
        for target_mode in ["residual", "direct"]:
            for objective in ["reg:absoluteerror", "reg:pseudohubererror", "reg:squarederror"]:
                for regime in ["openaq_strict_only", "source_weighted"]:
                    cfg = deepcopy(base)
                    cfg.update(
                        {
                            "stage": "xgb_ablation",
                            "target_mode": target_mode,
                            "objective": objective,
                            "train_regime": regime,
                        }
                    )
                    self.fit_xgb(cfg)

        winner = self._best("xgboost")
        locked = {
            "target_mode": winner["target_mode"],
            "objective": winner["objective"],
            "train_regime": winner["train_regime"],
            "learning_rate": 0.04,
            "n_estimators": 2500,
            "early_stopping_rounds": 80,
            "max_depth": 7,
            "min_child_weight": 25,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "colsample_bylevel": 1.0,
            "reg_alpha": 0.5,
            "reg_lambda": 8.0,
            "gamma": 0.05,
            "max_delta_step": 0,
        }

        stages = [
            ("xgb_depth", "max_depth", [4, 5, 6, 7, 8, 9, 10]),
            ("xgb_min_child", "min_child_weight", [8, 15, 25, 40, 60, 80]),
            ("xgb_subsample", "subsample", [0.60, 0.70, 0.80, 0.85, 0.90, 1.00]),
            ("xgb_colsample", "colsample_bytree", [0.50, 0.60, 0.70, 0.75, 0.85, 1.00]),
            ("xgb_collevel", "colsample_bylevel", [0.70, 0.85, 1.00]),
            ("xgb_lambda", "reg_lambda", [1.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0]),
            ("xgb_alpha", "reg_alpha", [0.0, 0.1, 0.5, 1.0, 2.0, 4.0]),
            ("xgb_gamma", "gamma", [0.0, 0.05, 0.10, 0.30, 0.50]),
            ("xgb_delta", "max_delta_step", [0, 1, 3]),
        ]
        for stage, key, values in stages:
            print(f"=== XGBoost stage {stage} ===", flush=True)
            best_mae = None
            best_val = locked[key]
            for val in values:
                cfg = deepcopy(locked)
                cfg["stage"] = stage
                cfg[key] = val
                _, _, rec = self.fit_xgb(cfg)
                if best_mae is None or rec["valid_openaq_mae"] < best_mae:
                    best_mae = rec["valid_openaq_mae"]
                    best_val = val
            locked[key] = best_val
            print(f"--> keep {key}={best_val} (MAE={best_mae:.4f})", flush=True)

        print("=== XGBoost stage learning_rate refine ===", flush=True)
        best_mae = None
        best_lr = 0.02
        best_iter_cap = 6000
        for lr in [0.01, 0.015, 0.02, 0.03, 0.04, 0.05]:
            cfg = deepcopy(locked)
            cfg.update(
                {
                    "stage": "xgb_lr",
                    "learning_rate": lr,
                    "n_estimators": 6000,
                    "early_stopping_rounds": 150,
                }
            )
            _, _, rec = self.fit_xgb(cfg)
            if best_mae is None or rec["valid_openaq_mae"] < best_mae:
                best_mae = rec["valid_openaq_mae"]
                best_lr = lr
        locked["learning_rate"] = best_lr
        locked["n_estimators"] = best_iter_cap
        locked["early_stopping_rounds"] = 150
        print(f"--> keep learning_rate={best_lr} (MAE={best_mae:.4f})", flush=True)
        return locked

    def tune_cat(self) -> Dict[str, Any]:
        print("=== CatBoost: target / loss / train regime ===", flush=True)
        base = {
            "target_mode": "residual",
            "loss_function": "Huber:delta=10",
            "train_regime": "openaq_strict_only",
            "learning_rate": 0.05,
            "iterations": 2500,
            "early_stopping_rounds": 80,
            "depth": 7,
            "l2_leaf_reg": 10.0,
            "min_data_in_leaf": 1,
            "random_strength": 1.5,
            "bagging_temperature": 0.8,
            "rsm": 0.75,
            "border_count": 254,
            "has_time": False,
            "boosting_type": "Plain",
        }
        for target_mode in ["residual", "direct"]:
            for loss in ["MAE", "Huber:delta=5", "Huber:delta=10", "Huber:delta=15", "Quantile:alpha=0.5"]:
                for regime in ["openaq_strict_only", "source_weighted"]:
                    cfg = deepcopy(base)
                    cfg.update(
                        {
                            "stage": "cat_ablation",
                            "target_mode": target_mode,
                            "loss_function": loss,
                            "train_regime": regime,
                        }
                    )
                    self.fit_cat(cfg)

        winner = self._best_in_stage("cat_ablation")
        locked = {
            "target_mode": winner["target_mode"],
            "loss_function": winner["loss_function"],
            "train_regime": winner["train_regime"],
            "learning_rate": 0.05,
            "iterations": 2500,
            "early_stopping_rounds": 80,
            "depth": 7,
            "l2_leaf_reg": 10.0,
            "min_data_in_leaf": 1,
            "random_strength": 1.5,
            "bagging_temperature": 0.8,
            "rsm": 0.75,
            "border_count": 254,
            "max_ctr_complexity": 2,
            "has_time": False,
            "boosting_type": "Plain",
        }
        # Faster trees during coordinate search; final LR refine uses the full budget.
        locked["learning_rate"] = 0.07
        locked["iterations"] = 1600
        locked["early_stopping_rounds"] = 70
        stages = [
            ("cat_depth", "depth", [4, 5, 6, 7, 8, 9]),
            ("cat_l2", "l2_leaf_reg", [1.0, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0]),
            ("cat_leaf", "min_data_in_leaf", [1, 10, 20, 40, 60]),
            ("cat_rand", "random_strength", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]),
            ("cat_bag", "bagging_temperature", [0.0, 0.4, 0.8, 1.2, 2.0]),
            ("cat_rsm", "rsm", [0.55, 0.70, 0.75, 0.85, 1.00]),
            ("cat_border", "border_count", [64, 128, 254]),
            ("cat_ctr", "max_ctr_complexity", [1, 2, 4]),
            ("cat_time", "has_time", [False, True]),
        ]
        for stage, key, values in stages:
            print(f"=== CatBoost stage {stage} ===", flush=True)
            best_mae = None
            best_val = locked[key]
            for val in values:
                cfg = deepcopy(locked)
                cfg["stage"] = stage
                cfg[key] = val
                _, _, rec = self.fit_cat(cfg)
                mae = float(rec["valid_openaq_mae"])
                if best_mae is None or mae < best_mae:
                    best_mae = mae
                    best_val = val
            locked[key] = best_val
            print(f"--> keep {key}={best_val} (MAE={best_mae:.4f})", flush=True)

        print("=== CatBoost ordered boosting check ===", flush=True)
        cfg = deepcopy(locked)
        cfg.update({"stage": "cat_ordered", "boosting_type": "Ordered", "learning_rate": 0.045, "iterations": 1800})
        self.fit_cat(cfg)
        ordered = [r for r in self.trials if r["stage"] == "cat_ordered"][-1]
        plain_best = min(
            (r for r in self.trials if r["family"] == "catboost" and r["stage"] != "cat_ordered"),
            key=lambda r: r["valid_openaq_mae"],
        )
        if ordered["valid_openaq_mae"] < plain_best["valid_openaq_mae"]:
            locked["boosting_type"] = "Ordered"
            print("--> keep Ordered boosting", flush=True)
        else:
            locked["boosting_type"] = "Plain"
            print("--> keep Plain boosting", flush=True)

        print("=== CatBoost stage learning_rate refine ===", flush=True)
        best_mae = None
        best_lr = 0.035
        for lr in [0.02, 0.03, 0.035, 0.045, 0.05, 0.07]:
            cfg = deepcopy(locked)
            cfg.update(
                {
                    "stage": "cat_lr",
                    "learning_rate": lr,
                    "iterations": 5000,
                    "early_stopping_rounds": 150,
                }
            )
            _, _, rec = self.fit_cat(cfg)
            if best_mae is None or rec["valid_openaq_mae"] < best_mae:
                best_mae = rec["valid_openaq_mae"]
                best_lr = lr
        locked["learning_rate"] = best_lr
        locked["iterations"] = 5000
        locked["early_stopping_rounds"] = 150
        print(f"--> keep learning_rate={best_lr} (MAE={best_mae:.4f})", flush=True)
        return locked

    def predict_xgb(self, model: xgb.XGBRegressor, df: pd.DataFrame, target_mode: str) -> np.ndarray:
        return _decode(df, model.predict(_prep_xgb(df, self.features)), target_mode)

    def predict_cat(self, model: CatBoostRegressor, df: pd.DataFrame, target_mode: str) -> np.ndarray:
        X, cat_cols = _prep_cat(df, self.features)
        return _decode(df, model.predict(Pool(X, cat_features=cat_cols)), target_mode)

    def choose_blend(self, pred_x: np.ndarray, pred_c: np.ndarray) -> Tuple[float, pd.DataFrame]:
        rows = []
        best_w, best_mae = 0.5, None
        y = self.valid_df["target_next"].to_numpy(dtype=float)
        mask = get_eval_masks(self.valid_df)["openaq_strict"]
        b0 = regression_metrics(y[mask], self.valid_df.loc[mask, "pm25_now"].to_numpy())["mae"]
        for i in range(0, 101):
            w = i / 100.0
            pred = np.clip(w * pred_x + (1.0 - w) * pred_c, 0.0, None)
            m = regression_metrics(y[mask], pred[mask], b0_mae=b0)
            rows.append({"w_xgb": w, "w_cat": 1.0 - w, "valid_openaq_mae": m["mae"], "valid_openaq_rmse": m["rmse"]})
            if best_mae is None or m["mae"] < best_mae:
                best_mae = m["mae"]
                best_w = w
        table = pd.DataFrame(rows)
        table.to_csv(REPORT_DIR / "ensemble_weight_valid.csv", index=False)
        print(f"--> Ensemble V4 weight xgb={best_w:.2f} cat={1-best_w:.2f} valid MAE={best_mae:.4f}", flush=True)
        return best_w, table


def main() -> None:
    tuner = Tuner()
    print("Data:", json.dumps(_jsonable(tuner.info), ensure_ascii=False), flush=True)

    xgb_cfg = tuner.tune_xgb()
    cat_cfg = tuner.tune_cat()

    print("=== Refit locked XGBoost V4 / CatBoost V4 ===", flush=True)
    xgb_cfg = {**xgb_cfg, "stage": "xgb_locked"}
    cat_cfg = {**cat_cfg, "stage": "cat_locked"}
    xgb_model, xgb_valid, xgb_rec = tuner.fit_xgb(xgb_cfg)
    cat_model, cat_valid, cat_rec = tuner.fit_cat(cat_cfg)

    w_xgb, _ = tuner.choose_blend(xgb_valid, cat_valid)
    ens_valid = np.clip(w_xgb * xgb_valid + (1.0 - w_xgb) * cat_valid, 0.0, None)

    print("=== Score locked models on test once ===", flush=True)
    xgb_test = tuner.predict_xgb(xgb_model, tuner.test_df, xgb_cfg["target_mode"])
    cat_test = tuner.predict_cat(cat_model, tuner.test_df, cat_cfg["target_mode"])
    ens_test = np.clip(w_xgb * xgb_test + (1.0 - w_xgb) * cat_test, 0.0, None)
    b0_test = tuner.test_df["pm25_now"].to_numpy(dtype=float)

    xgb_model.save_model(str(MODEL_DIR / "xgb_v4.json"))
    cat_model.save_model(str(MODEL_DIR / "cat_v4.cbm"))

    preds_valid = pd.DataFrame(
        {
            "hour": tuner.valid_df["hour"],
            "location_id": tuner.valid_df["location_id"],
            "XGBoost_V4": xgb_valid,
            "CatBoost_V4": cat_valid,
            "Ensemble_V4": ens_valid,
        }
    )
    preds_test = pd.DataFrame(
        {
            "hour": tuner.test_df["hour"],
            "location_id": tuner.test_df["location_id"],
            "XGBoost_V4": xgb_test,
            "CatBoost_V4": cat_test,
            "Ensemble_V4": ens_test,
            "B0": b0_test,
        }
    )
    preds_valid.to_parquet(REPORT_DIR / "preds_valid.parquet", index=False)
    preds_test.to_parquet(REPORT_DIR / "preds_test.parquet", index=False)

    eval_rows = []
    for name, pv, pt, note in [
        ("B0_Persistence", tuner.valid_df["pm25_now"].to_numpy(), b0_test, "persistence"),
        ("XGBoost_V4", xgb_valid, xgb_test, f"{xgb_cfg['target_mode']}|{xgb_cfg['objective']}|{xgb_cfg['train_regime']}|iter={xgb_rec['best_iteration']}"),
        ("CatBoost_V4", cat_valid, cat_test, f"{cat_cfg['target_mode']}|{cat_cfg['loss_function']}|{cat_cfg['train_regime']}|iter={cat_rec['best_iteration']}"),
        ("Ensemble_V4", ens_valid, ens_test, f"{w_xgb:.2f}*XGB_V4 + {1-w_xgb:.2f}*Cat_V4"),
    ]:
        eval_rows.append(evaluate_predictions(tuner.valid_df, pv, name, "valid", note))
        eval_rows.append(evaluate_predictions(tuner.test_df, pt, name, "test", note))
    metrics = pd.concat(eval_rows, ignore_index=True)
    metrics.to_csv(REPORT_DIR / "metrics.csv", index=False)

    station_rows = []
    for name, pt in [("XGBoost_V4", xgb_test), ("CatBoost_V4", cat_test), ("Ensemble_V4", ens_test), ("B0_Persistence", b0_test)]:
        station_rows.append(evaluate_by_station(tuner.test_df, pt, name, "openaq_strict"))
    pd.concat(station_rows, ignore_index=True).to_csv(REPORT_DIR / "metrics_by_station.csv", index=False)

    summary = {
        "protocol": {
            "feature_set": "V3",
            "n_features": len(tuner.features),
            "selection_metric": "valid_mae_openaq_strict",
            "test_scored_once": True,
            "split_cuts": tuner.info["time_ranges"],
            "openaq_strict_rows": tuner.info["openaq_strict_rows"],
        },
        "xgboost_v4": {
            "config": xgb_cfg,
            "best_iteration": xgb_rec["best_iteration"],
            "valid_openaq_mae": xgb_rec["valid_openaq_mae"],
        },
        "catboost_v4": {
            "config": cat_cfg,
            "best_iteration": cat_rec["best_iteration"],
            "valid_openaq_mae": cat_rec["valid_openaq_mae"],
        },
        "ensemble_v4": {"w_xgb": w_xgb, "w_cat": 1.0 - w_xgb},
        "station_ids": STATION_IDS,
        "reference": REFERENCE,
    }
    test_view = metrics[(metrics["split"] == "test") & (metrics["subset"] == "openaq_strict")]
    summary["test_openaq_strict"] = test_view[["model", "n", "mae", "rmse", "skill_vs_b0"]].to_dict(orient="records")
    with open(REPORT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(summary), f, indent=2, ensure_ascii=False)

    print("\n=== LOCKED TEST openaq_strict ===", flush=True)
    print(test_view[["model", "n", "mae", "rmse", "skill_vs_b0"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
