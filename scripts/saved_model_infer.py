"""Load saved XGBoost / CatBoost / LightGBM weights and score featured rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

ROOT = Path(__file__).resolve().parents[1]
XGB_META_PATH = ROOT / "reports" / "models" / "xgb_meta.json"
CAT_META_PATH = ROOT / "reports" / "models" / "cat_meta.json"
EXP_META_PATH = ROOT / "reports" / "models" / "experiment_metadata.json"
LGBM_META_PATH = ROOT / "models" / "lgbm_meta.json"
LGBM_MODEL_PATH = ROOT / "models" / "lgbm_v2.txt"
V4_XGB_PATH = ROOT / "models" / "ensemble_v4" / "xgb_v4.json"
V4_CAT_PATH = ROOT / "models" / "ensemble_v4" / "cat_v4.cbm"
V4_SUMMARY_PATH = ROOT / "reports" / "ensemble_v4" / "summary.json"

TRAINED_STATION_NAMES = ["DHBK", "Nhan Chinh", "OceanPark"]
TRAINED_CAT = pd.CategoricalDtype(categories=TRAINED_STATION_NAMES, ordered=False)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_model_path(raw_path: str) -> Path:
    rel = Path(str(raw_path).replace("\\", "/"))
    return rel if rel.is_absolute() else ROOT / rel


def reconstruct(df: pd.DataFrame, raw_pred: np.ndarray, target_mode: str) -> np.ndarray:
    pred = df["pm25_now"].to_numpy(dtype=float) + raw_pred if target_mode == "residual" else raw_pred
    return np.clip(pred, 0.0, None)


def predict_xgb(df: pd.DataFrame, meta: dict, trained_stations: list[str] | None = None) -> np.ndarray:
    model_path = _resolve_model_path(meta["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Missing XGBoost weight file: {model_path}")
    model = xgb.XGBRegressor()
    model.load_model(str(model_path))
    features = meta["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Missing XGBoost features: {missing}")
    X = df[features].copy()
    stations = trained_stations or meta.get("trained_stations") or TRAINED_STATION_NAMES
    if "station_name" in X.columns:
        cat = pd.CategoricalDtype(categories=stations, ordered=False)
        s = X["station_name"].astype("string")
        X["station_name"] = s.where(s.isin(stations)).astype(cat)
    raw = model.predict(X)
    return reconstruct(df, raw, meta.get("target_mode", "residual"))


def predict_cat(df: pd.DataFrame, meta: dict) -> np.ndarray:
    model_path = _resolve_model_path(meta["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Missing CatBoost weight file: {model_path}")
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    features = meta["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Missing CatBoost features: {missing}")
    X = df[features].copy()
    if "station_name" in X.columns:
        X["station_name"] = X["station_name"].astype(str)
    if "hour_of_day" in X.columns:
        X["hour_of_day"] = X["hour_of_day"].astype(int)
    cat_cols = [c for c in meta.get("cat_features", []) if c in X.columns]
    raw = model.predict(Pool(X, cat_features=cat_cols))
    return reconstruct(df, raw, meta.get("target_mode", "residual"))


def predict_lgbm(df: pd.DataFrame, meta: dict, model_path: Path = LGBM_MODEL_PATH) -> np.ndarray:
    import lightgbm as lgb

    if not model_path.exists():
        raise FileNotFoundError(f"Missing LightGBM weight file: {model_path}")
    booster = lgb.Booster(model_file=str(model_path))
    features = meta["features"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise KeyError(f"Missing LightGBM features: {missing}")
    X = df[features].copy()
    cats = meta.get("station_categories") or sorted(df["station_name"].dropna().unique().tolist())
    if "station_name" in X.columns:
        X["station_name"] = pd.Categorical(X["station_name"], categories=cats)
    raw = booster.predict(X)
    return reconstruct(df, np.asarray(raw, dtype=float), meta.get("target_mode", "residual"))


def official_v3_bundle() -> dict:
    xgb_meta = _load_json(XGB_META_PATH)
    cat_meta = _load_json(CAT_META_PATH)
    exp_meta = _load_json(EXP_META_PATH)
    return {
        "xgb": xgb_meta,
        "cat": cat_meta,
        "w_v2": float(exp_meta["ensemble_analysis"]["V2"]["w_l1_optimal"]),
        "w_v3": float(exp_meta["ensemble_analysis"]["V3"]["w_l1_optimal"]),
    }


def predict_official_trees(df: pd.DataFrame) -> dict[str, np.ndarray]:
    bundle = official_v3_bundle()
    preds = {
        "xgboost_v1": predict_xgb(df, bundle["xgb"]["XGBoost_V1"]),
        "catboost_v1": predict_cat(df, bundle["cat"]["CatBoost_V1"]),
        "xgboost_v2": predict_xgb(df, bundle["xgb"]["XGBoost_V2"]),
        "catboost_v2": predict_cat(df, bundle["cat"]["CatBoost_V2"]),
        "xgboost_v3": predict_xgb(df, bundle["xgb"]["XGBoost_V3"]),
        "catboost_v3": predict_cat(df, bundle["cat"]["CatBoost_V3"]),
    }
    preds["ensemble_v2"] = bundle["w_v2"] * preds["xgboost_v2"] + (1.0 - bundle["w_v2"]) * preds["catboost_v2"]
    preds["ensemble_v3"] = bundle["w_v3"] * preds["xgboost_v3"] + (1.0 - bundle["w_v3"]) * preds["catboost_v3"]
    return preds


def predict_v4_trees(df: pd.DataFrame, features: list[str]) -> dict[str, np.ndarray]:
    if not V4_XGB_PATH.exists() or not V4_CAT_PATH.exists():
        raise FileNotFoundError("Missing Ensemble V4 weight files")
    summary = _load_json(V4_SUMMARY_PATH) if V4_SUMMARY_PATH.exists() else {}
    w_xgb = float(summary.get("ensemble_v4", {}).get("w_xgb", 0.21))
    xgb_meta = {
        "model_path": str(V4_XGB_PATH),
        "features": features,
        "target_mode": "residual",
        "trained_stations": sorted(df["station_name"].dropna().unique().tolist()),
    }
    cat_meta = {
        "model_path": str(V4_CAT_PATH),
        "features": features,
        "target_mode": "residual",
        "cat_features": ["station_name", "hour_of_day"],
    }
    pred_xgb = predict_xgb(df, xgb_meta, trained_stations=xgb_meta["trained_stations"])
    pred_cat = predict_cat(df, cat_meta)
    return {
        "xgboost_v4": pred_xgb,
        "catboost_v4": pred_cat,
        "ensemble_v4": w_xgb * pred_xgb + (1.0 - w_xgb) * pred_cat,
    }


def load_lgbm_meta() -> dict:
    payload = _load_json(LGBM_META_PATH)
    return payload["LightGBM_V2"] if "LightGBM_V2" in payload else payload
