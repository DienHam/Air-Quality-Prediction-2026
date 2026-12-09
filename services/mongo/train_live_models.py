"""Train compact live models from splits_v2 for hourly serving.

Ports the V1 feature recipe from feature/v1-linear-v2-lightgbm (no binary
weights in git) so the web pipeline can score t+1 up to "now".
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import ROOT
from .store_predictions import upsert_model

SPLITS = ROOT / "data" / "interim" / "splits_v2"
MODELS_DIR = ROOT / "models"
FEATURES = ["pm25_now", "pm25_lag1", "pm25_lag24", "wind_speed_10m"]


def _load_split(name: str) -> pd.DataFrame:
    path = SPLITS / f"{name}.parquet"
    if not path.exists():
        raise SystemExit(f"missing {path}")
    frame = pd.read_parquet(path)
    frame["hour"] = pd.to_datetime(frame["hour"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
    return frame.sort_values(["location_id", "hour"]).reset_index(drop=True)


def _openaq_strict(frame: pd.DataFrame) -> pd.Series:
    next_source = frame["pm25_next_source"] if "pm25_next_source" in frame.columns else "openaq"
    return (
        (frame["pm25_source"] == "openaq")
        & (next_source == "openaq")
        & frame["pm25_train"].notna()
        & (frame["pm25_train"] >= 0)
        & frame["pm25_next"].notna()
        & (frame["pm25_next"] >= 0)
    )


def _engineer(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["pm25_now"] = pd.to_numeric(out["pm25_train"], errors="coerce")
    out["pm25_lag1"] = out.groupby("location_id")["pm25_now"].shift(1)
    out["pm25_lag24"] = out.groupby("location_id")["pm25_now"].shift(24)
    out["wind_speed_10m"] = pd.to_numeric(out.get("wind_speed_10m"), errors="coerce")
    out["residual"] = pd.to_numeric(out["pm25_next"], errors="coerce") - out["pm25_now"]
    return out


def train_all() -> dict:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    train = _engineer(_load_split("train"))
    valid = _engineer(_load_split("valid"))
    tr = train.loc[_openaq_strict(train)].dropna(subset=FEATURES + ["residual"]).reset_index(drop=True)
    va = valid.loc[_openaq_strict(valid)].dropna(subset=FEATURES + ["residual"]).reset_index(drop=True)

    X_tr, y_tr = tr[FEATURES], tr["residual"].to_numpy(float)
    X_va, y_va = va[FEATURES], va["residual"].to_numpy(float)
    b0_va = va["pm25_now"].to_numpy(float)
    y_true = va["pm25_next"].to_numpy(float)

    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=0.01, random_state=42)),
        ]
    )
    ridge.fit(X_tr, y_tr)
    ridge_path = MODELS_DIR / "ridge_v1_live.joblib"
    joblib.dump({"pipeline": ridge, "features": FEATURES, "target_mode": "residual"}, ridge_path)

    lgbm = lgb.LGBMRegressor(
        n_estimators=800,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=5.0,
        objective="regression_l1",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    lgbm_path = MODELS_DIR / "lgbm_v1_live.txt"
    lgbm.booster_.save_model(str(lgbm_path))

    def _metrics(pred_resid: np.ndarray) -> dict:
        y_hat = b0_va + pred_resid
        mae = float(np.mean(np.abs(y_true - y_hat)))
        rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
        mae_b0 = float(np.mean(np.abs(y_true - b0_va)))
        return {
            "mae": mae,
            "rmse": rmse,
            "skill_vs_b0": float(1.0 - mae / mae_b0) if mae_b0 else None,
            "n": int(len(y_true)),
            "split": "valid_openaq_strict",
        }

    ridge_pred = ridge.predict(X_va)
    lgbm_pred = lgbm.predict(X_va)
    now = datetime.now(timezone.utc)
    specs = [
        {
            "model_id": "ridge_v1",
            "display_name": "Ridge V1 (live)",
            "family": "tree",
            "path": str(ridge_path),
            "metrics": _metrics(ridge_pred),
            "notes": "ported from feature/v1-linear-v2-lightgbm V1 recipe",
        },
        {
            "model_id": "lightgbm_v1",
            "display_name": "LightGBM V1 (live)",
            "family": "tree",
            "path": str(lgbm_path),
            "metrics": _metrics(lgbm_pred),
            "notes": "ported from feature/v1-linear-v2-lightgbm V1 recipe; retrained on splits_v2",
        },
        {
            "model_id": "lightgbm_v2",
            "display_name": "LightGBM V2",
            "family": "tree",
            "path": None,
            "metrics": {
                "mae": 6.1246,
                "rmse": 8.8713,
                "skill_vs_b0": 0.2223,
                "n": 4424,
                "split": "test_openaq_strict_report",
            },
            "notes": "metrics from feature/v1-linear-v2-lightgbm report; weights not in git",
            "is_active": False,
        },
        {
            "model_id": "ensemble_v3",
            "display_name": "Ensemble V3 (XGB+Cat)",
            "family": "tree",
            "path": None,
            "metrics": {
                "mae": 5.9608,
                "rmse": 8.5842,
                "skill_vs_b0": 0.2430,
                "n": 4424,
                "split": "test_openaq_strict_report",
            },
            "notes": "metrics from xgboost_catboost report; weights not in git",
            "is_active": False,
        },
    ]
    for spec in specs:
        upsert_model(
            {
                "model_id": spec["model_id"],
                "display_name": spec["display_name"],
                "family": spec["family"],
                "is_active": spec.get("is_active", True),
                "artifact_path": spec["path"],
                "features": FEATURES,
                "target_mode": "residual",
                "created_at": now,
                "metrics": {
                    **spec["metrics"],
                    "test_openaq_strict": spec["metrics"],
                },
                "notes": spec["notes"],
            }
        )

    out = {
        "train_rows": int(len(tr)),
        "valid_rows": int(len(va)),
        "models": {s["model_id"]: {"path": s["path"], "metrics": s["metrics"]} for s in specs},
    }
    print(json.dumps(out, ensure_ascii=False))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    train_all()


if __name__ == "__main__":
    main()
