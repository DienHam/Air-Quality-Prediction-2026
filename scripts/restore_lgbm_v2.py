"""Restore locked LightGBM V2 weights when models/lgbm_v2.txt is missing.

The original booster was never committed (models/*.txt is gitignored). This
script refits the locked LightGBM_V2 recipe from reports on the local split
and writes models/lgbm_v2.txt plus models/lgbm_meta.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import get_feature_sets, load_and_prepare_data
from eval_utils import get_eval_masks

MODEL_PATH = ROOT / "models" / "lgbm_v2.txt"
META_PATH = ROOT / "models" / "lgbm_meta.json"
REMOTE_META = "origin/feature/v1-linear-v2-lightgbm:reports/v1_v2_lgbm/lgbm_meta.json"


def _locked_meta() -> dict:
    import subprocess

    raw = subprocess.check_output(["git", "show", REMOTE_META], cwd=ROOT)
    return json.loads(raw.decode("utf-8"))


def main() -> None:
    if MODEL_PATH.exists() and META_PATH.exists():
        print(json.dumps({"status": "already_present", "model": str(MODEL_PATH)}))
        return

    meta = _locked_meta()
    locked = meta["LightGBM_V2"]
    train_df, valid_df, _, _ = load_and_prepare_data()
    features = get_feature_sets()["V2"]
    if features != locked["features"]:
        raise SystemExit("Local V2 feature list does not match locked LightGBM_V2 metadata.")

    cats = locked["station_categories"]
    tr_mask = get_eval_masks(train_df)["openaq_strict"]
    va_mask = get_eval_masks(valid_df)["openaq_strict"]
    tr = train_df.loc[tr_mask].reset_index(drop=True)
    X_tr = tr[features].copy()
    X_tr["station_name"] = pd.Categorical(X_tr["station_name"], categories=cats)
    y_tr = (tr["target_next"] - tr["pm25_now"]).to_numpy(dtype=float)

    X_va = valid_df.loc[va_mask, features].copy()
    X_va["station_name"] = pd.Categorical(X_va["station_name"], categories=cats)
    y_va = (valid_df.loc[va_mask, "target_next"] - valid_df.loc[va_mask, "pm25_now"]).to_numpy(dtype=float)

    params = dict(locked["params"])
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="l1",
        callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_PATH))
    locked = dict(locked)
    locked["model_path"] = "models/lgbm_v2.txt"
    locked["best_iteration"] = int(getattr(model, "best_iteration_", None) or locked.get("best_iteration") or 0)
    locked["restored_locally"] = True
    META_PATH.write_text(json.dumps({"LightGBM_V1": meta.get("LightGBM_V1"), "LightGBM_V2": locked}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "restored", "model": str(MODEL_PATH), "best_iteration": locked["best_iteration"]}))


if __name__ == "__main__":
    main()
