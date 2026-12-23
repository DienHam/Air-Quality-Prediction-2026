"""
Standalone inference & verification script for trained XGBoost / CatBoost models.
Loads already-trained model weights from models/ WITHOUT retraining.

Examples:
    python scripts/predict_models.py --model all --split test
    python scripts/predict_models.py --model ensemble_v3 --split valid
    python scripts/predict_models.py --model ensemble_v3 --split test --out-csv preds_v3_test.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_data import (
    DEFAULT_DATA_DIR,
    PROJECT_ROOT,
    TRAINED_STATION_NAMES,
    load_and_prepare_data,
)
from eval_utils import get_eval_masks, regression_metrics

TRAINED_CAT_DTYPE = pd.CategoricalDtype(categories=TRAINED_STATION_NAMES, ordered=False)

REPORTS_DIR = PROJECT_ROOT / "reports" / "models"
XGB_META_PATH = REPORTS_DIR / "xgb_meta.json"
CAT_META_PATH = REPORTS_DIR / "cat_meta.json"
EXP_META_PATH = REPORTS_DIR / "experiment_metadata.json"

MODEL_CHOICES = [
    "all",
    "xgb_v1",
    "xgb_v2",
    "xgb_v3",
    "cat_v1",
    "cat_v2",
    "cat_v3",
    "ensemble_v2",
    "ensemble_v3",
]

CLI_TO_META_KEY = {
    "xgb_v1": "XGBoost_V1",
    "xgb_v2": "XGBoost_V2",
    "xgb_v3": "XGBoost_V3",
    "cat_v1": "CatBoost_V1",
    "cat_v2": "CatBoost_V2",
    "cat_v3": "CatBoost_V3",
}

ENSEMBLE_COMPONENTS = {
    "ensemble_v2": ("V2", "xgb_v2", "cat_v2", "Ensemble_V2"),
    "ensemble_v3": ("V3", "xgb_v3", "cat_v3", "Ensemble_V3"),
}

ALL_ORDER = [
    "xgb_v1",
    "cat_v1",
    "xgb_v2",
    "cat_v2",
    "ensemble_v2",
    "xgb_v3",
    "cat_v3",
    "ensemble_v3",
]


def _resolve_model_path(raw_path: str) -> Path:
    """Resolve metadata model_path cross-platform (Windows & POSIX separators)."""
    rel = Path(raw_path.replace("\\", "/"))
    return rel if rel.is_absolute() else PROJECT_ROOT / rel


def _load_json(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"Metadata file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _prep_xgb_input(df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
    out = df[features].copy()
    if "station_name" in out.columns:
        s = out["station_name"].astype("string")
        out["station_name"] = s.where(s.isin(TRAINED_STATION_NAMES)).astype(TRAINED_CAT_DTYPE)
    return out


def _prep_cat_input(df: pd.DataFrame, features: List[str], cat_cols: List[str]) -> Pool:
    out = df[features].copy()
    if "station_name" in out.columns:
        out["station_name"] = out["station_name"].astype(str)
    if "hour_of_day" in out.columns:
        out["hour_of_day"] = out["hour_of_day"].astype(int)
    resolved_cat_cols = [c for c in cat_cols if c in out.columns]
    return Pool(out, cat_features=resolved_cat_cols)


def _reconstruct_prediction(df: pd.DataFrame, raw_pred: np.ndarray, target_mode: str) -> np.ndarray:
    if target_mode == "residual":
        pred = df["pm25_now"].to_numpy(dtype=float) + raw_pred
    else:
        pred = raw_pred
    return np.clip(pred, 0.0, None)


def _predict_xgb(df: pd.DataFrame, meta: Dict, strict: bool) -> np.ndarray | None:
    model_path = _resolve_model_path(meta["model_path"])
    if not model_path.exists():
        msg = f"Missing XGBoost weight file: {model_path}"
        if strict:
            raise FileNotFoundError(msg)
        print(f"[WARN] Skipping {meta.get('model_path')}: {msg}", file=sys.stderr)
        return None
    model = xgb.XGBRegressor()
    model.load_model(str(model_path))
    X = _prep_xgb_input(df, meta["features"])
    raw_pred = model.predict(X)
    return _reconstruct_prediction(df, raw_pred, meta.get("target_mode", "residual"))


def _predict_cat(df: pd.DataFrame, meta: Dict, strict: bool) -> np.ndarray | None:
    model_path = _resolve_model_path(meta["model_path"])
    if not model_path.exists():
        msg = f"Missing CatBoost weight file: {model_path}"
        if strict:
            raise FileNotFoundError(msg)
        print(f"[WARN] Skipping {meta.get('model_path')}: {msg}", file=sys.stderr)
        return None
    model = CatBoostRegressor()
    model.load_model(str(model_path))
    pool = _prep_cat_input(df, meta["features"], meta.get("cat_features", []))
    raw_pred = model.predict(pool)
    return _reconstruct_prediction(df, raw_pred, meta.get("target_mode", "residual"))


def _print_subset_table(
    subset_name: str,
    y_true: np.ndarray,
    y_b0: np.ndarray,
    preds: Dict[str, np.ndarray],
    highlight_best: bool = True,
) -> None:
    n = int(len(y_true))
    b0_m = regression_metrics(y_true, y_b0)
    b0_mae = b0_m["mae"]

    rows = [
        {
            "display_name": "B0_Persistence",
            "mae": b0_m["mae"],
            "rmse": b0_m["rmse"],
            "r2": b0_m["r2"],
            "skill_pct": 0.0,
        }
    ]
    for name, pred in preds.items():
        m = regression_metrics(y_true, pred, b0_mae=b0_mae)
        rows.append(
            {
                "display_name": name,
                "mae": m["mae"],
                "rmse": m["rmse"],
                "r2": m["r2"],
                "skill_pct": m["skill_vs_b0"] * 100.0,
            }
        )

    best_name = None
    if highlight_best and len(preds) > 0:
        if "Ensemble_V3" in preds:
            best_name = "Ensemble_V3"
        else:
            best_name = min(preds.keys(), key=lambda k: regression_metrics(y_true, preds[k])["mae"])

    print(f"\n=== Subset: {subset_name} (n = {n:,}) ===")
    header = f"{'Model':<22} {'MAE':>10} {'RMSE':>10} {'R2':>10} {'Skill_vs_B0 (%)':>16}  {'Note'}"
    print(header)
    print("-" * len(header))
    for r in rows:
        note = ""
        if best_name is not None and r["display_name"] == best_name:
            note = "[BEST]"
        print(
            f"{r['display_name']:<22} "
            f"{r['mae']:>10.4f} "
            f"{r['rmse']:>10.4f} "
            f"{r['r2']:>10.4f} "
            f"{r['skill_pct']:>+15.2f}%  "
            f"{note}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference and verify metrics using saved XGBoost/CatBoost weights in models/."
    )
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="all",
        help="Model to run (default: all).",
    )
    parser.add_argument(
        "--split",
        choices=["test", "valid"],
        default="test",
        help="Evaluation split (default: test).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Path to splits_v2 directory (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Optional CSV path to export predictions alongside metadata columns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    xgb_meta = _load_json(XGB_META_PATH)
    cat_meta = _load_json(CAT_META_PATH)
    exp_meta = _load_json(EXP_META_PATH)
    ens_meta = exp_meta["ensemble_analysis"]

    _, valid_df, test_df, _ = load_and_prepare_data(data_dir=args.data_dir)
    df = test_df if args.split == "test" else valid_df
    masks = get_eval_masks(df)

    strict_mode = args.model != "all"
    requested = ALL_ORDER if args.model == "all" else [args.model]

    # Cache base model predictions so ensemble components are loaded only once.
    base_cache: Dict[str, np.ndarray | None] = {}

    def get_base_pred(cli_key: str, required_strict: bool) -> np.ndarray | None:
        if cli_key in base_cache:
            return base_cache[cli_key]
        meta_key = CLI_TO_META_KEY[cli_key]
        if cli_key.startswith("xgb_"):
            pred = _predict_xgb(df, xgb_meta[meta_key], strict=required_strict)
        else:
            pred = _predict_cat(df, cat_meta[meta_key], strict=required_strict)
        base_cache[cli_key] = pred
        return pred

    preds: Dict[str, np.ndarray] = {}
    for key in requested:
        if key in CLI_TO_META_KEY:
            pred = get_base_pred(key, required_strict=strict_mode)
            if pred is not None:
                preds[CLI_TO_META_KEY[key]] = pred
        elif key in ENSEMBLE_COMPONENTS:
            ver, x_key, c_key, display_name = ENSEMBLE_COMPONENTS[key]
            w_xgb = float(ens_meta[ver]["w_l1_optimal"])
            w_cat = 1.0 - w_xgb
            p_xgb = get_base_pred(x_key, required_strict=strict_mode)
            p_cat = get_base_pred(c_key, required_strict=strict_mode)
            if p_xgb is not None and p_cat is not None:
                preds[display_name] = w_xgb * p_xgb + w_cat * p_cat
            elif strict_mode:
                raise FileNotFoundError(
                    f"Cannot build {display_name}: missing base model weight(s) for {x_key}/{c_key}."
                )

    if not preds:
        raise FileNotFoundError("No model weight files were found in models/ to run inference.")

    w_v2 = float(ens_meta["V2"]["w_l1_optimal"])
    w_v3 = float(ens_meta["V3"]["w_l1_optimal"])
    print(f"Split: {args.split} | Data dir: {args.data_dir}")
    print(f"Ensemble weights (L1-optimal on valid openaq_main3): V2 w_XGB={w_v2:.4f} | V3 w_XGB={w_v3:.4f}")

    y_all = df["target_next"].to_numpy(dtype=float)
    b0_all = df["pm25_now"].to_numpy(dtype=float)

    for subset_name in ["openaq_strict", "openaq_main3", "openaq_unseen"]:
        m = masks[subset_name]
        sub_preds = {name: arr[m] for name, arr in preds.items()}
        _print_subset_table(subset_name, y_all[m], b0_all[m], sub_preds)

    if args.out_csv is not None:
        base_cols = [
            "hour",
            "location_id",
            "station_name",
            "pm25_source",
            "next_source",
            "pm25_now",
            "target_next",
        ]
        out_df = df[[c for c in base_cols if c in df.columns]].copy()
        for name, arr in preds.items():
            out_df[f"pred_{name}"] = arr
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(args.out_csv, index=False)
        print(f"\nSaved predictions ({len(out_df):,} rows) to: {args.out_csv}")


if __name__ == "__main__":
    main()
