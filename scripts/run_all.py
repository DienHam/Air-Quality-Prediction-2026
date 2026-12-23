"""
Master script to run the complete leakage-free ML pipeline end-to-end on splits_v2:
  1. Verify data integrity & 1-hour timestamp grid alignment (common_data.py)
  2. Train & evaluate baselines + V1 Ridge (train_baselines.py)
  3. Run controlled OFAT design & hyperparameter tuning for XGBoost (train_xgboost.py)
  4. Run controlled OFAT design & hyperparameter tuning for CatBoost (train_catboost.py)
  5. Compute principled ensemble weights, head-to-head benchmark, edge cases, SHAP & 9 plots (eval_report.py)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "common_data.py",
    "train_baselines.py",
    "train_xgboost.py",
    "train_catboost.py",
    "eval_report.py",
]


def main() -> None:
    for script in SCRIPTS:
        print(f"\n{'=' * 72}\nRUNNING: {script}\n{'=' * 72}", flush=True)
        subprocess.run([sys.executable, str(SCRIPT_DIR / script)], check=True)
    print("\nALL PIPELINE STEPS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
