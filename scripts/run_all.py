"""
One-command runner to reproduce the entire Hanoi PM2.5 t+1 modeling pipeline:
  1. Data integrity check (common_data.py)
  2. Baselines & V1 Ridge (train_baselines.py)
  3. XGBoost ablation, tuning & locked evaluation (train_xgboost.py)
  4. CatBoost ablation, tuning & locked evaluation (train_catboost.py)
  5. Final test report, blending, error plots & TreeSHAP (eval_report.py)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "common_data.py",
    "train_baselines.py",
    "train_xgboost.py",
    "train_catboost.py",
    "eval_report.py",
]


def main() -> None:
    sdir = Path(__file__).resolve().parent
    for name in SCRIPTS:
        print(f"\n{'='*72}\n>>> RUNNING scripts/{name}\n{'='*72}", flush=True)
        subprocess.run([sys.executable, "-u", str(sdir / name)], check=True)
    print("\nPipeline completed successfully! See reports/models/KET_QUA_THU_NGHIEM.md")


if __name__ == "__main__":
    main()
