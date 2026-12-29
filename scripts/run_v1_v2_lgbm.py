"""
One-command runner to reproduce the Section 3.4 (V1 Linear/Ridge) & Section 3.5 (V2 LightGBM)
modeling and evaluation pipeline:
  1. Data integrity check (common_data.py)
  2. Baselines & V1 Linear/Ridge (train_v1_linear.py)
  3. LightGBM V1/V2 ablation, tuning & locked evaluation (train_v2_lightgbm.py)
  4. Final test report, plots & TreeSHAP (eval_v1_v2_lgbm.py)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "common_data.py",
    "train_v1_linear.py",
    "train_v2_lightgbm.py",
    "eval_v1_v2_lgbm.py",
]


def main() -> None:
    sdir = Path(__file__).resolve().parent
    for name in SCRIPTS:
        print(f"\n{'='*72}\n>>> RUNNING scripts/{name}\n{'='*72}", flush=True)
        subprocess.run([sys.executable, "-u", str(sdir / name)], check=True)
    print("\nPipeline completed successfully! See reports/v1_v2_lgbm/KET_QUA_V1_LINEAR_V2_LIGHTGBM.md")


if __name__ == "__main__":
    main()

