"""Start API (+ optional pipeline) with automatic downtime catch-up."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.mongo.catchup import inspect_gap, run_catchup  # noqa: E402
from services.mongo.config import PREDICT_HEAVY, PREDICT_MODELS  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-catchup", action="store_true")
    parser.add_argument("--with-pipeline", action="store_true", help="Also start hourly crawl+predict loop")
    parser.add_argument("--api-port", type=int, default=8000)
    args = parser.parse_args()

    if not args.skip_catchup:
        gap = inspect_gap(PREDICT_MODELS)
        print({"catchup_inspect": {k: gap[k] for k in ("needed", "gap_hours", "lookback_hours", "latest_observation")}})
        if gap.get("needed"):
            run_catchup(models=PREDICT_MODELS, heavy=PREDICT_HEAVY, force=True)

    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "services.api.main:app", "--host", "127.0.0.1", "--port", str(args.api_port)],
        cwd=str(ROOT),
    )
    pipeline = None
    if args.with_pipeline:
        pipeline = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "services.mongo.pipeline_scheduler",
                "--interval-minutes",
                "60",
                "--lookback-hours",
                "24",
                "--heavy",
            ],
            cwd=str(ROOT),
        )

    try:
        while True:
            code = api.poll()
            if code is not None:
                raise SystemExit(code)
            if pipeline is not None and pipeline.poll() is not None:
                raise SystemExit(pipeline.returncode)
            time.sleep(2)
    except KeyboardInterrupt:
        api.terminate()
        if pipeline is not None:
            pipeline.terminate()


if __name__ == "__main__":
    main()
