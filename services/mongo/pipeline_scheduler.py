"""Combined scheduler: crawl observations, then write live predictions to MongoDB.

Default cycle (every CRAWL_INTERVAL_MINUTES = 60):
1. crawl weather + CAMS (+ OpenWeather if keyed) into observations_hourly
2. generate t+1 predictions for PREDICT_MODELS into predictions_hourly
3. refresh city_latest viz snapshot for the web dashboard
"""

from __future__ import annotations

import argparse
import json

from apscheduler.schedulers.blocking import BlockingScheduler

from .catchup import inspect_gap, run_catchup
from .config import CRAWL_INTERVAL_MINUTES, CRAWL_LOOKBACK_HOURS, PREDICT_HEAVY, PREDICT_MODELS
from .crawl_scheduler import run_once as run_crawl_once
from .predict_live import run_predict_once


def run_cycle(lookback_hours: int | None = None, models: list[str] | None = None, heavy: bool | None = None) -> dict:
    crawl = run_crawl_once(lookback_hours=lookback_hours)
    predict = run_predict_once(
        models=models or PREDICT_MODELS,
        lookback_hours=lookback_hours or max(CRAWL_LOOKBACK_HOURS, 24),
        heavy=PREDICT_HEAVY if heavy is None else heavy,
    )
    out = {
        "status": "ok" if crawl.get("status") == "ok" and predict.get("status") in {"ok", "partial"} else "partial",
        "crawl": crawl,
        "predict": predict,
    }
    print(json.dumps({"pipeline": out["status"]}, ensure_ascii=False), flush=True)
    return out


def run_startup_catchup(models: list[str] | None = None, heavy: bool | None = None) -> dict:
    """If the stack was down, backfill the missed window before the hourly loop."""
    gap = inspect_gap(models)
    if gap.get("needed"):
        return run_catchup(
            models=models or PREDICT_MODELS,
            lookback_hours=gap.get("lookback_hours"),
            heavy=PREDICT_HEAVY if heavy is None else heavy,
            force=True,
        )
    print(json.dumps({"catchup": "skipped", "gap_hours": gap.get("gap_hours")}, ensure_ascii=False), flush=True)
    return {"status": "skipped", **gap}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Run one crawl+predict cycle then exit")
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=CRAWL_INTERVAL_MINUTES,
        help="Scheduler interval (default 60)",
    )
    parser.add_argument("--lookback-hours", type=int, default=None, help="Crawl/predict lookback window")
    parser.add_argument("--models", default=",".join(PREDICT_MODELS), help="Comma-separated model ids")
    parser.add_argument("--heavy", action="store_true", help="Force foundation model inference")
    parser.add_argument("--no-heavy", action="store_true", help="Disable foundation model inference")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    heavy = True if args.heavy else (False if args.no_heavy else None)

    if args.once:
        run_cycle(lookback_hours=args.lookback_hours, models=models, heavy=heavy)
        return

    scheduler = BlockingScheduler()
    scheduler.add_job(
        lambda: run_cycle(lookback_hours=args.lookback_hours, models=models, heavy=heavy),
        "interval",
        minutes=args.interval_minutes,
        id="hanoi_aq_pipeline",
    )
    print(
        json.dumps(
            {
                "scheduler": "started",
                "interval_minutes": args.interval_minutes,
                "lookback_hours": args.lookback_hours or CRAWL_LOOKBACK_HOURS,
                "predict_models": models,
                "predict_heavy": PREDICT_HEAVY if heavy is None else heavy,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    # After downtime: catch up first, then enter the regular hourly loop.
    run_startup_catchup(models=models, heavy=heavy)
    if args.lookback_hours is not None:
        run_cycle(lookback_hours=args.lookback_hours, models=models, heavy=heavy)
    scheduler.start()


if __name__ == "__main__":
    main()
