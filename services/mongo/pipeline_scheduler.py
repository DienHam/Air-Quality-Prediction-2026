"""Combined scheduler: crawl observations, then write live predictions to MongoDB.

Default cycle (every CRAWL_INTERVAL_MINUTES):
1. crawl weather + CAMS (+ OpenWeather if keyed) into observations_hourly
2. generate t+1 predictions (b0/b1 by default) into predictions_hourly
3. refresh city_latest viz snapshot
"""

from __future__ import annotations

import argparse
import json

from apscheduler.schedulers.blocking import BlockingScheduler

from .config import CRAWL_INTERVAL_MINUTES, PREDICT_HEAVY, PREDICT_MODELS
from .crawl_scheduler import run_once as run_crawl_once
from .predict_live import run_predict_once


def run_cycle() -> dict:
    crawl = run_crawl_once()
    predict = run_predict_once(models=PREDICT_MODELS, heavy=PREDICT_HEAVY)
    out = {
        "status": "ok" if crawl.get("status") == "ok" and predict.get("status") == "ok" else "partial",
        "crawl": crawl,
        "predict": predict,
    }
    print(json.dumps({"pipeline": out["status"]}, ensure_ascii=False), flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Run one crawl+predict cycle then exit")
    parser.add_argument(
        "--interval-minutes",
        type=int,
        default=CRAWL_INTERVAL_MINUTES,
        help="Scheduler interval (default from CRAWL_INTERVAL_MINUTES)",
    )
    args = parser.parse_args()

    if args.once:
        run_cycle()
        return

    scheduler = BlockingScheduler()
    scheduler.add_job(run_cycle, "interval", minutes=args.interval_minutes, id="hanoi_aq_pipeline")
    print(
        json.dumps(
            {
                "scheduler": "started",
                "interval_minutes": args.interval_minutes,
                "predict_models": PREDICT_MODELS,
                "predict_heavy": PREDICT_HEAVY,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    run_cycle()
    scheduler.start()


if __name__ == "__main__":
    main()
