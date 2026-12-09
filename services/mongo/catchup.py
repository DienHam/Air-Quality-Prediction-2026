"""Catch-up after downtime: backfill crawl + missing model predictions.

Used when the web/API/pipeline restarts so the dashboard returns with
observations and predictions filled up to "now".
"""

from __future__ import annotations

import argparse
import json
import threading
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from .client import get_db, ping
from .config import (
    CRAWL_LOOKBACK_HOURS,
    CRAWL_STATION_IDS,
    PREDICT_HEAVY,
    PREDICT_MODELS,
    ROOT,
)
from .crawl_scheduler import run_once as run_crawl_once
from .predict_live import run_predict_once
from .schema import CRAWL_RUNS, OBSERVATIONS, PREDICTIONS, STATIONS, VIZ_SNAPSHOTS
from . import config as cfg

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
_LOCK = threading.Lock()
_STATE: dict = {"running": False, "last": None}


def _env_int(name: str, default: int) -> int:
    import os

    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    return int(raw)


CATCHUP_MAX_HOURS = _env_int("CATCHUP_MAX_HOURS", 48)
CATCHUP_STALE_MINUTES = _env_int("CATCHUP_STALE_MINUTES", 90)
CATCHUP_ON_STARTUP = str(__import__("os").environ.get("CATCHUP_ON_STARTUP", "1")).strip().lower() in {
    "1",
    "true",
    "yes",
}


def _naive_now() -> datetime:
    return datetime.now(TZ).replace(minute=0, second=0, microsecond=0, tzinfo=None)


def _station_ids(db) -> list[int]:
    ids = [int(x) for x in CRAWL_STATION_IDS]
    if ids:
        return ids
    return [int(s["location_id"]) for s in db[STATIONS].find({}, {"location_id": 1})]


def _as_naive(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(microsecond=0)
    return value.astimezone(TZ).replace(tzinfo=None, microsecond=0)


def inspect_gap(models: list[str] | None = None) -> dict:
    """Measure how far behind observations/predictions are vs current hour."""
    ping()
    db = get_db()
    models = list(models or PREDICT_MODELS)
    now = _naive_now()
    station_ids = _station_ids(db)

    latest_obs = None
    for lid in station_ids:
        row = db[OBSERVATIONS].find_one({"location_id": lid}, sort=[("hour", -1)], projection={"hour": 1})
        hour = _as_naive(None if row is None else row.get("hour"))
        if hour is not None and (latest_obs is None or hour > latest_obs):
            latest_obs = hour

    latest_preds: dict[str, datetime | None] = {}
    oldest_model_tip = None
    for model_id in models:
        tips = []
        for lid in station_ids:
            row = db[PREDICTIONS].find_one(
                {"model_id": model_id, "location_id": lid},
                sort=[("target_hour", -1)],
                projection={"target_hour": 1},
            )
            tip = _as_naive(None if row is None else row.get("target_hour"))
            if tip is not None:
                tips.append(tip)
        model_tip = min(tips) if tips else None
        latest_preds[model_id] = model_tip
        if model_tip is not None and (oldest_model_tip is None or model_tip < oldest_model_tip):
            oldest_model_tip = model_tip

    last_crawl = db[CRAWL_RUNS].find_one({"status": {"$in": ["ok", "partial"]}}, sort=[("finished_at", -1)])
    last_crawl_at = _as_naive(None if last_crawl is None else last_crawl.get("finished_at"))

    # Gap is driven by the oldest tip among observations and models vs now.
    anchors = [x for x in [latest_obs, oldest_model_tip] if x is not None]
    behind = None if not anchors else min(anchors)
    if behind is None:
        gap_hours = CATCHUP_MAX_HOURS
    else:
        gap_hours = max(0, int((now - behind).total_seconds() // 3600))

    stale_minutes = None
    if latest_obs is not None:
        stale_minutes = int((datetime.now(TZ).replace(tzinfo=None) - latest_obs).total_seconds() // 60)

    needed = gap_hours > 0 or (stale_minutes is not None and stale_minutes >= CATCHUP_STALE_MINUTES)
    lookback = min(CATCHUP_MAX_HOURS, max(CRAWL_LOOKBACK_HOURS, gap_hours + 2, 6))

    return {
        "needed": bool(needed),
        "now": now.isoformat(),
        "latest_observation": None if latest_obs is None else latest_obs.isoformat(),
        "latest_predictions": {
            k: (None if v is None else v.isoformat()) for k, v in latest_preds.items()
        },
        "last_crawl_at": None if last_crawl_at is None else last_crawl_at.isoformat(),
        "gap_hours": gap_hours,
        "stale_minutes": stale_minutes,
        "lookback_hours": lookback,
        "models": models,
        "running": bool(_STATE.get("running")),
        "last_result": _STATE.get("last"),
    }


def run_catchup(
    models: list[str] | None = None,
    lookback_hours: int | None = None,
    heavy: bool | None = None,
    force: bool = False,
) -> dict:
    """Backfill crawl + predictions if the serving layer is behind."""
    if not _LOCK.acquire(blocking=False):
        return {"status": "busy", "message": "catchup already running", **inspect_gap(models)}

    _STATE["running"] = True
    try:
        gap = inspect_gap(models)
        if not force and not gap["needed"]:
            out = {"status": "skipped", "reason": "up_to_date", **gap}
            _STATE["last"] = out
            _write_status(out)
            print(json.dumps({"catchup": out["status"], "gap_hours": out["gap_hours"]}, ensure_ascii=False), flush=True)
            return out

        lookback = int(lookback_hours or gap["lookback_hours"])
        models = list(models or PREDICT_MODELS)
        use_heavy = PREDICT_HEAVY if heavy is None else heavy

        # Ensure compact live models exist for tree recipe from other branches.
        train_info = None
        models_dir = ROOT / "models"
        if any(m in models for m in ("ridge_v1", "lightgbm_v1")):
            need_train = not (models_dir / "ridge_v1_live.joblib").exists() or not (models_dir / "lgbm_v1_live.txt").exists()
            if need_train:
                from .train_live_models import train_all

                train_info = train_all()

        crawl = run_crawl_once(lookback_hours=lookback)
        predict = run_predict_once(models=models, lookback_hours=lookback, heavy=use_heavy)
        after = inspect_gap(models)
        out = {
            "status": "ok" if crawl.get("status") == "ok" else "partial",
            "forced": force,
            "lookback_hours": lookback,
            "before": {k: gap[k] for k in ("gap_hours", "latest_observation", "latest_predictions", "stale_minutes")},
            "after": {k: after[k] for k in ("gap_hours", "latest_observation", "latest_predictions", "stale_minutes")},
            "crawl": crawl,
            "predict": predict,
            "train": train_info,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }
        _STATE["last"] = out
        _write_status(out)
        print(
            json.dumps(
                {
                    "catchup": out["status"],
                    "lookback_hours": lookback,
                    "gap_before": gap["gap_hours"],
                    "gap_after": after["gap_hours"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return out
    except Exception as exc:
        out = {"status": "error", "error": str(exc), "finished_at": datetime.now(timezone.utc).isoformat()}
        _STATE["last"] = out
        _write_status(out)
        print(json.dumps({"catchup": "error", "error": str(exc)}, ensure_ascii=False), flush=True)
        return out
    finally:
        _STATE["running"] = False
        _LOCK.release()


def _write_status(payload: dict) -> None:
    try:
        db = get_db()
        db[VIZ_SNAPSHOTS].update_one(
            {"kind": "catchup_status", "key": "latest"},
            {
                "$set": {
                    "kind": "catchup_status",
                    "key": "latest",
                    "payload": payload,
                    "generated_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )
    except Exception:
        pass


def start_catchup_background(**kwargs) -> dict:
    """Fire-and-forget catchup for API/web startup."""
    gap = inspect_gap(kwargs.get("models"))
    if _STATE.get("running"):
        return {"status": "busy", **gap}
    if not kwargs.get("force") and not gap["needed"] and not CATCHUP_ON_STARTUP:
        return {"status": "skipped", **gap}

    def _runner() -> None:
        run_catchup(**kwargs)

    # Always attempt on startup when CATCHUP_ON_STARTUP; skip only if already fresh and not forced.
    if not kwargs.get("force") and not gap["needed"]:
        out = {"status": "skipped", "reason": "up_to_date", **gap}
        _STATE["last"] = out
        return out

    thread = threading.Thread(target=_runner, name="aq-catchup", daemon=True)
    thread.start()
    return {"status": "started", "background": True, **gap}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Run even if data looks fresh")
    parser.add_argument("--lookback-hours", type=int, default=None)
    parser.add_argument("--models", default=",".join(PREDICT_MODELS))
    parser.add_argument("--heavy", action="store_true")
    parser.add_argument("--no-heavy", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.inspect_only:
        print(json.dumps(inspect_gap(models), ensure_ascii=False, indent=2))
        return
    heavy = True if args.heavy else (False if args.no_heavy else None)
    run_catchup(models=models, lookback_hours=args.lookback_hours, heavy=heavy, force=args.force)


if __name__ == "__main__":
    main()
