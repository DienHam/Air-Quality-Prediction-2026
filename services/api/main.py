"""FastAPI app: observations + model predictions for the Vite dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from services.mongo.catchup import CATCHUP_ON_STARTUP, inspect_gap, run_catchup, start_catchup_background
from services.mongo.client import get_db, ping
from services.mongo.config import PREDICT_HEAVY, PREDICT_MODELS
from services.mongo.schema import MODEL_REGISTRY, OBSERVATIONS, PREDICTIONS, STATIONS, VIZ_SNAPSHOTS

TZ = ZoneInfo("Asia/Ho_Chi_Minh")
DEFAULT_MODEL = "lightgbm_v1"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if CATCHUP_ON_STARTUP:
        try:
            start_catchup_background(models=PREDICT_MODELS, heavy=PREDICT_HEAVY)
        except Exception:
            pass
    yield


app = FastAPI(title="Hanoi AQ API", version="0.3.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:4173", "http://localhost:4173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _iso(value: Any) -> Any:
    if isinstance(value, datetime):
        # Naive timestamps in this project are Asia/Ho_Chi_Minh wall times.
        if value.tzinfo is None:
            value = value.replace(tzinfo=TZ)
        return value.astimezone(TZ).isoformat()
    return value


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=TZ)
    return ts


@app.get("/api/health")
def health() -> dict:
    try:
        ping()
        db = get_db()
        gap = inspect_gap(PREDICT_MODELS)
        return {
            "ok": True,
            "stations": db[STATIONS].count_documents({}),
            "observations": db[OBSERVATIONS].count_documents({}),
            "predictions": db[PREDICTIONS].count_documents({}),
            "models": db[MODEL_REGISTRY].count_documents({}),
            "catchup_needed": gap.get("needed"),
            "catchup_running": gap.get("running"),
            "gap_hours": gap.get("gap_hours"),
            "latest_observation": gap.get("latest_observation"),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/catchup")
def catchup_status() -> dict:
    return inspect_gap(PREDICT_MODELS)


@app.post("/api/catchup")
def catchup_run(force: bool = False, background: bool = True) -> dict:
    """Backfill crawl + predictions after downtime. Web calls this on startup."""
    if background:
        return start_catchup_background(models=PREDICT_MODELS, heavy=PREDICT_HEAVY, force=force)
    return run_catchup(models=PREDICT_MODELS, heavy=PREDICT_HEAVY, force=force)


@app.get("/api/stations")
def api_stations(active_only: bool = True) -> list[dict]:
    db = get_db()
    query: dict[str, Any] = {"active": True} if active_only else {}
    rows = list(db[STATIONS].find(query, {"_id": 0}).sort("location_id", 1))
    for row in rows:
        if "lng" not in row and row.get("lon") is not None:
            row["lng"] = row["lon"]
    return rows


@app.get("/api/observations")
def api_observations(
    location_id: int = Query(...),
    from_time: str | None = Query(None, alias="from"),
    to_time: str | None = Query(None, alias="to"),
    limit: int = Query(2000, ge=1, le=10000),
) -> dict:
    db = get_db()
    query: dict[str, Any] = {"location_id": location_id}
    start = _parse_dt(from_time)
    end = _parse_dt(to_time)
    if start or end:
        query["hour"] = {}
        if start:
            query["hour"]["$gte"] = start
        if end:
            query["hour"]["$lte"] = end

    cursor = (
        db[OBSERVATIONS]
        .find(
            query,
            {
                "_id": 0,
                "hour": 1,
                "pm25_train": 1,
                "pm25_source": 1,
                "pollutants": 1,
                "weather.wind_speed_10m": 1,
                "weather.temperature_2m": 1,
            },
        )
        .sort("hour", 1)
        .limit(limit)
    )
    points = []
    for row in cursor:
        pollutants = row.get("pollutants") or {}
        weather = row.get("weather") or {}
        points.append(
            {
                "hour": _iso(row["hour"]),
                "pm25": row.get("pm25_train") if row.get("pm25_train") is not None else pollutants.get("pm25"),
                "pm25_openaq": pollutants.get("pm25"),
                "pm10": pollutants.get("pm10"),
                "source": row.get("pm25_source"),
                "temperature_2m": weather.get("temperature_2m"),
                "wind_speed_10m": weather.get("wind_speed_10m"),
            }
        )
    station = db[STATIONS].find_one({"location_id": location_id}, {"_id": 0}) or {"location_id": location_id}
    return {"station": station, "points": points}


@app.get("/api/predictions")
def api_predictions(
    model_id: str = Query(...),
    location_id: int | None = None,
    from_time: str | None = Query(None, alias="from"),
    to_time: str | None = Query(None, alias="to"),
    limit: int = Query(2000, ge=1, le=10000),
) -> list[dict]:
    db = get_db()
    query: dict[str, Any] = {"model_id": model_id}
    if location_id is not None:
        query["location_id"] = location_id
    start = _parse_dt(from_time)
    end = _parse_dt(to_time)
    if start or end:
        query["target_hour"] = {}
        if start:
            query["target_hour"]["$gte"] = start
        if end:
            query["target_hour"]["$lte"] = end

    rows = list(db[PREDICTIONS].find(query, {"_id": 0}).sort("target_hour", 1).limit(limit))
    for row in rows:
        row["hour"] = _iso(row.get("hour"))
        row["target_hour"] = _iso(row.get("target_hour"))
    return rows


@app.get("/api/models")
def api_models(active_only: bool = False) -> list[dict]:
    db = get_db()
    query: dict[str, Any] = {"is_active": True} if active_only else {}
    rows = list(db[MODEL_REGISTRY].find(query, {"_id": 0}).sort([("family", 1), ("model_id", 1)]))
    return rows


@app.get("/api/dashboard/latest")
def dashboard_latest(model_id: str = DEFAULT_MODEL) -> dict:
    db = get_db()
    stations = list(db[STATIONS].find({"active": True}, {"_id": 0}).sort("location_id", 1))
    if not stations:
        stations = list(db[STATIONS].find({}, {"_id": 0}).sort("location_id", 1))

    pipeline = [
        {"$sort": {"hour": -1}},
        {
            "$group": {
                "_id": "$location_id",
                "hour": {"$first": "$hour"},
                "pm25_train": {"$first": "$pm25_train"},
                "pm25_source": {"$first": "$pm25_source"},
                "pollutants": {"$first": "$pollutants"},
            }
        },
    ]
    latest_obs = {row["_id"]: row for row in db[OBSERVATIONS].aggregate(pipeline)}

    items = []
    for station in stations:
        lid = int(station["location_id"])
        obs = latest_obs.get(lid, {})
        pollutants = obs.get("pollutants") or {}
        pm25 = obs.get("pm25_train")
        if pm25 is None:
            pm25 = pollutants.get("pm25")

        pred = None
        if obs.get("hour") is not None:
            pred = db[PREDICTIONS].find_one(
                {"model_id": model_id, "location_id": lid, "hour": obs["hour"]},
                {"_id": 0, "y_hat": 1, "target_hour": 1, "y_true": 1},
            )
        if pred is None:
            pred = db[PREDICTIONS].find_one(
                {"model_id": model_id, "location_id": lid},
                {"_id": 0, "y_hat": 1, "target_hour": 1, "y_true": 1, "hour": 1},
                sort=[("target_hour", -1)],
            )

        items.append(
            {
                "id": lid,
                "location_id": lid,
                "name": station.get("name", str(lid)),
                "lat": station.get("lat"),
                "lng": station.get("lon", station.get("lng")),
                "lon": station.get("lon"),
                "hour": _iso(obs.get("hour")),
                "pm25": pm25,
                "pm10": pollutants.get("pm10"),
                "pm25_source": obs.get("pm25_source"),
                "nextHourPM25": None if pred is None else pred.get("y_hat"),
                "prediction_target_hour": None if pred is None else _iso(pred.get("target_hour")),
                "in_train": bool(station.get("in_train")),
            }
        )

    live = [x for x in items if x.get("pm25") is not None]
    avg25 = sum(x["pm25"] for x in live) / len(live) if live else None
    next_vals = [x["nextHourPM25"] for x in items if x.get("nextHourPM25") is not None]
    avg_next = sum(next_vals) / len(next_vals) if next_vals else None

    return {
        "model_id": model_id,
        "generated_at": _iso(datetime.now(timezone.utc)),
        "city": {"avg25": avg25, "avgNext": avg_next, "n_stations": len(live)},
        "stations": items,
    }


@app.get("/api/dashboard/compare")
def dashboard_compare() -> dict:
    db = get_db()
    snap = db[VIZ_SNAPSHOTS].find_one({"kind": "model_compare"}, sort=[("generated_at", -1)], projection={"_id": 0})
    if snap:
        return snap
    models = api_models()
    metrics = []
    for model in models:
        m = model.get("metrics") or {}
        strict = m.get("test_openaq_strict") or m
        metrics.append(
            {
                "model_id": model.get("model_id"),
                "display_name": model.get("display_name") or model.get("model_id"),
                "family": model.get("family"),
                "mae": strict.get("mae"),
                "rmse": strict.get("rmse"),
                "skill_vs_b0": strict.get("skill_vs_b0"),
                "n": strict.get("n"),
            }
        )
    return {"kind": "model_compare", "key": "registry", "payload": {"metrics": metrics}, "generated_at": _iso(datetime.now(timezone.utc))}


def _as_tz(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=TZ)
    return value.astimezone(TZ)


def _mongo_naive(value: datetime) -> datetime:
    """Mongo stores Asia/Ho_Chi_Minh wall times as naive datetimes."""
    aware = _as_tz(value)
    return aware.replace(tzinfo=None) if aware is not None else value


@app.get("/api/dashboard/timeseries")
def dashboard_timeseries(
    location_id: int = Query(...),
    model_id: str = DEFAULT_MODEL,
    hours: int = Query(168, ge=24, le=24 * 60),
) -> dict:
    db = get_db()
    end = datetime.now(TZ)
    # Prefer the latest observation hour as the end of the window (historical archive).
    last = db[OBSERVATIONS].find_one({"location_id": location_id}, sort=[("hour", -1)], projection={"hour": 1})
    if last and last.get("hour") is not None:
        end = _as_tz(last["hour"]) or end
    start = end - timedelta(hours=hours)

    def _load_window(win_start: datetime, win_end: datetime) -> tuple[list[dict], list[dict]]:
        q_start, q_end = _mongo_naive(win_start), _mongo_naive(win_end)
        obs = list(
            db[OBSERVATIONS]
            .find(
                {"location_id": location_id, "hour": {"$gte": q_start, "$lte": q_end}},
                {"_id": 0, "hour": 1, "pm25_train": 1, "pm25_source": 1, "pollutants": 1},
            )
            .sort("hour", 1)
        )
        preds = list(
            db[PREDICTIONS]
            .find(
                {
                    "model_id": model_id,
                    "location_id": location_id,
                    "target_hour": {"$gte": q_start, "$lte": q_end + timedelta(hours=1)},
                },
                {"_id": 0, "hour": 1, "target_hour": 1, "y_hat": 1, "y_true": 1},
            )
            .sort("target_hour", 1)
        )
        return obs, preds

    obs_rows, pred_rows = _load_window(start, end)
    # Foundation/eval preds often end before the live crawl tip. If the live window
    # has observations but no predictions, fall back to the model's last available span.
    if obs_rows and not pred_rows:
        last_pred = db[PREDICTIONS].find_one(
            {"model_id": model_id, "location_id": location_id},
            sort=[("target_hour", -1)],
            projection={"target_hour": 1, "hour": 1},
        )
        if last_pred and last_pred.get("target_hour") is not None:
            end = _as_tz(last_pred["target_hour"]) or end
            start = end - timedelta(hours=hours)
            obs_rows, pred_rows = _load_window(start, end)
    pred_by_target = {_iso(r["target_hour"]): r for r in pred_rows if r.get("target_hour") is not None}
    pred_by_issue = {_iso(r["hour"]): r for r in pred_rows if r.get("hour") is not None}

    points = []
    for row in obs_rows:
        hour_iso = _iso(row["hour"])
        pollutants = row.get("pollutants") or {}
        pm25 = row.get("pm25_train")
        if pm25 is None:
            pm25 = pollutants.get("pm25")
        # Prefer prediction issued at this hour; else show forecast that targets this hour.
        pred = pred_by_issue.get(hour_iso) or pred_by_target.get(hour_iso)
        points.append(
            {
                "hour": hour_iso,
                "observed": pm25,
                "pm10": pollutants.get("pm10"),
                "source": row.get("pm25_source"),
                "predicted": None if pred is None else pred.get("y_hat"),
                "predicted_for": None if pred is None else _iso(pred.get("target_hour")),
            }
        )

    # Append a trailing forecast point if target is beyond last obs.
    if pred_rows:
        last_pred = pred_rows[-1]
        target_iso = _iso(last_pred.get("target_hour"))
        if target_iso and (not points or points[-1]["hour"] != target_iso):
            points.append(
                {
                    "hour": target_iso,
                    "observed": None,
                    "pm10": None,
                    "source": None,
                    "predicted": last_pred.get("y_hat"),
                    "predicted_for": target_iso,
                    "isForecast": True,
                }
            )

    station = db[STATIONS].find_one({"location_id": location_id}, {"_id": 0}) or {"location_id": location_id}
    return {
        "station": station,
        "model_id": model_id,
        "hours": hours,
        "points": points,
        "n_predictions": len(pred_by_target),
    }


def main() -> None:
    import uvicorn

    uvicorn.run("services.api.main:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
