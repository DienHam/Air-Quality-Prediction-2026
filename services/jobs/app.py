"""HTTP job worker for Atlas App Services Scheduled Triggers.

POST /jobs/crawl   → services.mongo.crawl_scheduler.run_once
POST /jobs/predict → services.mongo.infer_dispatch.run_once
                   (LightGBM V2 + Chronos-2 + TimesFM-3 via PREDICT_MODEL_IDS)
GET  /health       → Mongo ping

Auth: Authorization: Bearer $JOBS_SHARED_SECRET
"""

from __future__ import annotations

import os
from typing import Callable

from fastapi import Depends, FastAPI, Header, HTTPException

from services.mongo.client import ping
from services.mongo.config import JOBS_SHARED_SECRET, _load_dotenv
from services.mongo.crawl_scheduler import run_once as crawl_once
from services.mongo.infer_dispatch import run_once as predict_once

_load_dotenv()

app = FastAPI(title="Hanoi AQ jobs", version="1.0.0")


def require_secret(authorization: str | None = Header(default=None)) -> None:
    secret = JOBS_SHARED_SECRET or os.environ.get("JOBS_SHARED_SECRET", "")
    if not secret:
        raise HTTPException(status_code=500, detail="JOBS_SHARED_SECRET is not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    if token != secret:
        raise HTTPException(status_code=403, detail="Invalid token")


def _run(job: Callable[[], dict]) -> dict:
    try:
        return job()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # surface to Atlas logs
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict:
    try:
        ping()
        return {"ok": True, "mongo": "up"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"mongo down: {exc}") from exc


@app.post("/jobs/crawl")
def jobs_crawl(_: None = Depends(require_secret)) -> dict:
    return _run(crawl_once)


@app.post("/jobs/predict")
def jobs_predict(_: None = Depends(require_secret)) -> dict:
    return _run(predict_once)
