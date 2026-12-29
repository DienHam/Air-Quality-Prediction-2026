"""Live zero-shot t+1 forecasts with Chronos-2 and TimesFM-3.

Context = last N hours of cleaned PM2.5 per station (default 168).
Pipelines are cached on the worker process after first load.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .config import FOUNDATION_BATCH_SIZE, FOUNDATION_CONTEXT_LENGTH, FOUNDATION_DEVICE


def series_context(
    history: pd.DataFrame,
    location_id: int,
    hour: pd.Timestamp,
    context_length: int = FOUNDATION_CONTEXT_LENGTH,
) -> np.ndarray | None:
    hist = history[
        (history["location_id"] == int(location_id))
        & (history["hour"] <= hour)
        & history["pm25_train"].notna()
        & (history["pm25_train"] >= 0)
    ].tail(context_length)
    if len(hist) < max(24, context_length // 4):
        return None
    return hist["pm25_train"].to_numpy(dtype=float)


@lru_cache(maxsize=2)
def _chronos_pipeline(device: str):
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device)


@lru_cache(maxsize=2)
def _timesfm_forecaster(device: str, batch_size: int):
    try:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TimesFM-3 package not available. Install requirements-foundation-live.txt "
            "(timesfm / timesfm3) and accept non-commercial license for google/timesfm-3.0-pytorch."
        ) from exc

    config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=max(1, int(batch_size)),
        device=device,
    )
    return TimesFM3Evaluator(config)


def _build_contexts(
    history: pd.DataFrame,
    as_of_rows: pd.DataFrame,
    context_length: int,
) -> tuple[list[np.ndarray], list[dict]]:
    contexts: list[np.ndarray] = []
    meta: list[dict] = []
    for row in as_of_rows.itertuples(index=False):
        hour = pd.Timestamp(row.hour)
        ctx = series_context(history, int(row.location_id), hour, context_length)
        if ctx is None:
            continue
        contexts.append(np.asarray(ctx, dtype=np.float32))
        meta.append({"location_id": int(row.location_id), "hour": hour})
    return contexts, meta


def _preds_frame(meta: list[dict], preds: list[float]) -> pd.DataFrame:
    hours = [m["hour"] for m in meta]
    return pd.DataFrame(
        {
            "location_id": [m["location_id"] for m in meta],
            "hour": hours,
            "target_hour": [h + pd.Timedelta(hours=1) for h in hours],
            "y_hat": np.clip(np.asarray(preds, dtype=float), 0.0, None),
        }
    )


def predict_chronos2(
    history: pd.DataFrame,
    as_of_rows: pd.DataFrame,
    *,
    context_length: int = FOUNDATION_CONTEXT_LENGTH,
    device: str = FOUNDATION_DEVICE,
    batch_size: int = FOUNDATION_BATCH_SIZE,
) -> pd.DataFrame:
    import torch

    contexts, meta = _build_contexts(history, as_of_rows, context_length)
    if not contexts:
        raise RuntimeError("Chronos-2: no valid contexts (need ~168h pm25_train per station)")

    pipeline = _chronos_pipeline(device)
    max_len = max(len(c) for c in contexts)
    preds: list[float] = []
    for start in range(0, len(contexts), batch_size):
        batch = contexts[start : start + batch_size]
        padded = np.full((len(batch), 1, max_len), np.nan, dtype=np.float32)
        for i, ctx in enumerate(batch):
            padded[i, 0, -len(ctx) :] = ctx
        tensor = torch.tensor(padded, dtype=torch.float32)
        _quantiles, mean = pipeline.predict_quantiles(
            inputs=tensor,
            prediction_length=1,
            quantile_levels=[0.5],
            batch_size=len(batch),
        )
        for item in mean:
            arr = item.detach().cpu().numpy() if hasattr(item, "detach") else np.asarray(item)
            preds.append(float(np.asarray(arr).reshape(-1)[0]))
    return _preds_frame(meta, preds)


def predict_timesfm3(
    history: pd.DataFrame,
    as_of_rows: pd.DataFrame,
    *,
    context_length: int = FOUNDATION_CONTEXT_LENGTH,
    device: str = FOUNDATION_DEVICE,
    batch_size: int = FOUNDATION_BATCH_SIZE,
) -> pd.DataFrame:
    contexts, meta = _build_contexts(history, as_of_rows, context_length)
    if not contexts:
        raise RuntimeError("TimesFM-3: no valid contexts (need ~168h pm25_train per station)")

    forecaster = _timesfm_forecaster(device, batch_size)
    preds: list[float] = []
    for start in range(0, len(contexts), batch_size):
        batch = contexts[start : start + batch_size]
        outputs = list(
            forecaster.predict_batch(
                batch,
                horizon=1,
                return_quantiles=False,
                use_symmetric_averaging=False,
            )
        )
        for out in outputs:
            forecast = np.asarray(out.forecast).reshape(-1)
            preds.append(float(forecast[0]))
    return _preds_frame(meta, preds)
