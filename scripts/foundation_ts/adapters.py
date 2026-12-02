"""Model adapters for baselines, NeuralForecast, and optional foundation models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .data import COVARIATES


@dataclass
class PredictResult:
    model: str
    y_true: np.ndarray
    y_pred: np.ndarray
    b0: np.ndarray
    notes: str = ""


def _series_context(
    history: pd.DataFrame,
    location_id: int,
    hour: pd.Timestamp,
    context_length: int,
) -> np.ndarray | None:
    hist = history[
        (history["location_id"] == location_id)
        & (history["hour"] <= hour)
        & history["pm25_train"].notna()
        & (history["pm25_train"] >= 0)
    ].tail(context_length)
    if len(hist) < max(24, context_length // 4):
        return None
    return hist["pm25_train"].to_numpy(dtype=float)


def predict_baselines(eval_rows: pd.DataFrame) -> dict[str, PredictResult]:
    y_true = eval_rows["pm25_next"].to_numpy(dtype=float)
    b0 = eval_rows["pm25_train"].to_numpy(dtype=float)
    if "b1_seasonal" in eval_rows.columns:
        b1 = eval_rows["b1_seasonal"].to_numpy(dtype=float)
    else:
        b1 = eval_rows["pm25_lag24"].to_numpy(dtype=float)
    return {
        "b0": PredictResult("b0", y_true, b0, b0, "persistence PM(t)"),
        "b1": PredictResult("b1", y_true, b1, b0, "seasonal PM(t-23) via b1_seasonal"),
    }


def predict_chronos2(
    history: pd.DataFrame,
    eval_rows: pd.DataFrame,
    context_length: int = 168,
    device: str = "cpu",
    batch_size: int = 8,
) -> PredictResult:
    import torch
    from chronos import BaseChronosPipeline

    pipeline = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map=device)
    contexts: list[np.ndarray] = []
    meta: list[tuple[float, float]] = []
    for row in eval_rows.itertuples(index=False):
        ctx = _series_context(history, row.location_id, row.hour, context_length)
        if ctx is None:
            continue
        contexts.append(np.asarray(ctx, dtype=np.float32))
        meta.append((float(row.pm25_next), float(row.pm25_train)))
    if not contexts:
        raise RuntimeError("no valid Chronos-2 contexts for evaluation rows")

    # Chronos-2 expects (n_series, n_variates, history_length). Pad left to a common length.
    max_len = max(len(c) for c in contexts)
    preds: list[float] = []
    for start in range(0, len(contexts), batch_size):
        batch = contexts[start : start + batch_size]
        padded = np.full((len(batch), 1, max_len), np.nan, dtype=np.float32)
        for i, ctx in enumerate(batch):
            padded[i, 0, -len(ctx) :] = ctx
        tensor = torch.tensor(padded, dtype=torch.float32)
        quantiles, mean = pipeline.predict_quantiles(
            inputs=tensor,
            prediction_length=1,
            quantile_levels=[0.5],
            batch_size=len(batch),
        )
        # mean: list of tensors (n_variates, prediction_length) or similar
        for item in mean:
            arr = item.detach().cpu().numpy() if hasattr(item, "detach") else np.asarray(item)
            preds.append(float(np.asarray(arr).reshape(-1)[0]))

    return PredictResult(
        "chronos2",
        np.asarray([m[0] for m in meta], dtype=float),
        np.asarray(preds, dtype=float),
        np.asarray([m[1] for m in meta], dtype=float),
        f"zero-shot amazon/chronos-2 context={context_length} device={device} batch={batch_size}",
    )


def predict_timesfm3(
    history: pd.DataFrame,
    eval_rows: pd.DataFrame,
    context_length: int = 168,
    device: str = "cpu",
    batch_size: int = 8,
) -> PredictResult:
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    config = ModelConfig(
        checkpoint_path="google/timesfm-3.0-pytorch",
        per_core_batch_size=max(1, int(batch_size)),
        device=device,
    )
    forecaster = TimesFM3Evaluator(config)

    contexts: list[np.ndarray] = []
    meta: list[tuple[float, float]] = []
    for row in eval_rows.itertuples(index=False):
        ctx = _series_context(history, row.location_id, row.hour, context_length)
        if ctx is None:
            continue
        contexts.append(np.asarray(ctx, dtype=np.float32))
        meta.append((float(row.pm25_next), float(row.pm25_train)))

    if not contexts:
        raise RuntimeError("no valid TimesFM-3 contexts for evaluation rows")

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

    truths = np.asarray([m[0] for m in meta], dtype=float)
    b0s = np.asarray([m[1] for m in meta], dtype=float)
    return PredictResult(
        "timesfm3",
        truths,
        np.asarray(preds, dtype=float),
        b0s,
        f"zero-shot google/timesfm-3.0-pytorch context={context_length} device={device} batch={batch_size}",
    )


def _load_env_key(name: str) -> str:
    from pathlib import Path

    value = os.environ.get(name, "")
    if value:
        return value
    env = Path(__file__).resolve().parents[2] / ".env"
    if not env.exists():
        return ""
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def predict_timegpt(
    history: pd.DataFrame,
    eval_rows: pd.DataFrame,
    context_length: int = 168,
) -> PredictResult:
    api_key = _load_env_key("TIMEGPT_API_KEY")
    if not api_key:
        raise RuntimeError("TIMEGPT_API_KEY missing in environment / .env")

    from nixtla import NixtlaClient

    client = NixtlaClient(api_key=api_key)
    preds, truths, b0s = [], [], []
    for row in eval_rows.itertuples(index=False):
        hist = history[
            (history["location_id"] == row.location_id)
            & (history["hour"] <= row.hour)
            & history["pm25_train"].notna()
            & (history["pm25_train"] >= 0)
        ].tail(context_length)
        if len(hist) < 24:
            continue
        frame = hist[["hour", "pm25_train"]].rename(columns={"hour": "ds", "pm25_train": "y"})
        frame["unique_id"] = str(row.location_id)
        forecast = client.forecast(frame, h=1, model="timegpt-1", time_col="ds", target_col="y")
        pred = float(forecast["TimeGPT"].iloc[0])
        preds.append(pred)
        truths.append(float(row.pm25_next))
        b0s.append(float(row.pm25_train))
    return PredictResult(
        "timegpt",
        np.asarray(truths),
        np.asarray(preds),
        np.asarray(b0s),
        f"Nixtla TimeGPT API context={context_length}",
    )


def _neuralforecast_panel(frame: pd.DataFrame) -> pd.DataFrame:
    cols = ["location_id", "hour", "pm25_train"] + [c for c in COVARIATES if c in frame.columns]
    panel = frame[cols].copy()
    panel = panel.rename(columns={"location_id": "unique_id", "hour": "ds", "pm25_train": "y"})
    panel = panel[panel["y"].notna() & (panel["y"] >= 0)].copy()
    panel["unique_id"] = panel["unique_id"].astype(str)
    return panel.sort_values(["unique_id", "ds"]).reset_index(drop=True)


def predict_neuralforecast(
    model_name: str,
    frames: dict[str, pd.DataFrame],
    eval_rows: pd.DataFrame,
    context_length: int = 168,
    max_steps: int = 100,
) -> PredictResult:
    from neuralforecast import NeuralForecast
    from neuralforecast.models import DLinear, PatchTST, iTransformer

    model_map = {
        "dlinear": DLinear,
        "patchtst": PatchTST,
        "itransformer": iTransformer,
    }
    if model_name not in model_map:
        raise ValueError(model_name)

    train_panel = _neuralforecast_panel(pd.concat([frames["train"], frames["valid"]], ignore_index=True))
    # NeuralForecast predicts future horizons from the end of each series.
    # For a fair t+1 rolling eval on many timestamps we fit once, then for each
    # eval timestamp truncate the series to hour t and forecast 1 step.
    ModelCls = model_map[model_name]
    hist_exog = [c for c in COVARIATES if c in train_panel.columns]
    model = ModelCls(
        h=1,
        input_size=context_length,
        max_steps=max_steps,
        early_stop_patience_steps=5,
        val_check_steps=10,
        enable_progress_bar=False,
        hist_exog_list=hist_exog or None,
    )
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=train_panel, val_size=24)

    preds, truths, b0s = [], [], []
    history = pd.concat([frames["train"], frames["valid"], frames["test"]], ignore_index=True)
    for row in eval_rows.itertuples(index=False):
        hist = history[
            (history["location_id"] == row.location_id) & (history["hour"] <= row.hour)
        ]
        panel = _neuralforecast_panel(hist)
        if len(panel) < max(24, context_length // 4):
            continue
        try:
            forecast = nf.predict(df=panel)
        except Exception:
            continue
        col = [c for c in forecast.columns if c not in {"unique_id", "ds"}][0]
        pred = float(forecast[col].iloc[-1])
        preds.append(pred)
        truths.append(float(row.pm25_next))
        b0s.append(float(row.pm25_train))

    return PredictResult(
        model_name,
        np.asarray(truths),
        np.asarray(preds),
        np.asarray(b0s),
        f"neuralforecast {model_name} input_size={context_length} max_steps={max_steps}",
    )


ADAPTERS: dict[str, Callable] = {
    "b0": lambda **kwargs: predict_baselines(kwargs["eval_rows"])["b0"],
    "b1": lambda **kwargs: predict_baselines(kwargs["eval_rows"])["b1"],
    "chronos2": lambda **kwargs: predict_chronos2(
        kwargs["history"],
        kwargs["eval_rows"],
        kwargs["context_length"],
        kwargs.get("device", "cpu"),
        kwargs.get("batch_size", 8),
    ),
    "timesfm3": lambda **kwargs: predict_timesfm3(
        kwargs["history"],
        kwargs["eval_rows"],
        kwargs["context_length"],
        kwargs.get("device", "cpu"),
        kwargs.get("batch_size", 8),
    ),
    "timegpt": lambda **kwargs: predict_timegpt(
        kwargs["history"], kwargs["eval_rows"], kwargs["context_length"]
    ),
    "dlinear": lambda **kwargs: predict_neuralforecast(
        "dlinear", kwargs["frames"], kwargs["eval_rows"], kwargs["context_length"], kwargs.get("max_steps", 100)
    ),
    "patchtst": lambda **kwargs: predict_neuralforecast(
        "patchtst", kwargs["frames"], kwargs["eval_rows"], kwargs["context_length"], kwargs.get("max_steps", 100)
    ),
    "itransformer": lambda **kwargs: predict_neuralforecast(
        "itransformer", kwargs["frames"], kwargs["eval_rows"], kwargs["context_length"], kwargs.get("max_steps", 100)
    ),
}
