"""Run the trained 24 h GRU and write public/data/forecast_v4.json for the Forecast page.

Usage (from the repo root):
    python scripts/export_forecast_json.py

No training happens here. The forecast is for the hour after the newest usable data in data_test_v2/.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_sequence import compute_metrics
from seq_data import STATION_NAMES, TZ_NAME, load_sequence_dataset
from seq_models import build_sequence_model

SPLIT_DIR = Path("data_test_v2")
OUT_PATH = Path("public/data/forecast_v4.json")
SEQ_LEN = 24
MAX_FFILL_GAP = 2
# Model shown on the page first, then models only listed in the comparison table.
CHECKPOINTS = {
    "GRU 24h": Path("models/retrain_7_3_1/gru_dropout0/v4_gru_mixed_six.pt"),
    "LSTM 24h": Path("models/retrain_7_3_1/lstm_dropout0/v4_lstm_mixed_six.pt"),
}
MAIN_MODEL = "GRU 24h"
# The other three stations have little or no OpenAQ data in the test period.
SHOWN_STATIONS = [4946813, 4946812, 6123215]


def load_model(path: Path, n_features: int, n_stations: int) -> torch.nn.Module:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_sequence_model(
        arch=ckpt["arch"],
        seq_len=SEQ_LEN,
        n_features=n_features,
        n_stations=n_stations,
        hidden_dim=ckpt["hidden_dim"],
        num_layers=ckpt["num_layers"],
        station_emb_dim=ckpt["station_emb_dim"],
        dropout=ckpt["dropout"],
        residual_from_b0=ckpt["residual_from_b0"],
    )
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model: torch.nn.Module, X: np.ndarray, station_idx: np.ndarray, b0: np.ndarray) -> np.ndarray:
    out = [
        model(torch.from_numpy(X[i : i + 512]), torch.from_numpy(station_idx[i : i + 512]), torch.from_numpy(b0[i : i + 512]))
        for i in range(0, len(X), 512)
    ]
    return torch.cat(out).clamp(min=0.0).numpy()


def station_features(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Hourly model inputs for one station, cleaned the same way as in seq_data.py."""
    g = df.set_index("hour").sort_index()
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
    pm = g["pm25_openaq"].where(g["pm25_openaq"] >= 0)
    g["pm25_seq"] = pm.ffill(limit=MAX_FFILL_GAP)
    g["pm25_observed"] = pm.notna().astype(float)
    exogenous = [c for c in features if c not in ("pm25_seq", "pm25_observed")]
    g[exogenous] = g[exogenous].replace([np.inf, -np.inf], np.nan)
    g[exogenous] = g[exogenous].mask(g[exogenous] <= -900)
    return g[features].astype(np.float32)


def latest_window(feats: pd.DataFrame) -> tuple[np.ndarray, pd.Timestamp] | None:
    """Newest unbroken 24 h window whose last hour has a real PM2.5 reading."""
    complete = feats.notna().all(axis=1).rolling(SEQ_LEN).sum() == SEQ_LEN
    usable = feats.index[complete & (feats["pm25_observed"] == 1)]
    if len(usable) == 0:
        return None
    t = usable[-1]
    return feats.loc[:t].tail(SEQ_LEN).to_numpy(), t


def metrics_row(y: np.ndarray, pred: np.ndarray, b0: np.ndarray) -> dict:
    b0_mae = compute_metrics(y, b0)["mae"]
    m = compute_metrics(y, pred, mae_b0=b0_mae)
    return {
        "n": int(m["n"]),
        "mae": round(float(m["mae"]), 3),
        "rmse": round(float(m["rmse"]), 3),
        "skillVsB0": round(1 - float(m["mae"]) / float(b0_mae), 4),
        "b0Mae": round(float(b0_mae), 3),
    }


def main() -> None:
    with open(CHECKPOINTS[MAIN_MODEL].parent / f"scaler_mixed_six_seq{SEQ_LEN}.pkl", "rb") as f:
        bundle = pickle.load(f)
    scaler, features, station_ids = bundle["scaler"], bundle["features"], bundle["station_ids"]

    data = load_sequence_dataset(
        dataset_mode="mixed_six",
        seq_len=SEQ_LEN,
        window_mode="causal_ffill",
        max_ffill_gap=MAX_FFILL_GAP,
        split_dir=SPLIT_DIR,
        feature_set="all",
        pm25_input_source="openaq",
    )
    if data.feature_names != features or not np.allclose(data.scaler.mean_, scaler.mean_):
        raise ValueError("The saved scaler does not match data_test_v2; retrain or restore the data.")

    models = {name: load_model(path, len(features), len(station_ids)) for name, path in CHECKPOINTS.items()}

    # Shared test hours of the report: OpenAQ target and 24 real PM2.5 readings before it.
    te = data.test
    observed = te.X[:, :, features.index("pm25_observed")]
    keep = (
        te.meta["location_id"].isin(SHOWN_STATIONS).to_numpy()
        & (te.meta["pm25_source_next"] == "openaq").to_numpy()
        & np.isclose(observed, observed.max()).all(axis=1)
        & (te.meta["t_hour"] > pd.Timestamp(data.audit["valid_end"])).to_numpy()
    )
    y, b0, meta = te.y[keep], te.b0[keep], te.meta[keep].reset_index(drop=True)
    preds = {name: predict(m, te.X[keep], te.station_idx[keep], b0) for name, m in models.items()}
    main_pred = preds[MAIN_MODEL]

    benchmark = [{"model": name, **metrics_row(y, p, b0)} for name, p in preds.items()]
    benchmark.append({"model": "B0 (giữ nguyên giờ hiện tại)", **metrics_row(y, b0, b0)})

    raw = pd.concat([pd.read_parquet(SPLIT_DIR / f"{s}.parquet") for s in ("train", "valid", "test")], ignore_index=True)
    raw["hour"] = pd.to_datetime(raw["hour"]).dt.tz_convert(TZ_NAME)

    stations = []
    for lid in SHOWN_STATIONS:
        mask = (meta["location_id"] == lid).to_numpy()
        idx = station_ids.index(lid)

        latest = None
        window = latest_window(station_features(raw[raw["location_id"] == lid], features))
        if window is not None:
            x, t = window
            now = np.array([x[-1, features.index("pm25_seq")]], dtype=np.float32)
            scaled = scaler.transform(x).astype(np.float32)[None]
            pred = float(predict(models[MAIN_MODEL], scaled, np.array([idx], dtype=np.int64), now)[0])
            latest = {
                "tHour": t.isoformat(),
                "targetHour": (t + pd.Timedelta(hours=1)).isoformat(),
                "currentPm25": round(float(now[0]), 2),
                "pred": round(pred, 2),
                "delta": round(pred - float(now[0]), 2),
            }

        series = pd.DataFrame({"t": meta["target_hour"][mask], "y": y[mask], "b0": b0[mask], "pred": main_pred[mask]})
        stations.append({
            "id": int(lid),
            "name": STATION_NAMES[lid],
            "testMetrics": metrics_row(y[mask], main_pred[mask], b0[mask]),
            "latestForecast": latest,
            "series": [
                {
                    "targetHour": pd.Timestamp(r.t).isoformat(),
                    "observed": round(float(r.y), 2),
                    "b0": round(float(r.b0), 2),
                    "pred": round(float(r.pred), 2),
                }
                for r in series.sort_values("t").tail(72).itertuples()
            ],
        })

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": SPLIT_DIR.as_posix(),
        "checkpoint": CHECKPOINTS[MAIN_MODEL].as_posix(),
        "bestModel": MAIN_MODEL,
        "seqLen": SEQ_LEN,
        "nFeatures": len(features),
        "benchmark": benchmark,
        "stations": stations,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Wrote {OUT_PATH}")
    for row in benchmark:
        print(f"  {row['model']}: n={row['n']} MAE={row['mae']} RMSE={row['rmse']} vs B0={row['skillVsB0']:+.1%}")
    for st in stations:
        lf = st["latestForecast"]
        print(f"  {st['name']}: {lf['tHour']} {lf['currentPm25']} -> {lf['pred']} (+1h)" if lf else f"  {st['name']}: no usable window")


if __name__ == "__main__":
    main()
