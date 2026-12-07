"""Export real PyTorch V4 sequence model inference and benchmarks to public/data/forecast_v4.json."""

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


def _load_model(ckpt_path: Path, seq_len: int, n_features: int, n_stations: int, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ckpt["arch"]
    model = build_sequence_model(
        arch=arch,
        seq_len=seq_len,
        n_features=n_features,
        n_stations=n_stations,
        hidden_dim=64,
        dropout=0.2,
        residual_from_b0=True,
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


@torch.no_grad()
def _infer_array(model: torch.nn.Module, X: np.ndarray, st: np.ndarray, b0: np.ndarray, device: torch.device) -> np.ndarray:
    x_t = torch.from_numpy(X).to(device)
    st_t = torch.from_numpy(st).to(device)
    b0_t = torch.from_numpy(b0).to(device)
    return model(x_t, st_t, b0_t).clamp(min=0.0).cpu().numpy()


def _find_latest_inference_window(
    df_station: pd.DataFrame,
    feature_names: list[str],
    scaler,
    seq_len: int,
) -> tuple[np.ndarray, float, pd.Timestamp, pd.Timestamp] | None:
    """Find the most recent valid causal 24h window [t-seq_len+1..t] for real +1h inference."""
    g = df_station.sort_values("hour").copy()
    full_idx = pd.date_range(g["hour"].min(), g["hour"].max(), freq="h", tz=g["hour"].dt.tz)
    if len(full_idx) != len(g):
        g = g.set_index("hour").reindex(full_idx).rename_axis("hour").reset_index()

    g["pm25_seq"] = g["pm25"].astype(np.float32).where(g["pm25"] >= 0, np.nan)
    feat_mat = g[feature_names].to_numpy(dtype=np.float32)
    valid_row = ~np.isnan(feat_mat).any(axis=1)
    hours = pd.DatetimeIndex(g["hour"])

    for t in range(len(g) - 1, seq_len - 2, -1):
        win = feat_mat[t - seq_len + 1 : t + 1]
        if np.isnan(win).any():
            continue
        if not valid_row[t]:
            continue
        t_hour = hours[t]
        target_hour = t_hour + pd.Timedelta(hours=1)
        win_scaled = scaler.transform(win).reshape(1, seq_len, len(feature_names)).astype(np.float32)
        b0_val = float(g["pm25_seq"].iloc[t])
        return win_scaled, b0_val, t_hour, target_hour
    return None


def main() -> None:
    device = torch.device("cpu")
    models_dir = Path("models")
    reports_dir = Path("reports/models")
    out_path = Path("public/data/forecast_v4.json")

    with open(models_dir / "scaler_openaq_seq24.pkl", "rb") as f:
        scaler_bundle = pickle.load(f)
    scaler = scaler_bundle["scaler"]
    feature_names: list[str] = scaler_bundle["features"]
    station_ids: list[int] = scaler_bundle["station_ids"]
    seq_len = 24

    prepared = load_sequence_dataset(
        dataset_mode="openaq",
        seq_len=seq_len,
        include_exogenous=True,
        window_mode="strict",
        data_dir=Path("data/interim"),
    )

    models = {
        "nbeats": _load_model(models_dir / "v4_nbeats_openaq.pt", seq_len, len(feature_names), len(station_ids), device),
        "lstm": _load_model(models_dir / "v4_lstm_openaq.pt", seq_len, len(feature_names), len(station_ids), device),
        "tft": _load_model(models_dir / "v4_tft_openaq.pt", seq_len, len(feature_names), len(station_ids), device),
    }

    # Run real PyTorch inference on the entire test split.
    te = prepared.test
    preds_te = {
        name: _infer_array(m, te.X, te.station_idx, te.b0, device)
        for name, m in models.items()
    }

    df_raw = pd.read_parquet("data/interim/hourly_hanoi.parquet")
    df_raw["hour"] = pd.to_datetime(df_raw["hour"])
    if df_raw["hour"].dt.tz is None:
        df_raw["hour"] = df_raw["hour"].dt.tz_localize(TZ_NAME)
    else:
        df_raw["hour"] = df_raw["hour"].dt.tz_convert(TZ_NAME)

    station_entries = []
    for st_idx, lid in enumerate(station_ids):
        name = STATION_NAMES.get(lid, str(lid))
        mask = (te.meta["location_id"] == lid).to_numpy()
        y_st = te.y[mask]
        b0_st = te.b0[mask]
        nb_st = preds_te["nbeats"][mask]
        ls_st = preds_te["lstm"][mask]
        tf_st = preds_te["tft"][mask]

        b0_m = compute_metrics(y_st, b0_st)
        nb_m = compute_metrics(y_st, nb_st, mae_b0=b0_m["mae"])
        ls_m = compute_metrics(y_st, ls_st, mae_b0=b0_m["mae"])
        tf_m = compute_metrics(y_st, tf_st, mae_b0=b0_m["mae"])

        # Latest out-of-sample +1h forecast using real PyTorch inference.
        latest_win = _find_latest_inference_window(df_raw[df_raw["location_id"] == lid], feature_names, scaler, seq_len)
        latest_forecast = None
        if latest_win is not None:
            win_x, b0_val, t_hour, target_hour = latest_win
            st_arr = np.array([st_idx], dtype=np.int64)
            b0_arr = np.array([b0_val], dtype=np.float32)
            p_nb = float(_infer_array(models["nbeats"], win_x, st_arr, b0_arr, device)[0])
            p_ls = float(_infer_array(models["lstm"], win_x, st_arr, b0_arr, device)[0])
            p_tf = float(_infer_array(models["tft"], win_x, st_arr, b0_arr, device)[0])
            latest_forecast = {
                "tHour": t_hour.isoformat(),
                "targetHour": target_hour.isoformat(),
                "currentPm25": round(b0_val, 2),
                "predNbeats": round(p_nb, 2),
                "predLstm": round(p_ls, 2),
                "predTft": round(p_tf, 2),
                "deltaNbeats": round(p_nb - b0_val, 2),
            }

        # Last 72 test points for interactive chart.
        sub_meta = te.meta[mask].copy()
        sub_meta["observed"] = y_st
        sub_meta["b0"] = b0_st
        sub_meta["nbeats"] = nb_st
        sub_meta["lstm"] = ls_st
        sub_meta["tft"] = tf_st
        sub_meta = sub_meta.sort_values("target_hour").tail(72)

        series = [
            {
                "targetHour": pd.Timestamp(r["target_hour"]).isoformat(),
                "observed": round(float(r["observed"]), 2),
                "b0": round(float(r["b0"]), 2),
                "nbeats": round(float(r["nbeats"]), 2),
                "lstm": round(float(r["lstm"]), 2),
                "tft": round(float(r["tft"]), 2),
            }
            for _, r in sub_meta.iterrows()
        ]

        station_entries.append({
            "id": int(lid),
            "name": name,
            "testMetrics": {
                "n": int(nb_m["n"]),
                "b0Mae": round(b0_m["mae"], 3),
                "nbeatsMae": round(nb_m["mae"], 3),
                "nbeatsRmse": round(nb_m["rmse"], 3),
                "nbeatsSkill": round(nb_m["skill_vs_b0"], 4),
                "lstmMae": round(ls_m["mae"], 3),
                "lstmSkill": round(ls_m["skill_vs_b0"], 4),
                "tftMae": round(tf_m["mae"], 3),
                "tftSkill": round(tf_m["skill_vs_b0"], 4),
            },
            "latestForecast": latest_forecast,
            "series": series,
        })

    benchmark = []
    bench_path = reports_dir / "benchmark_v1_v2_v4_openaq.csv"
    if bench_path.exists():
        bdf = pd.read_csv(bench_path)
        for _, r in bdf.iterrows():
            benchmark.append({
                "model": str(r["model"]),
                "n": int(r["n"]),
                "mae": round(float(r["mae"]), 3),
                "rmse": round(float(r["rmse"]), 3),
                "skillVsB0": round(float(r["skill_vs_b0"]), 4),
            })

    ablations = []
    abl_path = reports_dir / "sequence_ablation_comparison.csv"
    if abl_path.exists():
        adf = pd.read_csv(abl_path)
        for _, r in adf.iterrows():
            ablations.append({
                "experiment": str(r["experiment"]),
                "model": str(r["model"]),
                "n": int(r["n"]),
                "mae": round(float(r["mae"]), 3),
                "rmse": round(float(r["rmse"]), 3),
                "skillVsB0": round(float(r["skill_vs_b0"]), 4),
            })

    payload = {
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "source": "data/interim/hourly_hanoi.parquet",
        "bestModel": "V4_NBEATS",
        "seqLen": seq_len,
        "nFeatures": len(feature_names),
        "benchmark": benchmark,
        "ablations": ablations,
        "stations": station_entries,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {out_path} ({len(station_entries)} stations, {len(benchmark)} benchmark rows)")
    for st in station_entries:
        lf = st["latestForecast"]
        print(f"  {st['name']}: latest t={lf['tHour']} now={lf['currentPm25']} -> N-BEATS={lf['predNbeats']} (delta={lf['deltaNbeats']:+.2f})")


if __name__ == "__main__":
    main()
