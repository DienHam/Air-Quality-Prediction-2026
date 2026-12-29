"""Hourly t+1 inference from Mongo observations → predictions_hourly.

Loads locked LightGBM V2 (models/lgbm_v2.txt + models/lgbm_meta.json),
builds causal V2 features from recent observations_hourly, predicts, upserts.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd

from .client import get_db, ping
from .config import (
    CRAWL_STATION_IDS,
    PREDICT_LOOKBACK_HOURS,
    PREDICT_META_KEY,
    PREDICT_META_PATH,
    PREDICT_MODEL_ID,
    PREDICT_MODEL_PATH,
    ROOT,
    SENTINEL_MAX,
)
from .schema import OBSERVATIONS, STATIONS
from .store_predictions import upsert_model, upsert_predictions

TZ = ZoneInfo("Asia/Ho_Chi_Minh")

V2_FEATURES = [
    "pm25_now",
    "pm25_lag1_clean",
    "pm25_lag2_clean",
    "pm25_lag3_clean",
    "pm25_lag6_clean",
    "pm25_lag12_clean",
    "pm25_lag24_clean",
    "pm25_lag48_clean",
    "pm25_lag168_clean",
    "roll_mean_3h",
    "roll_mean_6h",
    "roll_mean_12h",
    "roll_mean_24h",
    "roll_mean_168h",
    "roll_std_6h",
    "roll_std_24h",
    "roll_min_24h",
    "roll_max_24h",
    "ewm_3h",
    "ewm_12h",
    "ewm_24h",
    "diff_1h",
    "diff_2h",
    "diff_3h",
    "diff_24h",
    "accel_1h",
    "dev_from_6h",
    "dev_from_24h",
    "dev_from_168h",
    "ratio_24h",
    "zscore_24h",
    "temperature_2m",
    "relative_humidity_2m",
    "surface_pressure",
    "wind_speed_10m",
    "wind_u",
    "wind_v",
    "precipitation",
    "boundary_layer_height",
    "ventilation_index",
    "temp_diff_1h",
    "rh_diff_1h",
    "wind_diff_1h",
    "blh_diff_1h",
    "press_diff_3h",
    "precip_roll_3h",
    "precip_roll_6h",
    "cams_pm25",
    "cams_no2",
    "cams_o3",
    "cams_dust",
    "cams_aod",
    "cams_pm25_diff_1h",
    "cams_pm25_diff_3h",
    "pm25_minus_cams",
    "hour_of_day",
    "day_of_week",
    "month",
    "is_dry_season",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "hour_12h_sin",
    "hour_12h_cos",
    "hour_6h_sin",
    "hour_6h_cos",
    "dow_sin",
    "dow_cos",
    "station_name",
    "lat",
    "lon",
    "is_monitor_int",
    "is_openaq_now",
]


def _nested(doc: dict, *keys, default=None):
    cur = doc
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur if cur is not None else default


def _clean_pm25(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return np.nan
    value = float(value)
    if value <= SENTINEL_MAX or value < 0:
        return np.nan
    return value


def load_model_meta(path: Path = PREDICT_META_PATH, key: str = PREDICT_META_KEY) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing model meta at {path}. Train LightGBM V2 or copy models/lgbm_meta.json."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    if key in payload and isinstance(payload[key], dict):
        return payload[key]
    if "features" in payload:
        return payload
    raise KeyError(f"Meta key {key!r} not found in {path}")


def load_station_frame(db) -> pd.DataFrame:
    rows = list(db[STATIONS].find({"location_id": {"$in": CRAWL_STATION_IDS}}))
    if not rows:
        # Fallback from CSV if Mongo stations empty
        csv_path = ROOT / "data" / "interim" / "stations_train_six.csv"
        if csv_path.exists():
            frame = pd.read_csv(csv_path)
            frame = frame[frame["location_id"].isin(CRAWL_STATION_IDS)].copy()
            frame["is_monitor_int"] = frame["is_monitor"].astype(int)
            frame["station_name"] = frame["name"]
            return frame[["location_id", "station_name", "lat", "lon", "is_monitor_int"]]
        raise RuntimeError("No stations in Mongo and stations_train_six.csv missing")
    frame = pd.DataFrame(rows)
    frame["station_name"] = frame.get("name", frame["location_id"].astype(str))
    if "is_monitor" in frame.columns:
        frame["is_monitor_int"] = frame["is_monitor"].fillna(False).astype(int)
    else:
        frame["is_monitor_int"] = 1
    return frame[["location_id", "station_name", "lat", "lon", "is_monitor_int"]]


def load_observations(db, lookback_hours: int = PREDICT_LOOKBACK_HOURS) -> pd.DataFrame:
    end = datetime.now(TZ).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(hours=lookback_hours)
    cursor = db[OBSERVATIONS].find(
        {
            "location_id": {"$in": CRAWL_STATION_IDS},
            "hour": {"$gte": start, "$lte": end},
        }
    )
    docs = list(cursor)
    if not docs:
        return pd.DataFrame()

    rows = []
    for doc in docs:
        weather = doc.get("weather") or {}
        cams = doc.get("cams") or {}
        wind_speed = weather.get("wind_speed_10m")
        wind_u = weather.get("wind_u")
        wind_v = weather.get("wind_v")
        if wind_u is None and wind_speed is not None and weather.get("wind_direction_10m") is not None:
            rad = np.deg2rad(float(weather["wind_direction_10m"]))
            wind_u = float(-float(wind_speed) * np.sin(rad))
            wind_v = float(-float(wind_speed) * np.cos(rad))
        pm25_train = doc.get("pm25_train")
        if pm25_train is None:
            pm25_train = _nested(doc, "pollutants", "pm25")
        rows.append(
            {
                "location_id": int(doc["location_id"]),
                "hour": pd.Timestamp(doc["hour"]).tz_convert(TZ)
                if pd.Timestamp(doc["hour"]).tzinfo
                else pd.Timestamp(doc["hour"]).tz_localize(TZ),
                "pm25_train": pm25_train,
                "pm25_source": doc.get("pm25_source"),
                "temperature_2m": weather.get("temperature_2m"),
                "relative_humidity_2m": weather.get("relative_humidity_2m"),
                "surface_pressure": weather.get("surface_pressure"),
                "wind_speed_10m": wind_speed,
                "wind_u": wind_u,
                "wind_v": wind_v,
                "precipitation": weather.get("precipitation"),
                "boundary_layer_height": weather.get("boundary_layer_height"),
                "cams_pm25": cams.get("pm25"),
                "cams_no2": cams.get("no2"),
                "cams_o3": cams.get("o3"),
                "cams_dust": cams.get("dust"),
                "cams_aod": cams.get("aod"),
            }
        )
    return pd.DataFrame(rows)


def engineer_features(raw: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    df = raw.merge(stations, on="location_id", how="left")
    df = df.sort_values(["location_id", "hour"]).reset_index(drop=True)
    df["pm25_now"] = df["pm25_train"].map(_clean_pm25)
    df["is_openaq_now"] = (df["pm25_source"] == "openaq").astype(int)

    df["hour_of_day"] = df["hour"].dt.hour
    df["day_of_week"] = df["hour"].dt.dayofweek
    df["month"] = df["hour"].dt.month
    df["is_dry_season"] = df["month"].isin([11, 12, 1, 2, 3, 4]).astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 24.0)
    df["hour_12h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_12h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 12.0)
    df["hour_6h_sin"] = np.sin(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["hour_6h_cos"] = np.cos(2.0 * np.pi * df["hour_of_day"] / 6.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["day_of_week"] / 7.0)

    g = df.groupby("location_id", sort=False)
    for k in [1, 2, 3, 6, 12, 24, 48, 168]:
        df[f"pm25_lag{k}_clean"] = g["pm25_now"].shift(k)

    for w, mp in [(3, 1), (6, 2), (12, 4), (24, 6), (168, 24)]:
        df[f"roll_mean_{w}h"] = g["pm25_now"].transform(lambda s, w=w, mp=mp: s.rolling(w, min_periods=mp).mean())
    df["roll_std_6h"] = g["pm25_now"].transform(lambda s: s.rolling(6, min_periods=2).std())
    df["roll_std_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).std())
    df["roll_min_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).min())
    df["roll_max_24h"] = g["pm25_now"].transform(lambda s: s.rolling(24, min_periods=6).max())
    for span in [3, 12, 24]:
        df[f"ewm_{span}h"] = g["pm25_now"].transform(
            lambda s, span=span: s.ewm(span=span, adjust=False, min_periods=1).mean()
        )

    df["diff_1h"] = df["pm25_now"] - df["pm25_lag1_clean"]
    df["diff_2h"] = df["pm25_now"] - df["pm25_lag2_clean"]
    df["diff_3h"] = df["pm25_now"] - df["pm25_lag3_clean"]
    df["diff_24h"] = df["pm25_now"] - df["pm25_lag24_clean"]
    df["accel_1h"] = df["diff_1h"] - (df["pm25_lag1_clean"] - df["pm25_lag2_clean"])
    df["dev_from_6h"] = df["pm25_now"] - df["roll_mean_6h"]
    df["dev_from_24h"] = df["pm25_now"] - df["roll_mean_24h"]
    df["dev_from_168h"] = df["pm25_now"] - df["roll_mean_168h"]
    df["ratio_24h"] = df["pm25_now"] / (df["roll_mean_24h"] + 1.0)
    df["zscore_24h"] = (df["pm25_now"] - df["roll_mean_24h"]) / (df["roll_std_24h"] + 1.0)

    df["ventilation_index"] = df["wind_speed_10m"] * df["boundary_layer_height"]
    df["temp_diff_1h"] = df["temperature_2m"] - g["temperature_2m"].shift(1)
    df["rh_diff_1h"] = df["relative_humidity_2m"] - g["relative_humidity_2m"].shift(1)
    df["wind_diff_1h"] = df["wind_speed_10m"] - g["wind_speed_10m"].shift(1)
    df["blh_diff_1h"] = df["boundary_layer_height"] - g["boundary_layer_height"].shift(1)
    df["press_diff_3h"] = df["surface_pressure"] - g["surface_pressure"].shift(3)
    df["precip_roll_3h"] = g["precipitation"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    df["precip_roll_6h"] = g["precipitation"].transform(lambda s: s.rolling(6, min_periods=1).sum())
    df["cams_pm25_diff_1h"] = df["cams_pm25"] - g["cams_pm25"].shift(1)
    df["cams_pm25_diff_3h"] = df["cams_pm25"] - g["cams_pm25"].shift(3)
    df["pm25_minus_cams"] = df["pm25_now"] - df["cams_pm25"]
    return df


def latest_rows(df: pd.DataFrame) -> pd.DataFrame:
    """One row per station: most recent hour with non-null pm25_now."""
    usable = df.dropna(subset=["pm25_now"]).copy()
    if usable.empty:
        return usable
    idx = usable.groupby("location_id")["hour"].idxmax()
    return usable.loc[idx].copy()


def predict_frame(
    rows: pd.DataFrame,
    features: list[str],
    station_categories: list[str],
    target_mode: str,
    model_path: Path,
) -> pd.DataFrame:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Missing model at {model_path}. Train LightGBM V2 or copy models/lgbm_v2.txt."
        )
    booster = lgb.Booster(model_file=str(model_path))
    x = rows[features].copy()
    if "station_name" in x.columns:
        x["station_name"] = pd.Categorical(x["station_name"], categories=station_categories)
    raw = booster.predict(x)
    if target_mode == "residual":
        y_hat = rows["pm25_now"].to_numpy(dtype=float) + np.asarray(raw, dtype=float)
    else:
        y_hat = np.asarray(raw, dtype=float)
    y_hat = np.clip(y_hat, 0.0, None)
    out = pd.DataFrame(
        {
            "location_id": rows["location_id"].astype(int).to_numpy(),
            "hour": rows["hour"].to_numpy(),
            "target_hour": (rows["hour"] + pd.Timedelta(hours=1)).to_numpy(),
            "y_hat": y_hat,
        }
    )
    return out


def run_once() -> dict:
    ping()
    db = get_db()
    meta = load_model_meta()
    features = list(meta.get("features") or V2_FEATURES)
    station_categories = list(meta.get("station_categories") or [])
    target_mode = meta.get("target_mode", "direct")
    model_path = Path(meta.get("model_path", PREDICT_MODEL_PATH))
    if not model_path.is_absolute():
        model_path = ROOT / model_path
    if not model_path.exists():
        model_path = Path(PREDICT_MODEL_PATH)
        if not model_path.is_absolute():
            model_path = ROOT / model_path

    stations = load_station_frame(db)
    if not station_categories:
        station_categories = sorted(stations["station_name"].dropna().unique().tolist())

    raw = load_observations(db)
    if raw.empty:
        return {"status": "empty", "predictions_upserted": 0, "reason": "no observations"}

    featured = engineer_features(raw, stations)
    rows = latest_rows(featured)
    missing = [c for c in features if c not in rows.columns]
    if missing:
        raise RuntimeError(f"Missing engineered features: {missing[:10]}")
    if rows.empty:
        return {"status": "empty", "predictions_upserted": 0, "reason": "no usable pm25_now"}

    preds = predict_frame(rows, features, station_categories, target_mode, model_path)
    model_id = PREDICT_MODEL_ID
    try:
        artifact = str(model_path.relative_to(ROOT))
    except ValueError:
        artifact = str(model_path)
    upsert_model(
        {
            "model_id": model_id,
            "family": "lightgbm",
            "created_at": datetime.now(timezone.utc),
            "artifact": artifact,
            "feature_set": meta.get("feature_set", "V2"),
            "target_mode": target_mode,
            "metrics": {
                "mae": meta.get("valid_openaq_mae"),
                "rmse": meta.get("valid_openaq_rmse"),
            },
        }
    )
    n = upsert_predictions(preds, model_id=model_id, run_id=datetime.now(timezone.utc).isoformat())
    out = {
        "status": "ok",
        "model_id": model_id,
        "stations": int(len(preds)),
        "predictions_upserted": n,
        "as_of": str(rows["hour"].max()),
    }
    print(json.dumps(out, ensure_ascii=False, default=str), flush=True)
    return out


def main() -> None:
    run_once()


if __name__ == "__main__":
    main()
