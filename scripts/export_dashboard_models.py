"""Export latest model metrics and test-set t+1 forecasts for the static dashboard.

Pulls prediction artifacts already imported under reports/imported_models/
(or fetches them from remote branches) and writes public/data/models.json.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IMPORTED = ROOT / "reports" / "imported_models"
LIVE = ROOT / "reports" / "live" / "dashboard_live_preds.parquet"
OUT = ROOT / "public" / "data" / "models.json"
AIR = ROOT / "public" / "data" / "air.json"
TEST = ROOT / "data" / "interim" / "splits" / "test.parquet"

REMOTE_FILES = {
    "foundation/preds_timesfm3_test.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/preds_timesfm3_test.csv",
    "foundation/preds_chronos2_test.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/preds_chronos2_test.csv",
    "foundation/preds_patchtst_test.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/preds_patchtst_test.csv",
    "foundation/preds_dlinear_test.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/preds_dlinear_test.csv",
    "foundation/preds_itransformer_test.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/preds_itransformer_test.csv",
    "foundation/preds_b0_test.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/preds_b0_test.csv",
    "foundation/metrics_extended.csv": "origin/feature/web-aq-dashboard:reports/foundation-ts/metrics_extended.csv",
    "lgbm/preds_lgbm_test.parquet": "origin/feature/v1-linear-v2-lightgbm:reports/v1_v2_lgbm/preds_lgbm_test.parquet",
    "xgb/preds_xgb_test.parquet": "origin/xgboost_catboost:reports/models/preds_xgb_test.parquet",
    "xgb/preds_cat_test.parquet": "origin/xgboost_catboost:reports/models/preds_cat_test.parquet",
    "v4/test_predictions.parquet": "origin/feature/v4_lstm_tft_n-beats:reports/models/test_predictions.parquet",
    "v4/metrics_test.csv": "origin/feature/v4_lstm_tft_n-beats:reports/models/metrics_test.csv",
    "v3/test_summary_overall.csv": "origin/feature/v3-clean:reports/v3_clean/test_summary_overall.csv",
}

# Official 3-station Ensemble V3 blend, locked on valid openaq_main3.
ENSEMBLE_V3_W_XGB = 0.6053
ENSEMBLE_V3_W_CAT = 1.0 - ENSEMBLE_V3_W_XGB
REFRESH_IMPORTS = {
    "xgb/preds_xgb_test.parquet",
    "xgb/preds_cat_test.parquet",
}

# Official OpenAQ-strict test metrics (n=4424) unless noted.
CATALOG = [
    {"model_id": "ensemble_v3", "display_name": "Ensemble V3", "family": "tree", "branch": "xgboost_catboost", "mae": 5.5697, "rmse": 8.0114, "skill_vs_b0": 0.2927, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "catboost_v3", "display_name": "CatBoost V3", "family": "tree", "branch": "xgboost_catboost", "mae": 5.5807, "rmse": 8.0418, "skill_vs_b0": 0.2913, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "xgboost_v3", "display_name": "XGBoost V3", "family": "tree", "branch": "xgboost_catboost", "mae": 5.6065, "rmse": 8.0432, "skill_vs_b0": 0.2881, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "timesfm3", "display_name": "TimesFM-3", "family": "foundation", "branch": "feature/web-aq-dashboard", "mae": 5.7092, "rmse": 8.2774, "skill_vs_b0": 0.2750, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "chronos2", "display_name": "Chronos-2", "family": "foundation", "branch": "feature/web-aq-dashboard", "mae": 5.8125, "rmse": 8.4095, "skill_vs_b0": 0.2619, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "dlinear", "display_name": "DLinear", "family": "sequence", "branch": "feature/web-aq-dashboard", "mae": 6.0419, "rmse": 8.6245, "skill_vs_b0": 0.2328, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "itransformer", "display_name": "iTransformer", "family": "sequence", "branch": "feature/web-aq-dashboard", "mae": 6.0831, "rmse": 8.6337, "skill_vs_b0": 0.2275, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "lightgbm_v2", "display_name": "LightGBM V2", "family": "tree", "branch": "feature/v1-linear-v2-lightgbm", "mae": 6.1246, "rmse": 8.8713, "skill_vs_b0": 0.2223, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "patchtst", "display_name": "PatchTST", "family": "sequence", "branch": "feature/web-aq-dashboard", "mae": 6.1996, "rmse": 8.8037, "skill_vs_b0": 0.2127, "n": 4424, "subset": "openaq_strict"},
    {"model_id": "lightgbm_v3", "display_name": "LightGBM V3", "family": "tree", "branch": "feature/v3-clean", "mae": 6.3136, "rmse": 9.1372, "skill_vs_b0": 0.1983, "n": 4424, "subset": "openaq_strict", "has_preds": False},
    {"model_id": "ridge_v3", "display_name": "Ridge V3", "family": "linear", "branch": "feature/v3-clean", "mae": 6.9121, "rmse": 9.6014, "skill_vs_b0": 0.1223, "n": 4424, "subset": "openaq_strict", "has_preds": False},
    {"model_id": "v4_tft", "display_name": "TFT V4", "family": "sequence", "branch": "feature/v4_lstm_tft_n-beats", "subset": "openaq_strict"},
    {"model_id": "v4_nbeats", "display_name": "N-BEATS V4", "family": "sequence", "branch": "feature/v4_lstm_tft_n-beats", "subset": "openaq_strict"},
    {"model_id": "v4_lstm", "display_name": "LSTM V4", "family": "sequence", "branch": "feature/v4_lstm_tft_n-beats", "subset": "openaq_strict"},
    {"model_id": "b0", "display_name": "B0 Persistence", "family": "baseline", "branch": "feature/baselines_lvd", "mae": 7.8748, "rmse": 11.1910, "skill_vs_b0": 0.0, "n": 4424, "subset": "openaq_strict"},
]


def _git_show(ref: str) -> bytes:
    return subprocess.check_output(["git", "show", ref], cwd=ROOT)


def ensure_imported() -> None:
    for rel, ref in REMOTE_FILES.items():
        dest = IMPORTED / rel
        if dest.exists() and dest.stat().st_size > 0 and rel not in REFRESH_IMPORTS:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_git_show(ref))


def _tz(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")


def load_test() -> pd.DataFrame:
    frame = pd.read_parquet(TEST)
    frame["hour"] = _tz(frame["hour"])
    frame = frame.sort_values(["location_id", "hour"]).reset_index(drop=True)
    frame["pm25_next_source"] = frame.groupby("location_id")["pm25_source"].shift(-1)
    return frame


def openaq_strict(frame: pd.DataFrame) -> pd.DataFrame:
    mask = (
        (frame["pm25_source"] == "openaq")
        & (frame["pm25_next_source"] == "openaq")
        & frame["pm25_train"].notna()
        & (frame["pm25_train"] >= 0)
        & frame["pm25_next"].notna()
        & (frame["pm25_next"] >= 0)
    )
    return frame.loc[mask].copy()


def _round(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), 2)


def score(y_true: pd.Series, y_pred: pd.Series, b0: pd.Series) -> dict:
    valid = y_true.notna() & y_pred.notna() & b0.notna()
    yt = y_true[valid].astype(float)
    yp = y_pred[valid].astype(float)
    bb = b0[valid].astype(float)
    if yt.empty:
        return {"n": 0, "mae": None, "rmse": None, "skill_vs_b0": None}
    mae = float((yt - yp).abs().mean())
    rmse = float(((yt - yp) ** 2).mean() ** 0.5)
    mae_b0 = float((yt - bb).abs().mean())
    skill = 1.0 - mae / mae_b0 if mae_b0 else None
    return {"n": int(len(yt)), "mae": round(mae, 4), "rmse": round(rmse, 4), "skill_vs_b0": None if skill is None else round(skill, 4)}


def foundation_frame(test: pd.DataFrame, csv_name: str, col: str) -> pd.DataFrame:
    eval_rows = openaq_strict(test).sort_values(["hour", "location_id"]).reset_index(drop=True)
    preds = pd.read_csv(IMPORTED / "foundation" / csv_name)
    n = min(len(eval_rows), len(preds))
    out = eval_rows.iloc[:n][["location_id", "hour", "pm25_next", "pm25_train"]].copy()
    out[col] = preds["y_pred"].iloc[:n].to_numpy()
    return out


def keyed_frame(frame: pd.DataFrame, hour_col: str, value_col: str, out_col: str) -> pd.DataFrame:
    out = frame[[hour_col, "location_id", value_col]].copy()
    out["hour"] = _tz(out[hour_col])
    out["location_id"] = out["location_id"].astype(int)
    out[out_col] = pd.to_numeric(out[value_col], errors="coerce")
    return out[["location_id", "hour", out_col]]


def align_to_air(air: dict, preds: pd.DataFrame, col: str) -> dict[str, list]:
    lookup = {
        (int(row.location_id), pd.Timestamp(row.hour).isoformat()): _round(getattr(row, col))
        for row in preds.itertuples(index=False)
    }
    history = {}
    for lid, row in air.items():
        times = row.get("times") or []
        history[str(lid)] = [lookup.get((int(lid), pd.Timestamp(ts).isoformat())) for ts in times]
    return history


def latest_from_history(history: dict[str, list], air: dict) -> tuple[dict[str, float | None], dict[str, dict]]:
    latest = {}
    fallback = {}
    for lid, series in history.items():
        idx = int(air[lid]["currentIndex"])
        latest[str(lid)] = series[idx] if 0 <= idx < len(series) else None
        last_i = next((i for i in range(min(idx, len(series) - 1), -1, -1) if series[i] is not None), None)
        fallback[str(lid)] = {
            "value": None if last_i is None else series[last_i],
            "hour": None if last_i is None else air[lid]["times"][last_i],
        }
    return latest, fallback


def main() -> None:
    ensure_imported()
    if not AIR.exists() or not TEST.exists():
        raise SystemExit("Need public/data/air.json and data/interim/splits/test.parquet")

    air = json.loads(AIR.read_text(encoding="utf-8"))
    test = load_test()
    strict = openaq_strict(test)

    frames: dict[str, pd.DataFrame] = {}
    frames["timesfm3"] = foundation_frame(test, "preds_timesfm3_test.csv", "y_hat")
    frames["chronos2"] = foundation_frame(test, "preds_chronos2_test.csv", "y_hat")
    frames["patchtst"] = foundation_frame(test, "preds_patchtst_test.csv", "y_hat")
    frames["dlinear"] = foundation_frame(test, "preds_dlinear_test.csv", "y_hat")
    frames["itransformer"] = foundation_frame(test, "preds_itransformer_test.csv", "y_hat")
    frames["b0"] = foundation_frame(test, "preds_b0_test.csv", "y_hat")

    lgbm = pd.read_parquet(IMPORTED / "lgbm" / "preds_lgbm_test.parquet")
    frames["lightgbm_v2"] = keyed_frame(lgbm, "hour", "LightGBM_V2", "y_hat")

    xgb = pd.read_parquet(IMPORTED / "xgb" / "preds_xgb_test.parquet")
    cat = pd.read_parquet(IMPORTED / "xgb" / "preds_cat_test.parquet")
    frames["xgboost_v3"] = keyed_frame(xgb, "hour", "XGBoost_V3", "y_hat")
    frames["catboost_v3"] = keyed_frame(cat, "hour", "CatBoost_V3", "y_hat")
    ens = frames["xgboost_v3"].merge(frames["catboost_v3"], on=["location_id", "hour"], suffixes=("_x", "_c"))
    ens["y_hat"] = ENSEMBLE_V3_W_XGB * ens["y_hat_x"] + ENSEMBLE_V3_W_CAT * ens["y_hat_c"]
    frames["ensemble_v3"] = ens[["location_id", "hour", "y_hat"]]

    v4 = pd.read_parquet(IMPORTED / "v4" / "test_predictions.parquet")
    frames["v4_lstm"] = keyed_frame(v4, "t_hour", "V4_LSTM", "y_hat")
    frames["v4_nbeats"] = keyed_frame(v4, "t_hour", "V4_NBEATS", "y_hat")
    frames["v4_tft"] = keyed_frame(v4, "t_hour", "V4_TFT", "y_hat")

    live_models = []
    if LIVE.exists():
        live = pd.read_parquet(LIVE)
        live["hour"] = _tz(live["hour"])
        live["location_id"] = live["location_id"].astype(int)
        live["y_hat"] = pd.to_numeric(live["y_hat"], errors="coerce")
        hidden = {"catboost_v4", "xgboost_v4", "ensemble_v4"}
        for model_id, part in live.groupby("model_id"):
            if str(model_id) in hidden:
                continue
            live_models.append(str(model_id))
            overlay = part[["location_id", "hour", "y_hat"]].copy()
            if model_id in frames:
                base = frames[model_id][["location_id", "hour", "y_hat"]].copy()
                merged = pd.concat([base, overlay], ignore_index=True)
                frames[model_id] = merged.drop_duplicates(["location_id", "hour"], keep="last")
            else:
                frames[str(model_id)] = overlay

    models = []
    forecasts = {}
    for spec in CATALOG:
        row = dict(spec)
        row["has_preds"] = spec["model_id"] in frames
        frame = frames.get(spec["model_id"])
        if frame is not None and spec["model_id"].startswith("v4_"):
            joined = strict.merge(frame, on=["location_id", "hour"], how="inner")
            metrics = score(joined["pm25_next"], joined["y_hat"], joined["pm25_train"])
            row.update(metrics)
            row["subset"] = "openaq_strict"
        if frame is not None:
            history = align_to_air(air, frame, "y_hat")
            latest, fallback = latest_from_history(history, air)
            forecasts[spec["model_id"]] = {
                "history": history,
                "latest": latest,
                "fallback": fallback,
            }
        models.append(row)

    ranked = [m for m in models if m.get("mae") is not None]
    ranked.sort(key=lambda m: m["mae"])
    def has_now(model_id: str) -> bool:
        latest = forecasts.get(model_id, {}).get("latest") or {}
        return any(v is not None for v in latest.values())

    default_id = next((m["model_id"] for m in ranked if m.get("has_preds") and has_now(m["model_id"])), "ensemble_v3")

    payload = {
        "source": "imported branch reports + local test split + live window forecasts",
        "timezone": "Asia/Ho_Chi_Minh",
        "defaultModelId": default_id,
        "liveModels": live_models,
        "metricNote": "MAE/RMSE/skill trên test OpenAQ-strict (t và t+1 đều OpenAQ), trừ khi ghi chú khác.",
        "models": models,
        "forecasts": forecasts,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "models": len(models),
                "with_preds": sum(1 for m in models if m.get("has_preds")),
                "default": default_id,
                "out": str(OUT),
                "strict_rows": int(len(strict)),
                "live_models": live_models,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
