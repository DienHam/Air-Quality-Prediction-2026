"""Reference tabular baselines (V1 Ridge, V2 HistGradientBoosting) on the exact V4 split and test mask."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eval_sequence import compute_metrics
from seq_data import DEFAULT_TRAIN_END, DEFAULT_VALID_END, SplitData, load_sequence_dataset


def _extract_v1_features(split: SplitData) -> np.ndarray:
    """V1 minimal features at step t: pm25(t), pm25(t-1), pm25(t-23), wind_speed_10m(t)."""
    # Feature index 0 is pm25_seq; wind_speed_10m is extracted by caller if needed,
    # here we pass the exact columns via index mapping in main.
    raise NotImplementedError


def _build_tabular_matrices(
    split: SplitData,
    feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Build V1 (4-feature) and V2 (full lag/rolling/exogenous + station) matrices from SplitData."""
    idx = {name: i for i, name in enumerate(feature_names)}
    X_seq = split.X  # already scaled in SplitData, so invert or build from raw? Wait:
    # For tree models scale invariance holds; for Ridge, StandardScaler inside pipeline handles any linear scale.
    pm_t = split.b0  # raw pm25 at t (unscaled)
    pm_lag1_scaled = X_seq[:, -2, idx["pm25_seq"]]
    pm_lag2_scaled = X_seq[:, -3, idx["pm25_seq"]]
    pm_lag3_scaled = X_seq[:, -4, idx["pm25_seq"]]
    pm_lag23_scaled = X_seq[:, 0, idx["pm25_seq"]]
    pm_std24_scaled = np.std(X_seq[:, :, idx["pm25_seq"]], axis=1)

    wind_idx = idx.get("wind_speed_10m")
    wind_t = X_seq[:, -1, wind_idx] if wind_idx is not None else np.zeros_like(pm_t)

    # V1: minimal linear feature set (current pm25, 1h lag, 23h seasonal lag, wind speed)
    X_v1 = np.column_stack([pm_t, pm_lag1_scaled, pm_lag23_scaled, wind_t]).astype(np.float32)

    # V2: full tabular features at t + autoregressive lags/rolling + station_idx
    exog_t = X_seq[:, -1, 1:]  # all exogenous & calendar features at t
    X_v2 = np.column_stack(
        [
            pm_t,
            pm_lag1_scaled,
            pm_lag2_scaled,
            pm_lag3_scaled,
            pm_lag23_scaled,
            split.b2_3h,
            split.b2_24h,
            pm_std24_scaled,
            pm_t - split.b2_3h,
            exog_t,
            split.station_idx.astype(np.float32),
        ]
    ).astype(np.float32)
    return X_v1, X_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run V1 Ridge and V2 HGBR reference benchmarks on V4 split.")
    parser.add_argument("--dataset", choices=["openaq", "mixed_six"], default="openaq")
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--window-mode", choices=["strict", "causal_ffill"], default="strict")
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--valid-end", default=DEFAULT_VALID_END)
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/models"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepared = load_sequence_dataset(
        dataset_mode=args.dataset,
        seq_len=args.seq_len,
        include_exogenous=True,
        window_mode=args.window_mode,
        train_end=args.train_end,
        valid_end=args.valid_end,
        data_dir=args.data_dir,
    )

    X_tr_v1, X_tr_v2 = _build_tabular_matrices(prepared.train, prepared.feature_names)
    X_va_v1, X_va_v2 = _build_tabular_matrices(prepared.valid, prepared.feature_names)
    X_te_v1, X_te_v2 = _build_tabular_matrices(prepared.test, prepared.feature_names)

    y_tr, y_va, y_te = prepared.train.y, prepared.valid.y, prepared.test.y
    oaq_va = (prepared.valid.meta["pm25_source_next"] == "openaq").to_numpy()
    oaq_te = (prepared.test.meta["pm25_source_next"] == "openaq").to_numpy()

    # V1: Ridge regression (select alpha on valid OpenAQ MAE)
    best_v1_model, best_v1_alpha, best_v1_va = None, None, float("inf")
    for alpha in (0.1, 1.0, 10.0, 100.0):
        pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        pipe.fit(X_tr_v1, y_tr)
        va_pred = np.clip(pipe.predict(X_va_v1), 0.0, None)
        va_mae = compute_metrics(y_va[oaq_va] if oaq_va.any() else y_va, va_pred[oaq_va] if oaq_va.any() else va_pred)["mae"]
        if va_mae < best_v1_va:
            best_v1_va = va_mae
            best_v1_alpha = alpha
            best_v1_model = pipe
    v1_te_pred = np.clip(best_v1_model.predict(X_te_v1), 0.0, None)

    # V2: HistGradientBoostingRegressor with L1 (MAE) loss, categorical station_idx, tuned on valid
    cat_idx = [X_tr_v2.shape[1] - 1]
    best_v2_model, best_v2_cfg, best_v2_va = None, None, float("inf")
    for lr in (0.03, 0.06):
        for max_leaf in (15, 31):
            for min_samples in (30, 60):
                gb = HistGradientBoostingRegressor(
                    loss="absolute_error",
                    learning_rate=lr,
                    max_iter=600,
                    max_leaf_nodes=max_leaf,
                    min_samples_leaf=min_samples,
                    l2_regularization=1.0,
                    categorical_features=cat_idx,
                    early_stopping=False,
                    random_state=42,
                )
                gb.fit(X_tr_v2, y_tr)
                va_pred = np.clip(gb.predict(X_va_v2), 0.0, None)
                va_mae = compute_metrics(y_va[oaq_va] if oaq_va.any() else y_va, va_pred[oaq_va] if oaq_va.any() else va_pred)["mae"]
                if va_mae < best_v2_va:
                    best_v2_va = va_mae
                    best_v2_cfg = f"lr={lr},leaves={max_leaf},min_leaf={min_samples}"
                    best_v2_model = gb
    v2_te_pred = np.clip(best_v2_model.predict(X_te_v2), 0.0, None)

    eval_mask = oaq_te if oaq_te.any() else np.ones(len(y_te), dtype=bool)
    b0_mae = compute_metrics(y_te[eval_mask], prepared.test.b0[eval_mask])["mae"]

    rows = [
        {"model": "B0_persistence", **compute_metrics(y_te[eval_mask], prepared.test.b0[eval_mask], b0_mae), "valid_mae": np.nan, "notes": "Reference persistence"},
        {"model": "V1_Ridge", **compute_metrics(y_te[eval_mask], v1_te_pred[eval_mask], b0_mae), "valid_mae": best_v1_va, "notes": f"alpha={best_v1_alpha}"},
        {"model": "V2_HistGBDT_MAE", **compute_metrics(y_te[eval_mask], v2_te_pred[eval_mask], b0_mae), "valid_mae": best_v2_va, "notes": best_v2_cfg},
    ]

    # Merge existing V4 metrics from metrics_test.csv if available for unified comparison.
    v4_path = args.out_dir / "metrics_test.csv"
    if v4_path.exists():
        v4_df = pd.read_csv(v4_path)
        v4_sub = v4_df[(v4_df["subset"] == "all") & (v4_df["model"].str.startswith("V4_"))]
        for _, r in v4_sub.iterrows():
            rows.append({
                "model": r["model"],
                "n": int(r["n"]),
                "mae": float(r["mae"]),
                "rmse": float(r["rmse"]),
                "skill_vs_b0": float(r["skill_vs_b0"]),
                "valid_mae": np.nan,
                "notes": "From existing V4 openaq run",
            })

    out_df = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"benchmark_v1_v2_v4_{args.dataset}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved reference benchmark to {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
