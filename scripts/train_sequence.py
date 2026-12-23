"""End-to-end training pipeline for V4 recurrent sequence models."""

from __future__ import annotations

import argparse
import copy
import pickle
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from eval_sequence import compute_metrics, generate_reports, generate_valid_only_reports
from seq_data import DEFAULT_TRAIN_END, DEFAULT_VALID_END, SplitData, load_sequence_dataset
from seq_models import build_sequence_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_sample_weights(split: SplitData, owm_weight: float) -> np.ndarray:
    """Assign weight=1.0 to OpenAQ target rows and lower weight to non-OpenAQ rows."""
    if "pm25_source_next" not in split.meta.columns:
        return np.ones(len(split.y), dtype=np.float32)
    is_oaq = (split.meta["pm25_source_next"] == "openaq").to_numpy()
    return np.where(is_oaq, 1.0, owm_weight).astype(np.float32)


def _make_loader(
    split: SplitData,
    batch_size: int,
    shuffle: bool,
    owm_weight: float = 1.0,
) -> DataLoader:
    weights = _compute_sample_weights(split, owm_weight=owm_weight) if shuffle else np.ones(len(split.y), dtype=np.float32)
    ds = TensorDataset(
        torch.from_numpy(split.X),
        torch.from_numpy(split.station_idx),
        torch.from_numpy(split.b0),
        torch.from_numpy(split.y),
        torch.from_numpy(weights),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def _predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for x_b, st_b, b0_b, _, _ in loader:
        x_b = x_b.to(device)
        st_b = st_b.to(device)
        b0_b = b0_b.to(device)
        out = model(x_b, st_b, b0_b).clamp(min=0.0)
        preds.append(out.cpu().numpy())
    return np.concatenate(preds, axis=0)


def _metrics_rows(split_name, y, b0, pred, is_oaq, model):
    rows = []
    for label, mask in (("all", np.ones(len(y), dtype=bool)), ("openaq_only", is_oaq)):
        if not mask.any():
            continue
        yy, bb, pp = y[mask], b0[mask], pred[mask]
        b0_res = compute_metrics(yy, bb)
        res = compute_metrics(yy, pp, mae_b0=b0_res["mae"])
        rows.append({
            "split": split_name, "subset": label, "model": model,
            "n": int(mask.sum()), "mae": res["mae"], "rmse": res["rmse"],
            "skill_vs_b0": res["skill_vs_b0"], "b0_mae": b0_res["mae"],
        })
    return rows


def _concat_splits(a: SplitData, b: SplitData) -> SplitData:
    """Concatenate two splits (used when test is added to the training split)."""
    return SplitData(
        X=np.concatenate([a.X, b.X], axis=0),
        station_idx=np.concatenate([a.station_idx, b.station_idx], axis=0),
        y=np.concatenate([a.y, b.y], axis=0),
        b0=np.concatenate([a.b0, b.b0], axis=0),
        b1=np.concatenate([a.b1, b.b1], axis=0),
        b2_3h=np.concatenate([a.b2_3h, b.b2_3h], axis=0),
        b2_24h=np.concatenate([a.b2_24h, b.b2_24h], axis=0),
        meta=pd.concat([a.meta, b.meta], ignore_index=True),
    )


def _train_single_model(
    arch: str,
    train_split: SplitData,
    valid_split: SplitData,
    n_stations: int,
    args: argparse.Namespace,
    device: torch.device,
    models_dir: Path,
    init_from: Path | None = None,
) -> tuple[nn.Module, list[dict], int, float]:
    """Train one sequence architecture with early stopping on valid MAE."""
    set_seed(args.seed)
    seq_len, n_features = train_split.X.shape[1], train_split.X.shape[2]
    model = build_sequence_model(
        arch=arch,
        seq_len=seq_len,
        n_features=n_features,
        n_stations=n_stations,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        num_layers=args.num_layers,
        station_emb_dim=args.station_emb_dim,
        residual_from_b0=not args.no_residual_b0,
    ).to(device)

    if init_from is not None:
        init_ckpt = torch.load(init_from, map_location=device)
        model.load_state_dict(init_ckpt["state_dict"], strict=True)
        print(f"Initialized {arch.upper()} from {init_from} (best_valid_mae={init_ckpt.get('best_valid_mae', float('nan')):.6f})")

    train_loader = _make_loader(train_split, args.batch_size, shuffle=True, owm_weight=args.owm_weight)
    valid_loader = _make_loader(valid_split, args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    loss_fn = nn.L1Loss(reduction="none") if args.loss == "mae" else nn.HuberLoss(reduction="none", delta=5.0)

    best_state = copy.deepcopy(model.state_dict())
    best_valid_mae = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: list[dict] = []

    # For mixed datasets, monitor validation MAE on OpenAQ subset if available.
    oaq_valid_mask = (valid_split.meta["pm25_source_next"] == "openaq").to_numpy()
    use_oaq_valid = bool(oaq_valid_mask.any())

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_weight = 0.0
        for x_b, st_b, b0_b, y_b, w_b in train_loader:
            x_b, st_b, b0_b, y_b, w_b = (
                x_b.to(device),
                st_b.to(device),
                b0_b.to(device),
                y_b.to(device),
                w_b.to(device),
            )
            optimizer.zero_grad()
            pred = model(x_b, st_b, b0_b)
            loss_vec = loss_fn(pred, y_b) * w_b
            loss = loss_vec.sum() / w_b.sum().clamp(min=1e-6)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip_norm)
            optimizer.step()

            total_loss += float(loss_vec.sum().item())
            total_weight += float(w_b.sum().item())

        train_mae = total_loss / max(total_weight, 1e-6)
        va_preds = _predict(model, valid_loader, device)
        if use_oaq_valid:
            va_mae = compute_metrics(valid_split.y[oaq_valid_mask], va_preds[oaq_valid_mask])["mae"]
        else:
            va_mae = compute_metrics(valid_split.y, va_preds)["mae"]

        scheduler.step(va_mae)
        history.append({"epoch": epoch, "train_mae": train_mae, "valid_mae": va_mae})

        if va_mae < best_valid_mae - 1e-4:
            best_valid_mae = va_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            print(f"  [{arch.upper():6s}] epoch {epoch:02d}/{args.epochs} | train_loss={train_mae:.3f} | valid_mae={va_mae:.3f} (best={best_valid_mae:.3f} @ {best_epoch})")

        if epochs_no_improve >= args.patience:
            print(f"  [{arch.upper():6s}] early stopping at epoch {epoch} (best_epoch={best_epoch}, best_valid_mae={best_valid_mae:.3f})")
            break

    model.load_state_dict(best_state)
    ckpt_path = models_dir / f"v4_{arch}_{args.dataset}.pt"
    torch.save(
        {
            "arch": arch,
            "state_dict": best_state,
            "best_epoch": best_epoch,
            "best_valid_mae": best_valid_mae,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "station_emb_dim": args.station_emb_dim,
            "dropout": args.dropout,
            "grad_clip_norm": args.grad_clip_norm,
            "residual_from_b0": not args.no_residual_b0,
        },
        ckpt_path,
    )
    return model, history, best_epoch, best_valid_mae


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train V4 recurrent sequence models (LSTM/GRU) for PM2.5 t+1.")
    parser.add_argument("--dataset", choices=["openaq", "mixed_six"], default="openaq")
    parser.add_argument("--models", nargs="+", choices=["lstm", "gru"], default=["lstm"])
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--window-mode", choices=["strict", "causal_ffill"], default="strict")
    parser.add_argument("--max-ffill-gap", type=int, default=2)
    parser.add_argument("--pm25-input-source", choices=["auto", "mixed", "openaq"], default="auto")
    parser.add_argument("--feature-set", choices=["pm_only", "pm_era5", "pm_cams", "all"], default=None)
    parser.add_argument("--include-nontrain-stations", action="store_true")
    parser.add_argument("--no-exogenous", action="store_true")
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--valid-end", default=DEFAULT_VALID_END)
    parser.add_argument("--clip-train-quantile", type=float, default=None)
    parser.add_argument("--owm-weight", type=float, default=0.25, help="Sample weight for non-OpenAQ rows in mixed_six train")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2, help="Number of stacked recurrent layers")
    parser.add_argument("--station-emb-dim", type=int, default=8, help="Station embedding dimension")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-residual-b0", action="store_true")
    parser.add_argument("--loss", choices=["mae", "huber"], default="mae")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0, help="Maximum gradient norm")
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--split-dir", type=Path, default=None, help="Use prepared train/valid/test parquet files.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Optional checkpoint to initialize weights from before fine-tuning.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("reports/models"))
    parser.add_argument(
        "--train-valid-only",
        action="store_true",
        help="Read and use only train/valid splits; do not load or evaluate test data.",
    )
    parser.add_argument(
        "--include-test-in-train",
        action="store_true",
        help="Append the test split to the training split (test is no longer a holdout).",
    )
    args = parser.parse_args()
    if args.train_valid_only and args.split_dir is None:
        parser.error("--train-valid-only requires --split-dir so the test split can be excluded.")
    if args.no_exogenous and args.feature_set not in (None, "pm_only"):
        parser.error("--no-exogenous conflicts with --feature-set; use --feature-set pm_only.")
    if not np.isfinite(args.grad_clip_norm) or args.grad_clip_norm <= 0:
        parser.error("--grad-clip-norm must be a finite value greater than 0.")
    return args


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_set = args.feature_set or ("pm_only" if args.no_exogenous else "all")

    print(
        f"Loading dataset={args.dataset} | seq_len={args.seq_len} | window_mode={args.window_mode} "
        f"| pm25_input={args.pm25_input_source} | features={feature_set} | device={device}"
    )
    prepared = load_sequence_dataset(
        dataset_mode=args.dataset,
        seq_len=args.seq_len,
        include_exogenous=not args.no_exogenous,
        include_nontrain_stations=args.include_nontrain_stations,
        window_mode=args.window_mode,
        max_ffill_gap=args.max_ffill_gap,
        train_end=args.train_end,
        valid_end=args.valid_end,
        clip_train_upper_quantile=args.clip_train_quantile,
        data_dir=args.data_dir,
        split_dir=args.split_dir,
        feature_set=feature_set,
        pm25_input_source=args.pm25_input_source,
        include_test_split=not args.train_valid_only,
    )

    print("Leakage checks passed:")
    for msg in prepared.audit["leakage_checks"]:
        print(f"  - {msg}")
    print(f"Features ({len(prepared.feature_names)}): {prepared.feature_names}")
    for sp_name, info in prepared.audit["splits"].items():
        print(f"  Split {sp_name:5s}: n={info['n_samples']:5d} | target_source={info['pm25_source_next']}")

    args.models_dir.mkdir(parents=True, exist_ok=True)
    with open(args.models_dir / f"scaler_{args.dataset}_seq{args.seq_len}.pkl", "wb") as f:
        pickle.dump({"scaler": prepared.scaler, "features": prepared.feature_names, "station_ids": prepared.station_ids}, f)

    test_loader = None if args.train_valid_only else _make_loader(prepared.test, args.batch_size, shuffle=False)
    pred_df = None if args.train_valid_only else prepared.test.meta.copy()
    if pred_df is not None:
        pred_df["y_true"] = prepared.test.y
        pred_df["B0_persistence"] = prepared.test.b0
        pred_df["B1_seasonal"] = prepared.test.b1
        pred_df["B2_ma3h"] = prepared.test.b2_3h
        pred_df["B2_ma24h"] = prepared.test.b2_24h

    train_fit = prepared.train
    if args.include_test_in_train and not args.train_valid_only:
        train_fit = _concat_splits(prepared.train, prepared.test)
        print(f"Test split appended to training: train n={prepared.train.X.shape[0]} + test n={prepared.test.X.shape[0]} -> {train_fit.X.shape[0]}")

    # Report valid B0 reference before training.
    va_oaq = (prepared.valid.meta["pm25_source_next"] == "openaq").to_numpy()
    va_b0_mae = compute_metrics(
        prepared.valid.y[va_oaq] if va_oaq.any() else prepared.valid.y,
        prepared.valid.b0[va_oaq] if va_oaq.any() else prepared.valid.b0,
    )["mae"]
    print(f"\nValidation reference B0 Persistence MAE = {va_b0_mae:.3f}")

    histories: dict[str, list[dict]] = {}
    best_summary: dict[str, dict] = {}
    valid_rows: list[dict] = []
    models: dict[str, nn.Module] = {}
    for arch in args.models:
        print(f"\nTraining V4 sequence model: {arch.upper()}")
        model, hist, best_ep, best_va = _train_single_model(
            arch=arch,
            train_split=train_fit,
            valid_split=prepared.valid,
            n_stations=len(prepared.station_ids),
            args=args,
            device=device,
            models_dir=args.models_dir,
            init_from=args.init_from,
        )
        models[arch] = model
        histories[f"V4_{arch.upper()}"] = hist
        best_summary[arch] = {"best_epoch": best_ep, "best_valid_mae": best_va}
        valid_skill = float(1.0 - best_va / va_b0_mae) if va_b0_mae > 0 else np.nan
        valid_rows.append(
            {
                "model": f"V4_{arch.upper()}",
                "best_epoch": best_ep,
                "valid_mae": best_va,
                "valid_b0_mae": va_b0_mae,
                "valid_skill_vs_b0": valid_skill,
            }
        )
        if pred_df is not None and test_loader is not None:
            # Single final evaluation on test set using best checkpoint.
            pred_df[f"V4_{arch.upper()}"] = _predict(model, test_loader, device)

    if args.include_test_in_train and not args.train_valid_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        rows: list[dict] = []
        for arch, model in models.items():
            for split_name in ("train", "valid", "test"):
                split = getattr(prepared, split_name)
                loader = _make_loader(split, args.batch_size, shuffle=False)
                pred = _predict(model, loader, device)
                is_oaq = (split.meta["pm25_source_next"] == "openaq").to_numpy()
                rows.extend(_metrics_rows(split_name, split.y, split.b0, pred, is_oaq, f"V4_{arch.upper()}"))
        pd.DataFrame(rows).to_csv(args.out_dir / "metrics_eval.csv", index=False)
        print(f"\nWrote train/valid/test metrics to {args.out_dir / 'metrics_eval.csv'}")

    run_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run_args["feature_set"] = feature_set
    run_args["best_checkpoints"] = best_summary

    if args.train_valid_only:
        valid_df = generate_valid_only_reports(
            valid_summary=pd.DataFrame(valid_rows),
            histories=histories,
            audit=prepared.audit,
            feature_names=prepared.feature_names,
            run_args=run_args,
            out_dir=args.out_dir,
        )
        print("\n=== VALIDATION RESULTS (TEST SKIPPED) ===")
        print(valid_df.to_string(index=False))
        print(f"\nSaved validation reports to {args.out_dir}/ and checkpoints to {args.models_dir}/")
        return

    reports = generate_reports(
        pred_df=pred_df,
        histories=histories,
        audit=prepared.audit,
        feature_names=prepared.feature_names,
        run_args=run_args,
        out_dir=args.out_dir,
    )

    print("\n=== TEST RESULTS ===")
    print(reports["metrics_test"].to_string(index=False))
    print("\n=== TEST MAE BY STATION ===")
    print(reports["metrics_by_station"].pivot(index="station_name", columns="model", values="mae").round(3).to_string())
    print("\n=== TEST MAE BY SEASON ===")
    print(reports["metrics_by_season"].pivot(index="season", columns="model", values="mae").round(3).to_string())
    print(f"\nSaved reports and plots to {args.out_dir}/ and checkpoints to {args.models_dir}/")


if __name__ == "__main__":
    main()
