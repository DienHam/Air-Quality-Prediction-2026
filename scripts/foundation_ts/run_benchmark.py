"""Run foundation / neural TS models against Hanoi splits_v2.

Examples:
  python -m scripts.foundation_ts.run_benchmark --models b0,b1 --split test
  python -m scripts.foundation_ts.run_benchmark --models b0,b1,chronos2 --split test --max-rows 100
"""

from __future__ import annotations

import argparse
import json
import traceback
from pathlib import Path

import pandas as pd

from .adapters import ADAPTERS, PredictResult, predict_baselines
from .data import ROOT, combined_history, evaluation_rows, load_splits, metrics

REPORT_DIR = ROOT / "reports" / "foundation-ts"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        default="b0,b1",
        help="Comma list: b0,b1,chronos2,timesfm3,moirai2,timegpt,dlinear,patchtst,itransformer",
    )
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--split-dir", default=str(ROOT / "data" / "interim" / "splits_v2"))
    parser.add_argument("--context-length", type=int, default=168)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--max-steps",
        type=int,
        default=800,
        help="NeuralForecast train steps (DLinear/iTransformer use this; <=100 auto-bumps)",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="NeuralForecast LR")
    parser.add_argument("--nf-batch-size", type=int, default=32, help="NeuralForecast train batch size")
    parser.add_argument(
        "--use-exog",
        action="store_true",
        help="Use hist covariates for NeuralForecast models (default: univariate PM only)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--stations",
        default="",
        help="Optional comma-separated location_id filter, e.g. 4946812,4946813,6123215",
    )
    return parser.parse_args()


def run_one(name: str, **kwargs) -> PredictResult:
    if name in {"b0", "b1"}:
        return predict_baselines(kwargs["eval_rows"])[name]
    if name == "moirai2":
        from .moirai_rolling import predict_moirai2_gluonts
        from .adapters import PredictResult as PR

        y_true, y_pred, b0, notes = predict_moirai2_gluonts(
            kwargs["history"], kwargs["eval_rows"], kwargs["context_length"]
        )
        return PR(name, y_true, y_pred, b0, notes)
    if name not in ADAPTERS:
        raise KeyError(f"unknown model {name}")
    return ADAPTERS[name](**kwargs)


def main() -> None:
    args = parse_args()
    names = [n.strip().lower() for n in args.models.split(",") if n.strip()]
    stations = [int(x) for x in args.stations.split(",") if x.strip()] or None

    frames = load_splits(args.split_dir)
    history = combined_history(frames)
    eval_rows = evaluation_rows(frames, split=args.split, max_rows=args.max_rows, stations=stations)
    if eval_rows.empty:
        raise SystemExit("no OpenAQ-strict evaluation rows; check splits_v2")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    details = {}
    for name in names:
        print(f"==> {name}", flush=True)
        try:
            result = run_one(
                name,
                frames=frames,
                history=history,
                eval_rows=eval_rows,
                context_length=args.context_length,
                max_steps=args.max_steps,
                learning_rate=args.learning_rate,
                nf_batch_size=args.nf_batch_size,
                use_exog=args.use_exog,
                device=args.device,
                batch_size=args.batch_size,
            )
            score = metrics(result.y_true, result.y_pred, result.b0)
            row = {"model": name, "status": "ok", "notes": result.notes, **score}
            pred_path = REPORT_DIR / f"preds_{name}_{args.split}.csv"
            pd.DataFrame(
                {"y_true": result.y_true, "y_pred": result.y_pred, "b0": result.b0}
            ).to_csv(pred_path, index=False)
        except Exception as exc:
            row = {
                "model": name,
                "status": "error",
                "notes": f"{type(exc).__name__}: {exc}",
                "n": 0,
                "mae": None,
                "rmse": None,
                "mae_b0": None,
                "skill_vs_b0": None,
            }
            details[name] = traceback.format_exc()
            print(f"!! {name}: {exc}", flush=True)
        rows.append(row)

    table = pd.DataFrame(rows)
    metrics_path = REPORT_DIR / "metrics.csv"
    if metrics_path.exists() and not args.max_rows:
        try:
            prev = pd.read_csv(metrics_path)
            keep = prev[~prev["model"].isin(names)]
            table = pd.concat([keep, table], ignore_index=True)
        except Exception:
            pass
    table.to_csv(metrics_path, index=False)
    summary = {
        "split": args.split,
        "context_length": args.context_length,
        "max_rows": args.max_rows,
        "max_steps": args.max_steps,
        "learning_rate": args.learning_rate,
        "n_eval_candidates": int(len(eval_rows)),
        "stations": stations,
        "metrics": table.to_dict(orient="records"),
        "errors": details,
    }
    (REPORT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(table.to_string(index=False), flush=True)
    print(f"wrote {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()
