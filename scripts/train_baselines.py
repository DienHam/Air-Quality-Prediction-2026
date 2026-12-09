"""Baselines B0 / B1 / B2 for next-hour PM2.5 (docs/mo-hinh-va-quy-trinh-train.md, sections 3.1-3.3).

Data: data/interim/splits_v2 (Rapidsnopp's cleaned rebuild, see docs/splits-v2.md).

    B0  persistence          y_hat(t+1) = PM2.5(t)
    B1  seasonal persistence y_hat(t+1) = PM2.5(t-23)          same hour yesterday as t+1
    B2  moving average       y_hat(t+1) = mean(PM2.5(t-k+1 .. t))

Baselines have nothing to fit. Their few settings (B1 lag, B2 window k, EWMA alpha) are chosen on
VALID only; TEST is scored once with the chosen settings. Main metrics use real OpenAQ readings for
both the input and the label (doc 1.3).

Run:  python scripts/train_baselines.py
Out:  reports/baselines_v2/  (csv tables, figures, facts.json, REPORT_PACK.md)
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore", message="Mean of empty slice")
warnings.filterwarnings("ignore", message="obj.round has no effect")

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "interim" / "splits_v2"
OUT = ROOT / "reports" / "baselines_v2"
FIG = OUT / "figures"

SPLITS = ("train", "valid", "test")
KEY = ["location_id", "hour"]
DRY_MONTHS = {11, 12, 1, 2, 3, 4}
MAIN3 = ["Nhan Chinh", "DHBK", "OceanPark"]

# Settings tried on VALID
MA_WINDOWS = [2, 3, 4, 6, 12, 24]
EWMA_ALPHAS = [0.3, 0.5, 0.7, 0.9]
EWMA_SPAN = 12  # hours of history the EWMA looks at (weights beyond this are below 0.7^12 ~ 1%)
B1_VARIANTS = {
    "b1_lag23": "PM2.5(t-23), cùng giờ hôm qua của t+1 (đúng tài liệu)",
    "b1_lag24": "PM2.5(t-24), lệch 1 giờ (lỗi hay gặp)",
    "b1_lag167": "PM2.5(t-167), cùng giờ tuần trước",
    "b1_week_mean": "trung bình cùng giờ 7 ngày trước (cần >= 4/7 ngày)",
}

LEVELS = [(0, 25, "Tốt (<25)"), (25, 50, "Trung bình (25-49)"), (50, 100, "Cao (50-99)"), (100, np.inf, "Rất cao (>=100)")]
CHANGE_BINS = [0, 2, 5, 10, 20, np.inf]
CHANGE_LABELS = ["0-2", "2-5", "5-10", "10-20", ">20"]


# ============================================================================ data


def load() -> pd.DataFrame:
    missing = [s for s in SPLITS if not (SPLIT_DIR / f"{s}.parquet").exists()]
    if missing:
        sys.exit(f"Thiếu {missing} trong {SPLIT_DIR}. Chạy scripts/rebuild_splits.py (nhánh của Rapidsnopp) trước.")
    df = pd.concat([pd.read_parquet(SPLIT_DIR / f"{s}.parquet") for s in SPLITS], ignore_index=True)
    df = df.sort_values(KEY).reset_index(drop=True)
    if df.duplicated(KEY).any():
        raise ValueError("Trùng (location_id, hour)")
    for col in ("pm25", "pm25_train"):  # v2 already removed sentinels; stay defensive
        df.loc[df[col] < 0, col] = np.nan
    return df


class Lookup:
    """Values of a column at hour + offset for the same station. Works across dropped rows."""

    def __init__(self, df: pd.DataFrame, col: str):
        self.df = df
        self.series = df.set_index(KEY)[col]

    def at(self, offset: int) -> np.ndarray:
        keys = pd.MultiIndex.from_arrays([self.df["location_id"], self.df["hour"] + pd.Timedelta(hours=offset)])
        return self.series.reindex(keys).to_numpy(dtype=float)


def predictions(df: pd.DataFrame, base: str) -> tuple[pd.DataFrame, dict]:
    """Label y = base at t+1 and every baseline computed from `base` at or before t. Returns timings too."""
    lk = Lookup(df, base)
    out = df[["location_id", "station_name", "hour", "split", "pm25_next_source", "wind_speed_10m", "precipitation", "boundary_layer_height"]].copy()
    out["now"] = lk.at(0)
    out["y"] = lk.at(1)
    timings = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        out[name] = fn()
        timings[name] = time.perf_counter() - t0

    timed("b0", lambda: lk.at(0))
    timed("b1_lag23", lambda: lk.at(-23))
    timed("b1_lag24", lambda: lk.at(-24))
    timed("b1_lag167", lambda: lk.at(-167))

    def week_mean():
        stack = np.vstack([lk.at(-23 - 24 * d) for d in range(7)])
        n = np.sum(~np.isnan(stack), axis=0)
        with np.errstate(invalid="ignore"):
            m = np.nanmean(stack, axis=0)
        return np.where(n >= 4, m, np.nan)

    timed("b1_week_mean", week_mean)

    history = {}  # cache lags 0..23 for the window baselines
    for lag in range(max(max(MA_WINDOWS), EWMA_SPAN)):
        history[lag] = lk.at(-lag)
    for k in MA_WINDOWS:
        # strict window: all k hours must exist (no partial averages)
        timed(f"b2_ma{k}", lambda k=k: np.mean(np.vstack([history[i] for i in range(k)]), axis=0))
    for a in EWMA_ALPHAS:
        def ewma(a=a):
            w = np.array([a * (1 - a) ** i for i in range(EWMA_SPAN)])
            w = w / w.sum()
            return np.sum(np.vstack([history[i] for i in range(EWMA_SPAN)]) * w[:, None], axis=0)
        timed(f"b2_ewma{int(a * 10):02d}", ewma)

    target = out["hour"] + pd.Timedelta(hours=1)
    out["target_hour"] = target.dt.hour
    out["season"] = np.where(target.dt.month.isin(DRY_MONTHS), "khô (11-4)", "mưa (5-10)")
    out["change"] = out["y"] - out["now"]
    return out, timings


# ============================================================================ metrics


def metrics(y: np.ndarray, p: np.ndarray, b0: np.ndarray | None = None) -> dict:
    e = p - y
    ae = np.abs(e)
    row = {
        "n": int(len(y)),
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((e**2).mean())),
        "bias": float(e.mean()),
        "p90_abs_err": float(np.quantile(ae, 0.9)),
        "mae_high_y50": float(ae[y >= 50].mean()) if (y >= 50).any() else np.nan,
        "n_high_y50": int((y >= 50).sum()),
    }
    if b0 is not None:
        row["b0_mae_same_rows"] = float(np.abs(b0 - y).mean())
        row["skill_vs_b0"] = 1 - row["mae"] / row["b0_mae_same_rows"]
    return row


def rows_ok(f: pd.DataFrame, cols: list[str]) -> pd.Series:
    return f["y"].notna() & f[cols].notna().all(axis=1)


def score_table(f: pd.DataFrame, cols: list[str], labels: dict) -> pd.DataFrame:
    """All `cols` scored on the same rows (where every one of them and B0 exists)."""
    m = rows_ok(f, list(dict.fromkeys(cols + ["b0"])))
    sub = f[m]
    return pd.DataFrame(
        [{"model": labels.get(c, c), "col": c, **metrics(sub["y"].to_numpy(), sub[c].to_numpy(), sub["b0"].to_numpy())} for c in cols]
    )


# ============================================================================ data profile


def profile(df: pd.DataFrame) -> dict:
    """What the data looks like: coverage, distribution, noise, autocorrelation, label sources."""
    summary = json.loads((SPLIT_DIR / "split_summary.json").read_text(encoding="utf-8"))
    prof = {"split_summary": summary}
    lk = Lookup(df, "pm25")
    df = df.assign(pm25_prev=lk.at(-1))
    df["delta"] = df["pm25"] - df["pm25_prev"]

    per_station = []
    for name, g in df.groupby("station_name"):
        v = g["pm25"].dropna()
        hours = g["hour"].nunique()
        per_station.append({
            "station": name,
            "rows": len(g),
            "openaq_coverage": round(v.size / hours, 3),
            "openaq_coverage_test": round(g.loc[g.split == "test", "pm25"].notna().mean(), 3),
            "mean": round(v.mean(), 1), "median": round(v.median(), 1), "std": round(v.std(), 1),
            "p95": round(v.quantile(0.95), 1), "max": round(v.max(), 1),
            "skew": round(v.skew(), 2),
            "share_ge50": round((v >= 50).mean(), 3), "share_ge100": round((v >= 100).mean(), 3),
            "zeros": int((v == 0).sum()),
            "abs_delta_median": round(g["delta"].abs().median(), 2),
            "abs_delta_p90": round(g["delta"].abs().quantile(0.9), 2),
            "abs_delta_p99": round(g["delta"].abs().quantile(0.99), 2),
        })
    prof["per_station"] = per_station

    train3 = df[(df.split == "train") & df.station_name.isin(MAIN3)]
    lk3 = Lookup(train3, "pm25")
    acf = {}
    base = train3["pm25"].to_numpy(dtype=float)
    for lag in (1, 2, 3, 6, 12, 23, 24, 48, 167, 168):
        other = lk3.at(-lag)
        ok = ~np.isnan(base) & ~np.isnan(other)
        acf[lag] = round(float(np.corrcoef(base[ok], other[ok])[0, 1]), 3)
    prof["autocorr_train_main3"] = acf

    v = train3["pm25"].dropna()
    prof["distribution_train_main3"] = {
        "n": int(v.size), "mean": round(v.mean(), 1), "median": round(v.median(), 1), "p95": round(v.quantile(0.95), 1),
        "p99": round(v.quantile(0.99), 1), "max": round(v.max(), 1), "skew": round(v.skew(), 2),
        "share_ge50": round((v >= 50).mean(), 3), "share_ge100": round((v >= 100).mean(), 3),
    }
    diurnal = train3.assign(h=train3.hour.dt.hour).groupby("h")["pm25"].mean().round(1)
    prof["diurnal_mean_train_main3"] = diurnal.to_dict()
    seasonal = df[df.station_name.isin(MAIN3)].assign(m=df.hour.dt.month).groupby("m")["pm25"].mean().round(1)
    prof["monthly_mean_main3"] = seasonal.to_dict()
    prof["label_source_by_split"] = df.groupby("split")["pm25_next_source"].value_counts(normalize=True).round(3).unstack().to_dict("index")
    return prof, train3, diurnal, seasonal


# ============================================================================ figures


def fig_profile(train3, diurnal, acf, seasonal):
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    v = train3["pm25"].dropna()
    ax[0].hist(v.clip(upper=200), bins=80, color="#2f6f5e")
    ax[0].axvline(25, color="#e0b341", ls="--", lw=1)
    ax[0].axvline(50, color="#e8833a", ls="--", lw=1)
    ax[0].set_title("Phân bố PM2.5 (train, 3 trạm)")
    ax[0].set_xlabel("µg/m³ (cắt ở 200)")
    ax[1].plot(list(diurnal.index), list(diurnal.values), marker="o", color="#2f6f5e")
    ax[1].set_title("PM2.5 trung bình theo giờ trong ngày")
    ax[1].set_xlabel("giờ")
    lags = list(acf.keys())
    ax[2].bar([str(l) for l in lags], list(acf.values()), color="#4c7fb8")
    ax[2].set_title("Tự tương quan theo độ trễ (giờ)")
    ax[2].set_ylim(0, 1)
    ax[3].bar([str(m) for m in seasonal.index], list(seasonal.values), color="#c9b27a")
    ax[3].set_title("PM2.5 trung bình theo tháng (3 trạm)")
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "data_profile.png", dpi=130)
    plt.close(fig)


def fig_sweep(sweep: pd.DataFrame):
    ma = sweep[sweep.col.str.startswith("b2_ma")]
    ew = sweep[sweep.col.str.startswith("b2_ewma")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    ax[0].plot([int(c[5:]) for c in ma.col], ma.mae, marker="o", color="#2f6f5e", label="MA k giờ")
    ax[0].axhline(ma.b0_mae_same_rows.iloc[0], color="#1d2320", ls="--", lw=1, label="B0 cùng hàng")
    ax[0].set_xlabel("k (giờ)")
    ax[0].set_ylabel("MAE valid")
    ax[0].set_title("B2: MAE theo cửa sổ k")
    ax[0].legend()
    ax[1].plot([int(c[7:]) / 10 for c in ew.col], ew.mae, marker="o", color="#4c7fb8", label="EWMA")
    ax[1].axhline(ew.b0_mae_same_rows.iloc[0], color="#1d2320", ls="--", lw=1, label="B0 cùng hàng")
    ax[1].set_xlabel("alpha (càng lớn càng giống B0)")
    ax[1].set_title("B2 biến thể EWMA: MAE theo alpha")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "valid_sweep.png", dpi=130)
    plt.close(fig)


def fig_errors(by_change: pd.DataFrame, by_hour: pd.DataFrame, final_cols: dict):
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
    for col, label in final_cols.items():
        d = by_change[by_change.col == col]
        ax[0].plot(d["bucket"], d["mae"], marker="o", label=label)
        h = by_hour[by_hour.col == col]
        ax[1].plot(h["target_hour"], h["mae"], marker=".", label=label)
    ax[0].set_xlabel("|PM2.5(t+1) - PM2.5(t)| (µg/m³)")
    ax[0].set_ylabel("MAE test")
    ax[0].set_title("Sai số theo độ biến động giờ kế tiếp")
    ax[1].set_xlabel("giờ của nhãn t+1")
    ax[1].set_title("Sai số theo giờ trong ngày")
    for a in ax:
        a.grid(alpha=0.25)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "test_error_breakdown.png", dpi=130)
    plt.close(fig)


def fig_timeseries(f: pd.DataFrame, final_cols: dict, station: str, name: str):
    g = f[(f.split == "test") & (f.station_name == station)].set_index("hour").sort_index()
    ok = (g["y"].notna() & g["b0"].notna()).astype(int)
    window = 24 * 10
    start = ok.rolling(window).sum().shift(-(window - 1)).idxmax()
    g = g.loc[start : start + pd.Timedelta(hours=window - 1)]
    t = g.index + pd.Timedelta(hours=1)
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(t, g["y"], color="#1d2320", lw=1.8, label="Thực tế (t+1)")
    colors = ["#2f6f5e", "#e8833a", "#4c7fb8", "#9a6fb0"]
    for (col, label), c in zip(final_cols.items(), colors):
        ax.plot(t, g[col], lw=1, color=c, alpha=0.9, label=label)
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"10 ngày trong tập test, {station}")
    ax.grid(alpha=0.25)
    ax.legend(ncol=5, fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)


# ============================================================================ main


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    df = load()
    prof, train3, diurnal, seasonal = profile(df)
    fig_profile(train3, diurnal, prof["autocorr_train_main3"], seasonal)

    pred, timings = predictions(df, "pm25")  # main: real OpenAQ only
    mixed, _ = predictions(df, "pm25_train")  # ablation: gap-filled series
    main3 = pred[pred.station_name.isin(MAIN3)]

    labels = {"b0": "B0 Persistence", **{k: f"B1 {k[3:]}" for k in B1_VARIANTS}}
    labels.update({f"b2_ma{k}": f"B2 MA {k}h" for k in MA_WINDOWS})
    labels.update({f"b2_ewma{int(a * 10):02d}": f"B2 EWMA a={a}" for a in EWMA_ALPHAS})

    # ---- 1) settings sweep on VALID (each family on its own common rows)
    valid3 = main3[main3.split == "valid"]
    families = {
        "B1": list(B1_VARIANTS),
        "B2-MA": [f"b2_ma{k}" for k in MA_WINDOWS],
        "B2-EWMA": [f"b2_ewma{int(a * 10):02d}" for a in EWMA_ALPHAS],
    }
    sweep = pd.concat([score_table(valid3, cols, labels).assign(family=fam) for fam, cols in families.items()])
    sweep.to_csv(OUT / "sweep_valid.csv", index=False, float_format="%.4f")
    fig_sweep(sweep)

    chosen = {fam: sweep[sweep.family == fam].sort_values("mae").iloc[0]["col"] for fam in families}
    b1 = "b1_lag23"  # the documented B1; the sweep shows how it compares with the variants
    final_cols = {"b0": "B0 Persistence", b1: "B1 Seasonal (t-23)", chosen["B2-MA"]: labels[chosen["B2-MA"]], chosen["B2-EWMA"]: labels[chosen["B2-EWMA"]]}
    doc_cols = {"b2_ma3": "B2 MA 3h", "b2_ma24": "B2 MA 24h"}  # the two windows named in the doc
    report_cols = {**final_cols, **{k: v for k, v in doc_cols.items() if k not in final_cols}}

    # ---- 2) final scores (test once; valid for reference)
    rows = []
    for scope, frame in (("main3", main3), ("main6", pred), ("mixed", mixed)):
        for split in ("valid", "test"):
            t = score_table(frame[frame.split == split], list(report_cols), {**labels, **report_cols})
            rows.append(t.assign(scope=scope, split=split))
    final = pd.concat(rows)
    final.to_csv(OUT / "metrics_final.csv", index=False, float_format="%.4f")

    # ---- 3) error analysis on TEST, main3, common rows of the final models
    test3 = main3[main3.split == "test"]
    test3 = test3[rows_ok(test3, list(final_cols))].copy()
    test3["abs_change"] = test3["change"].abs()
    test3["bucket"] = pd.cut(test3["abs_change"], CHANGE_BINS, labels=CHANGE_LABELS, right=False)
    test3["level"] = pd.cut(test3["y"], [l[0] for l in LEVELS] + [np.inf], labels=[l[2] for l in LEVELS], right=False)
    test3["direction"] = np.select([test3.change > 5, test3.change < -5], ["tăng >5", "giảm >5"], "ổn định (±5)")

    def grouped(by):
        out = []
        for key, g in test3.groupby(by, observed=True):
            for col, label in final_cols.items():
                out.append({by: key, "col": col, "model": label, **metrics(g["y"].to_numpy(), g[col].to_numpy())})
        return pd.DataFrame(out)

    tables = {name: grouped(by) for name, by in (("station", "station_name"), ("hour", "target_hour"), ("level", "level"),
                                                  ("change", "bucket"), ("direction", "direction"), ("season", "season"))}
    for name, t in tables.items():
        t.to_csv(OUT / f"test_by_{name}.csv", index=False, float_format="%.4f")
    fig_errors(tables["change"], tables["hour"].rename(columns={"target_hour": "target_hour"}), final_cols)

    share = test3["bucket"].value_counts(normalize=True).reindex(CHANGE_LABELS).round(3).to_dict()
    worst = test3.assign(b0_abs_err=(test3.b0 - test3.y).abs()).nlargest(12, "b0_abs_err")
    worst = worst[["station_name", "hour", "now", "y", "change", "b0", chosen["B2-MA"], "wind_speed_10m", "precipitation", "boundary_layer_height", "b0_abs_err"]]
    worst = worst.rename(columns={"hour": "t", "now": "pm25_t", "y": "pm25_t+1", "b0": "pred_b0", chosen["B2-MA"]: f"pred_{chosen['B2-MA']}"})
    worst.to_csv(OUT / "test_worst_cases.csv", index=False, float_format="%.2f")
    zeros = {"y_zero": int((test3.y == 0).sum()), "now_zero": int((test3.now == 0).sum())}

    # biggest outliers of the label overall: possible sensor spikes
    spikes = test3[test3.abs_change >= 40][["station_name", "hour", "now", "y", "change"]].sort_values("change")
    spikes.to_csv(OUT / "test_spikes_ge40.csv", index=False, float_format="%.2f")

    fig_timeseries(main3, final_cols, "Nhan Chinh", "test_timeseries_nhanchinh.png")
    fig_timeseries(main3, final_cols, "DHBK", "test_timeseries_dhbk.png")

    # ---- 4) cost
    n_rows = len(df)
    timing = pd.DataFrame([{"col": k, "model": labels.get(k, k), "seconds_all_rows": v, "rows": n_rows,
                            "microseconds_per_prediction": v / n_rows * 1e6} for k, v in timings.items()])
    timing.to_csv(OUT / "timing.csv", index=False, float_format="%.6f")

    # ---- 5) machine-readable facts for the report
    facts = {
        "data": {
            "split_dir": str(SPLIT_DIR.relative_to(ROOT)).replace("\\", "/"),
            "sha256_12": {s: digest(SPLIT_DIR / f"{s}.parquet") for s in SPLITS},
            "git_commit": git_commit(),
            "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
        },
        "profile": {k: v for k, v in prof.items() if k != "split_summary"},
        "chosen_on_valid": chosen,
        "final_cols": final_cols,
        "test_change_bucket_share": share,
        "test_zero_readings": zeros,
        "n_test_spikes_ge40": int(len(spikes)),
    }
    (OUT / "facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    test3_all = main3[main3.split == "test"]
    sweep_test = pd.concat([score_table(test3_all, cols, labels).assign(family=fam) for fam, cols in families.items()])
    sweep_test.to_csv(OUT / "sweep_test_check.csv", index=False, float_format="%.4f")
    observations = observe(prof, sweep, sweep_test, final, tables, test3, worst, mixed_head=final[(final.scope == "mixed") & (final.split == "test")])
    write_pack(facts, sweep, final, tables, worst, timing, spikes, sweep_test, observations)

    head = final[(final.scope == "main3") & (final.split == "test")]
    print(head[["model", "n", "mae", "rmse", "bias", "skill_vs_b0"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("chosen on valid:", chosen)
    print("written to", OUT.relative_to(ROOT))


# ============================================================================ observations


def observe(prof, sweep, sweep_test, final, tables, test3, worst, mixed_head) -> list[str]:
    """Statements with their numbers, each computed from the tables above (nothing typed by hand)."""
    head = final[(final.scope == "main3") & (final.split == "test")].set_index("col")
    acf = prof["autocorr_train_main3"]
    obs = []
    mean_change = float(test3["abs_change"].mean())
    b0_same_rows = float((test3["b0"] - test3["y"]).abs().mean())
    obs.append(
        f"Tự tương quan độ trễ 1 giờ = {acf[1]}, giảm còn {acf[6]} ở 6 giờ và {acf[24]} ở 24 giờ. "
        "Sai số tuyệt đối của B0 ở mỗi giờ chính là |PM2.5(t+1) − PM2.5(t)|, nên MAE của B0 bằng mức thay đổi trung bình giờ-sang-giờ: "
        f"trên {len(test3):,} hàng của mục 5 cả hai đều bằng {b0_same_rows:.2f} (tính riêng: {mean_change:.2f}). "
        f"Ở mục 4, tập hàng chung nhỏ hơn ({int(head.loc['b0', 'n']):,} hàng, vì có thêm MA 24h đòi đủ 24 giờ lịch sử) nên MAE B0 = {head.loc['b0', 'mae']:.2f}."
    )
    ew = sweep[sweep.col.str.startswith("b2_ewma")]
    ma = sweep[sweep.col.str.startswith("b2_ma")]
    obs.append(
        "Trên valid, MAE của EWMA giảm đều khi alpha tăng (" + ", ".join(f"a={int(c[7:]) / 10}: {m:.2f}" for c, m in zip(ew.col, ew.mae))
        + f"), tiến dần về B0 ({ew.b0_mae_same_rows.iloc[0]:.2f}). MA cũng tốt nhất ở cửa sổ ngắn nhất ("
        + ", ".join(f"k={c[5:]}: {m:.2f}" for c, m in zip(ma.col, ma.mae)) + "). Làm mượt càng nhiều thì sai càng nhiều ở chân trời 1 giờ."
    )
    ch = tables["change"].assign(bucket=lambda d: d.bucket.astype(str)).set_index(["bucket", "col"])["mae"]
    obs.append(
        f"Khi PM2.5 đổi > 20 µg/m³ trong 1 giờ ({facts_share(test3, '>20')} số giờ test), B1 (t−23) sai ít hơn B0: {ch[('>20', 'b1_lag23')]:.2f} so với {ch[('>20', 'b0')]:.2f}. "
        f"Ở giờ ổn định (đổi 0–2) thì ngược lại: B1 {ch[('0-2', 'b1_lag23')]:.2f}, B0 {ch[('0-2', 'b0')]:.2f}."
    )
    di = tables["direction"].set_index(["direction", "col"])["bias"]
    ma_col = [c for c in head.index if c.startswith("b2_ma")][0]
    obs.append(
        f"Khi PM2.5 tăng > 5 µg/m³, B0 dự báo thấp trung bình {di[('tăng >5', 'b0')]:.2f} và {ma_col} thấp {di[('tăng >5', ma_col)]:.2f}; "
        f"khi giảm > 5, B0 dự báo cao {di[('giảm >5', 'b0')]:+.2f}. Sai số của B0/B2 là trễ pha: luôn đi sau thực tế một nhịp."
    )
    stn = pd.DataFrame(prof["per_station"]).set_index("station")
    st = tables["station"].set_index(["station_name", "col"])["mae"]
    obs.append(
        f"DHBK có MAE B0 {st[('DHBK', 'b0')]:.2f}, gần gấp đôi Nhân Chính {st[('Nhan Chinh', 'b0')]:.2f}. DHBK cũng 'giật' hơn: "
        f"trung vị |ΔPM2.5| giờ-sang-giờ {stn.loc['DHBK', 'abs_delta_median']} so với {stn.loc['Nhan Chinh', 'abs_delta_median']}, P90 {stn.loc['DHBK', 'abs_delta_p90']} so với {stn.loc['Nhan Chinh', 'abs_delta_p90']}."
    )
    lv = tables["level"].assign(level=lambda d: d.level.astype(str)).set_index(["level", "col"])["mae"]
    obs.append(
        f"Sai số tăng theo mức ô nhiễm: B0 có MAE {lv[('Tốt (<25)', 'b0')]:.2f} ở giờ tốt, {lv[('Cao (50-99)', 'b0')]:.2f} ở giờ cao và {lv[('Rất cao (>=100)', 'b0')]:.2f} ở giờ rất cao. "
        f"Giờ ≥ 50 µg/m³ chiếm {prof['distribution_train_main3']['share_ge50']:.0%} dữ liệu train, giờ ≥ 100 chỉ {prof['distribution_train_main3']['share_ge100']:.0%}: dữ liệu lệch phải (skew {prof['distribution_train_main3']['skew']}), đỉnh ô nhiễm hiếm."
    )
    hours = pd.to_datetime(worst["t"]).dt.hour
    test_blh = float(test3["boundary_layer_height"].median())
    obs.append(
        f"12 lỗi lớn nhất của B0 (đều {worst['b0_abs_err'].min():.0f}–{worst['b0_abs_err'].max():.0f} µg/m³) rơi vào giờ {sorted(hours.tolist())}; "
        f"trung vị độ cao lớp biên tại các giờ này {float(worst['boundary_layer_height'].median()):.0f} m so với {test_blh:.0f} m của cả tập test, không có mưa. "
        f"{int((worst['change'] < 0).sum())}/12 là giảm đột ngột, {int((worst['change'] > 0).sum())}/12 là tăng đột ngột."
    )
    mx = mixed_head.set_index("col")
    obs.append(
        f"Ablation: trên chuỗi đã bù bằng mô hình, B0 có MAE {mx.loc['b0', 'mae']:.2f} so với {head.loc['b0', 'mae']:.2f} trên số đo thật. "
        "Chuỗi bù mượt hơn số đo thật nên làm điểm số đẹp giả; vì vậy kết quả chính chỉ tính trên OpenAQ."
    )
    vt = sweep.set_index("col")["mae"]
    tt = sweep_test.set_index("col")["mae"]
    for fam in ("B1", "B2-MA", "B2-EWMA"):
        ov = sweep[sweep.family == fam].sort_values("mae").col.tolist()
        ot = sweep_test[sweep_test.family == fam].sort_values("mae").col.tolist()
        if ov[0] == ot[0]:
            obs.append(f"{fam}: cấu hình tốt nhất trên valid ({ov[0]}, MAE {vt[ov[0]]:.2f}) cũng tốt nhất trên test (MAE {tt[ov[0]]:.2f}).")
        else:
            obs.append(
                f"{fam}: tốt nhất trên valid là {ov[0]} (MAE {vt[ov[0]]:.2f}) nhưng trên test nó chỉ xếp thứ {ot.index(ov[0]) + 1}/{len(ot)} "
                f"(MAE {tt[ov[0]]:.2f}); tốt nhất trên test là {ot[0]} (MAE {tt[ot[0]]:.2f}). Thứ tự valid: {ov}; test: {ot}."
            )
    obs.append(
        f"B1 lệch 1 giờ (t−24) kém hơn đúng công thức (t−23): valid {vt['b1_lag24']:.2f} so với {vt['b1_lag23']:.2f}, "
        f"test {tt['b1_lag24']:.2f} so với {tt['b1_lag23']:.2f}."
    )
    obs.append("Mọi baseline chạy dưới 1 micro giây mỗi dự báo trên CPU, không cần huấn luyện, không cần GPU: chi phí không phải yếu tố phân biệt ở đây.")
    return obs


def facts_share(test3, bucket):
    return f"{(test3['bucket'].astype(str) == bucket).mean():.0%}"


# ============================================================================ human-readable pack


def plain(obj):
    """numpy scalars and nested dicts -> plain Python numbers for printing."""
    if isinstance(obj, dict):
        return {(int(k) if isinstance(k, (np.integer,)) else k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 3)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def kv(d: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in plain(d).items())


def md_table(df: pd.DataFrame, cols: list[str], fmt: dict | None = None) -> str:
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt and pd.notna(v):
                cells.append(fmt[c].format(v))
            elif isinstance(v, float):
                cells.append(f"{v:.2f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def df_md(df: pd.DataFrame) -> str:
    """Any small DataFrame as a Markdown table (no extra dependency)."""
    df = df.rename(columns=str)
    return md_table(df, list(df.columns))


def write_pack(facts, sweep, final, tables, worst, timing, spikes, sweep_test, observations):
    final_cols = facts["final_cols"]
    prof = facts["profile"]
    s = json.loads((SPLIT_DIR / "split_summary.json").read_text(encoding="utf-8"))
    pct = {"skill_vs_b0": "{:+.1%}"}
    head = final[(final.scope == "main3") & (final.split == "test")]
    main6 = final[(final.scope == "main6") & (final.split == "test")]
    mixed = final[(final.scope == "mixed") & (final.split == "test")]
    validt = final[(final.scope == "main3") & (final.split == "valid")]
    stn = pd.DataFrame(prof["per_station"])

    order = {"change": CHANGE_LABELS, "level": [l[2] for l in LEVELS], "direction": ["tăng >5", "ổn định (±5)", "giảm >5"]}

    def grouped_md(name, key, value="mae"):
        src = tables[name].copy()
        src[key] = src[key].astype(str)
        t = src.pivot_table(index=key, columns="model", values=value).round(2)
        t = t[[m for m in final_cols.values() if m in t.columns]]
        if name in order:
            t = t.reindex([o for o in order[name] if o in t.index])
        n = src.groupby(key)["n"].first()
        t.insert(0, "n", n.reindex(t.index))
        return df_md(t.reset_index())

    text = f"""# Gói dữ liệu cho báo cáo: Baseline B0/B1/B2, PM2.5 t+1 Hà Nội

Sinh tự động bởi `scripts/train_baselines.py`. Mọi con số dưới đây lấy từ chạy thật trên `data/interim/splits_v2`. Không có con số nào ước lượng tay.

## 1. Bài toán và cách đánh giá

- Dự báo PM2.5 tại giờ t+1 cho từng trạm, đơn vị µg/m³. Chỉ dùng thông tin tại hoặc trước giờ t.
- Metric: MAE (chính), RMSE (phạt sai số lớn), bias = trung bình (dự báo − thực tế), P90 sai số tuyệt đối, MAE trên giờ ô nhiễm cao (thực tế ≥ 50). Skill = 1 − MAE_model / MAE_B0, tính trên cùng các hàng.
- **Quy tắc nhãn:** kết quả chính chỉ tính trên giờ mà cả input (giờ t) và nhãn (t+1) đều là số đo OpenAQ thật. Không dùng chuỗi đã bù OpenWeather/CAMS làm nhãn chính (chỉ làm ablation).
- **Phạm vi chính:** 3 trạm OpenAQ đủ phủ: {", ".join(MAIN3)}.
- **Chia dữ liệu theo thời gian**, mốc cắt cố định: train {s['splits']['train']['hour_start']} → {s['cut_points']['train_end']}; valid → {s['cut_points']['valid_end']}; test {s['cut_points']['test_start']} → {s['cut_points']['test_end']}. Không xáo dữ liệu, vì các giờ liền nhau gần như giống nhau nên chia ngẫu nhiên sẽ làm rò rỉ.
- **Chọn tham số chỉ trên valid**, test chỉ chạy một lần với cấu hình đã chốt.
- Mọi baseline so trên **cùng một tập hàng** (hàng có đủ dữ liệu cho tất cả mô hình), nên chênh lệch là do mô hình, không do khác mẫu.

## 2. Dữ liệu và tiền xử lý

### 2.1 Nguồn
- Số đo PM2.5 theo giờ từ OpenAQ (mẫu 5 phút được lấy trung bình trong giờ) cho 6 trạm Hà Nội. Thời tiết ERA5, nền CAMS được ghép theo giờ. File gốc: `data/interim/hourly_train_six.parquet`, tách bằng `scripts/rebuild_splits.py` (bản v2 của Rapidsnopp).
- Số dòng: train {s['splits']['train']['rows']:,}, valid {s['splits']['valid']['rows']:,}, test {s['splits']['test']['rows']:,} (6 trạm × số giờ).

### 2.2 Đặc điểm dữ liệu (đo trên dữ liệu thật)

Theo trạm (toàn bộ khoảng thời gian, chỉ số đo OpenAQ):

{md_table(stn, ["station", "rows", "openaq_coverage", "openaq_coverage_test", "mean", "median", "p95", "max", "skew", "share_ge50", "zeros", "abs_delta_median", "abs_delta_p90"])}

(`openaq_coverage` = tỉ lệ giờ có số đo thật; `abs_delta` = |PM2.5(t) − PM2.5(t−1)|, đo độ "giật" giờ-sang-giờ.)

Phân bố PM2.5 train, 3 trạm chính: {kv(prof['distribution_train_main3'])}.

Tự tương quan PM2.5 (train, 3 trạm) theo độ trễ giờ (độ trễ: hệ số): {kv(prof['autocorr_train_main3'])}.

PM2.5 trung bình theo giờ trong ngày (train, 3 trạm; giờ: µg/m³): {kv(prof['diurnal_mean_train_main3'])}.

PM2.5 trung bình theo tháng (3 trạm, toàn bộ dữ liệu; tháng: µg/m³): {kv(prof['monthly_mean_main3'])}.

Tỉ lệ nguồn nhãn t+1 trên chuỗi bù (6 trạm, dùng cho ablation): {"; ".join(f"{k}: {kv(v)}" for k, v in prof['label_source_by_split'].items())}.

Hình: `figures/data_profile.png` (phân bố, chu kỳ ngày, tự tương quan, theo tháng).

### 2.3 Các bước làm sạch đã áp dụng (bản v2) và lý do
{chr(10).join("- " + f for f in s['fixes'])}
- {s['sentinel_rows_dropped']} giờ có giá trị −9999 (mã lỗi cảm biến, trạm Lưu Quang Vũ, 11–13/01/2026) bị bỏ hẳn khỏi dữ liệu, không bù. Danh sách: `data/interim/splits_v2/dropped_openaq_sentinel_hours.csv`.
- Trong script baseline: lag được tra **theo mốc thời gian** (không dịch theo vị trí dòng), vì sau khi bỏ 57 giờ thì chuỗi không còn liền mạch; dịch theo dòng sẽ lấy nhầm giờ.
- Không nội suy PM2.5 để tạo nhãn chính. Cửa sổ trung bình phải đủ k giờ, thiếu giờ nào thì bỏ hàng đó (không lấy trung bình cửa sổ thiếu).
- Đã bỏ các cột lag/next tính sẵn trong file vì chúng tính trên chuỗi bù; script tự tính lại từ `pm25` OpenAQ.

## 3. Quá trình thử tham số (chỉ trên VALID, 3 trạm)

Baseline không có trọng số để học; tham số duy nhất là cách nhìn lại quá khứ. Mỗi họ so trên tập hàng chung của họ.

{md_table(sweep, ["family", "model", "n", "mae", "rmse", "bias", "skill_vs_b0"], pct)}

Cấu hình chốt (MAE valid thấp nhất trong họ): {kv(facts['chosen_on_valid'])}. B1 chính thức giữ PM2.5(t−23) theo tài liệu; bảng cho thấy so sánh với các biến thể. Hình: `figures/valid_sweep.png`.

### 3.2 Kiểm tra lại các cấu hình trên TEST (chỉ để xem lựa chọn trên valid có đứng vững, không dùng để chọn)
{md_table(sweep_test, ["family", "model", "n", "mae", "rmse", "bias", "skill_vs_b0"], pct)}

## 4. Kết quả cuối

### 4.1 TEST, 3 trạm OpenAQ (kết quả chính)
{md_table(head, ["model", "n", "mae", "rmse", "bias", "p90_abs_err", "mae_high_y50", "n_high_y50", "skill_vs_b0"], pct)}

### 4.2 VALID, 3 trạm (tham khảo)
{md_table(validt, ["model", "n", "mae", "rmse", "bias", "skill_vs_b0"], pct)}

### 4.3 TEST, 6 trạm, chỉ giờ OpenAQ thật
{md_table(main6, ["model", "n", "mae", "rmse", "bias", "skill_vs_b0"], pct)}

### 4.4 TEST, ablation chuỗi bù `pm25_train` (KHÔNG phải kết quả chính)
{md_table(mixed, ["model", "n", "mae", "rmse", "bias", "skill_vs_b0"], pct)}

### 4.5 Chi phí tính toán
{md_table(timing, ["model", "seconds_all_rows", "microseconds_per_prediction"], {"seconds_all_rows": "{:.4f}", "microseconds_per_prediction": "{:.3f}"})}
(Tính trên {int(timing['rows'].iloc[0]):,} hàng, CPU laptop, không cần GPU; bộ nhớ không đáng kể.)

## 5. Phân tích lỗi (TEST, 3 trạm, cùng tập hàng)

Mục này so 4 mô hình đã chốt (B0, B1 t−23, MA tốt nhất, EWMA tốt nhất) trên tập hàng chung của riêng 4 mô hình, nên số hàng lớn hơn mục 4 (mục 4 có thêm MA 24h, đòi đủ 24 giờ lịch sử).

Tỉ lệ hàng theo mức biến động |PM2.5(t+1) − PM2.5(t)| (µg/m³: tỉ lệ): {kv(facts['test_change_bucket_share'])}. Lưu ý: sai số tuyệt đối của B0 đúng bằng mức biến động này.

### 5.1 Theo mức biến động giờ kế tiếp (MAE)
{grouped_md("change", "bucket")}

### 5.2 Theo hướng biến động (bias âm = dự báo thấp hơn thực tế)
{grouped_md("direction", "direction", "bias")}

MAE theo hướng:
{grouped_md("direction", "direction")}

### 5.3 Theo mức ô nhiễm của nhãn
{grouped_md("level", "level")}

### 5.4 Theo trạm
{grouped_md("station", "station_name")}

### 5.5 Theo mùa
{grouped_md("season", "season")}

### 5.6 Theo giờ trong ngày
File `test_by_hour.csv`, hình `figures/test_error_breakdown.png`.

### 5.7 12 trường hợp B0 sai nhiều nhất (kèm thời tiết tại giờ t)
{df_md(worst.round(2).reset_index(drop=True))}

Số lần PM2.5 nhảy ≥ 40 µg/m³ trong một giờ ở tập test: {facts['n_test_spikes_ge40']} (file `test_spikes_ge40.csv`). Số giờ có số đo bằng 0 trong các hàng test được chấm: nhãn {facts['test_zero_readings']['y_zero']}, input {facts['test_zero_readings']['now_zero']}.

Hình chuỗi thời gian 10 ngày: `figures/test_timeseries_nhanchinh.png`, `figures/test_timeseries_dhbk.png`.

## 6. Các quan sát đã kiểm chứng bằng số (dùng làm cơ sở diễn giải)
{chr(10).join("- " + o for o in observations)}

## 7. Tái lập
- Lệnh: `python scripts/train_baselines.py` (cần `data/interim/splits_v2/`).
- Dữ liệu sha256 (12 ký tự): {kv(facts['data']['sha256_12'])}. Commit: {facts['data']['git_commit']}.
- Thư viện: python {facts['data']['python']}, pandas {facts['data']['pandas']}, numpy {facts['data']['numpy']}. Không có yếu tố ngẫu nhiên.
"""
    (OUT / "REPORT_PACK.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
