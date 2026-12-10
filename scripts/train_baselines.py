"""Baseline B0 / B1 / B2 cho bai toan PM2.5 t+1 (docs/mo-hinh-va-quy-trinh-train.md, muc 3.1-3.3).

Cac baseline khong co tham so de fit, nen khong "train": chi tinh du bao tu chuoi PM2.5 qua khu
va cham diem tren cung mot tap hang cho moi mo hinh.

    B0  Persistence          y_hat(t+1) = PM2.5(t)
    B1  Seasonal persistence y_hat(t+1) = PM2.5(t-23)      (cung gio hom qua cua gio t+1)
    B2  Moving average       y_hat(t+1) = mean(PM2.5(t-k+1 .. t)),  k = 3 va 24

Chay:  python scripts/train_baselines.py
Dau ra: reports/models/  (metrics_*.csv, baselines.md, baselines_timeseries.png)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "interim" / "splits"
OUT_DIR = ROOT / "reports" / "models"

SPLITS = ("train", "valid", "test")
EVAL_SPLITS = ("valid", "test")  # baseline khong fit, nen train chi dung lam lich su cho lag
DRY_MONTHS = {11, 12, 1, 2, 3, 4}

# ten hien thi -> cot du bao
MODELS = {
    "B0 Persistence": "b0",
    "B1 Seasonal (t-23)": "b1",
    "B2 MA 3h": "b2_3h",
    "B2 MA 24h": "b2_24h",
}

SCOPE_NOTES = {
    "main3": "Chinh: 3 tram OpenAQ day du (Nhan Chinh, DHBK, OceanPark); input va nhan deu la so do OpenAQ that",
    "main6": "Phu: ca 6 tram, chi giu gio ma input va nhan deu la OpenAQ that",
    "mixed": "Ablation: chuoi pm25_train da bu OpenWeather/CAMS (KHONG phai ket qua chinh thuc)",
}


# --------------------------------------------------------------------------- du lieu


def load_series() -> tuple[pd.DataFrame, int]:
    """Ghep train+valid+test theo thoi gian de lag/rolling o dau valid/test nhin duoc qua khu that."""
    frames = [pd.read_parquet(SPLIT_DIR / f"{s}.parquet") for s in SPLITS]
    cols = ["location_id", "station_name", "hour", "split", "in_train", "pm25", "pm25_train", "pm25_source"]
    df = pd.concat([f[cols] for f in frames], ignore_index=True).sort_values(["location_id", "hour"])
    df = df.reset_index(drop=True)

    if df.duplicated(["location_id", "hour"]).any():
        raise ValueError("Co dong trung (location_id, hour)")
    # shift/rolling theo vi tri chi dung duoc khi luoi gio lien tuc, nen kiem tra ro rang
    for loc, g in df.groupby("location_id"):
        gaps = g["hour"].diff().dropna().dt.total_seconds().div(3600)
        if not (gaps == 1).all():
            raise ValueError(f"Tram {loc} khong co luoi gio lien tuc")

    # PM2.5 am la ma loi cua cam bien (vd -9999), khong phai nong do that
    negative = int(((df["pm25"] < 0) | (df["pm25_train"] < 0)).sum())
    for col in ("pm25", "pm25_train"):
        df.loc[df[col] < 0, col] = np.nan
    return df, negative


def add_baselines(df: pd.DataFrame, base_col: str) -> pd.DataFrame:
    """Them nhan y (PM2.5 tai t+1) va du bao B0/B1/B2 tu `base_col`. Chi dung thong tin <= t."""
    out = df[["location_id", "station_name", "hour", "split", "in_train", "pm25_source"]].copy()
    s = df.groupby("location_id")[base_col]
    out["y"] = s.shift(-1)
    out["b0"] = df[base_col]
    out["b1"] = s.shift(23)
    out["b2_3h"] = s.transform(lambda x: x.rolling(3, min_periods=3).mean())
    out["b2_24h"] = s.transform(lambda x: x.rolling(24, min_periods=24).mean())
    target = out["hour"] + pd.Timedelta(hours=1)
    out["target_hour"] = target.dt.hour
    out["season"] = np.where(target.dt.month.isin(DRY_MONTHS), "kho (11-4)", "mua (5-10)")
    return out


def build_scopes(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    openaq = add_baselines(df, "pm25")
    return {
        "main3": openaq[openaq["in_train"]].copy(),
        "main6": openaq,
        "mixed": add_baselines(df, "pm25_train"),
    }


# --------------------------------------------------------------------------- do luong


def score(y: pd.Series, p: pd.Series) -> tuple[float, float]:
    err = p.to_numpy() - y.to_numpy()
    return float(np.abs(err).mean()), float(np.sqrt((err**2).mean()))


def row_masks(f: pd.DataFrame, kind: str) -> dict[str, pd.Series]:
    """own: moi mo hinh dung moi hang no tinh duoc (va co B0 de so cung hang). common: giao cua moi mo hinh."""
    has_y = f["y"].notna()
    common = has_y & f[list(MODELS.values())].notna().all(axis=1)
    return {
        col: (common if kind == "common" else has_y & f[col].notna() & f["b0"].notna())
        for col in MODELS.values()
    }


def evaluate(scope: str, f: pd.DataFrame, split: str, kind: str) -> list[dict]:
    f = f[f["split"] == split]
    masks = row_masks(f, kind)
    rows = []
    for name, col in MODELS.items():
        sub = f[masks[col]]
        if sub.empty:
            rows.append(dict(scope=scope, split=split, mask=kind, model=name, n=0))
            continue
        mae, rmse = score(sub["y"], sub[col])
        b0_mae, b0_rmse = score(sub["y"], sub["b0"])
        rows.append(
            dict(
                scope=scope, split=split, mask=kind, model=name, n=len(sub),
                mae=mae, rmse=rmse, b0_mae=b0_mae, b0_rmse=b0_rmse, skill_vs_b0=1 - mae / b0_mae,
            )
        )
    return rows


def evaluate_grouped(scope: str, f: pd.DataFrame, split: str, by: str) -> list[dict]:
    """MAE/RMSE theo nhom (tram / gio / mua), tren tap hang chung de cac mo hinh so sanh duoc."""
    f = f[f["split"] == split]
    common = row_masks(f, "common")["b0"]
    f = f[common]
    rows = []
    for key, g in f.groupby(by, observed=True):
        b0_mae, _ = score(g["y"], g["b0"])
        for name, col in MODELS.items():
            mae, rmse = score(g["y"], g[col])
            rows.append(
                {"scope": scope, "split": split, by: key, "model": name, "n": len(g),
                 "mae": mae, "rmse": rmse, "skill_vs_b0": 1 - mae / b0_mae if b0_mae else np.nan}
            )
    return rows


# --------------------------------------------------------------------------- bao cao


def fmt_table(frame: pd.DataFrame) -> str:
    lines = ["| Model | n | MAE | RMSE | Skill vs B0 |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in frame.itertuples():
        if r.n == 0:
            lines.append(f"| {r.model} | 0 | - | - | - |")
        else:
            lines.append(f"| {r.model} | {r.n:,} | {r.mae:.2f} | {r.rmse:.2f} | {r.skill_vs_b0:+.1%} |")
    return "\n".join(lines)


def file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - chi la thong tin phu
        return "unknown"


def write_report(metrics: pd.DataFrame, by_station: pd.DataFrame, scopes: dict, negative: int, path: Path) -> None:
    summary = json.loads((SPLIT_DIR / "split_summary.json").read_text(encoding="utf-8"))
    cuts = summary["cut_points"]

    def table(scope: str, split: str, kind: str) -> str:
        sel = metrics[(metrics.scope == scope) & (metrics.split == split) & (metrics["mask"] == kind)]
        return fmt_table(sel)

    test_mixed = scopes["mixed"]
    test_mixed = test_mixed[test_mixed["split"] == "test"]
    share = test_mixed["pm25_source"].value_counts(normalize=True)
    share_txt = ", ".join(f"{k} {v:.0%}" for k, v in share.items())

    st = by_station[(by_station.scope == "main6") & (by_station.split == "test")]
    st = st[st.model == "B0 Persistence"][["station_name", "n", "mae", "rmse"]]
    st_lines = ["| Trạm | n (test) | B0 MAE | B0 RMSE |", "| --- | ---: | ---: | ---: |"]
    for r in st.itertuples():
        st_lines.append(f"| {r.station_name} | {r.n:,} | {r.mae:.2f} | {r.rmse:.2f} |")

    n3 = metrics[(metrics.scope == "main3") & (metrics.split == "test") & (metrics["mask"] == "common") & (metrics.model == "B0 Persistence")].n.iloc[0]
    n6 = metrics[(metrics.scope == "main6") & (metrics.split == "test") & (metrics["mask"] == "common") & (metrics.model == "B0 Persistence")].n.iloc[0]
    six_note = (
        "Bảng này trùng bảng chính: ba trạm còn lại không còn hàng nào sau khi yêu cầu đủ 24 giờ OpenAQ liên tục cho B2-24h."
        if n3 == n6
        else f"Thêm {n6 - n3:,} hàng so với bảng chính nhờ các trạm thưa."
    )

    text = f"""# Baseline B0 / B1 / B2 — PM2.5 t+1 Hà Nội

Sinh tự động bởi `scripts/train_baselines.py`. Công thức theo `docs/mo-hinh-va-quy-trinh-train.md` mục 3.1–3.3.
Đơn vị µg/m³. Skill = 1 − MAE / MAE_B0, tính trên **cùng các hàng** với B0.

| Baseline | Công thức |
| --- | --- |
| B0 Persistence | ŷ(t+1) = PM2.5(t) |
| B1 Seasonal | ŷ(t+1) = PM2.5(t−23), tức cùng giờ hôm qua của giờ t+1 |
| B2 MA 3h / 24h | ŷ(t+1) = trung bình PM2.5(t−k+1 … t), cửa sổ đủ k giờ (không dùng cửa sổ thiếu) |

## Kết quả chính — tập test, 3 trạm OpenAQ (Nhân Chính, ĐHBK, OceanPark)

Test: {cuts['test_start']} → {cuts['test_end']}. Chỉ giữ giờ mà **input và nhãn đều là số đo OpenAQ thật**.

**Cùng một tập hàng cho mọi baseline** (hàng có đủ B0, B1, B2-3h, B2-24h):

{table('main3', 'test', 'common')}

**Mỗi baseline dùng mọi hàng mà nó tính được** (B0 trên cùng hàng với baseline đó):

{table('main3', 'test', 'own')}

## Phụ — 6 trạm, chỉ giờ OpenAQ thật (test)

{table('main6', 'test', 'common')}

B0 theo trạm (test, tập hàng chung):

{chr(10).join(st_lines)}

{six_note} Nguyễn Văn Cừ không có số đo OpenAQ nào trong khoảng test (trạm ngừng báo từ 2026-07-15), Lưu Quang Vũ và Minh Khai rất thưa.

## Ablation — chuỗi mixed `pm25_train` (không phải kết quả chính thức)

Nguồn nhãn trên tập test mixed: {share_txt}. Chuỗi đã bù bằng mô hình OpenWeather/CAMS nên sai số thường đẹp hơn thực tế.

{table('mixed', 'test', 'common')}

## Tham khảo — tập valid, 3 trạm OpenAQ

{table('main3', 'valid', 'common')}

## Ghi chú dữ liệu

- Cột `pm25_lag1`, `pm25_lag24`, `pm25_next` trong file split được tính trên chuỗi **mixed** (`pm25_train`). Cột `pm25_roll_*` tính trên OpenAQ thô nhưng cho phép cửa sổ thiếu (`min_periods=1`). Script này **tính lại** mọi thứ từ chuỗi `pm25` OpenAQ thô để baseline chính đúng quy tắc “nhãn là OpenAQ”.
- B1 theo đúng tài liệu dùng PM2.5(t−23). Cột `pm25_lag24` của file split là PM2.5(t−24), khác 1 giờ, nên không dùng trực tiếp cho B1.
- Trạm Lưu Quang Vũ có {negative} giá trị PM2.5 = −9999 (mã lỗi cảm biến) trong tập train. Script coi mọi giá trị âm là thiếu. Chúng không nằm trong valid/test.
- Lag/rolling được tính trên chuỗi ghép train+valid+test theo từng trạm, chỉ nhìn về quá khứ, nên không rò rỉ tương lai.
- Hàng thuộc split theo giờ t (giống file split gốc), nên giờ cuối của valid có nhãn rơi vào giờ đầu test.

## Tái lập

- Commit: `{git_commit()}`
- Dữ liệu (sha256, 12 ký tự đầu): train `{file_digest(SPLIT_DIR / 'train.parquet')}`, valid `{file_digest(SPLIT_DIR / 'valid.parquet')}`, test `{file_digest(SPLIT_DIR / 'test.parquet')}`
- Mốc cắt: train đến {cuts['train_end']}, valid đến {cuts['valid_end']}, test từ {cuts['test_start']}
- Thư viện: python {sys.version.split()[0]}, pandas {pd.__version__}, numpy {np.__version__}
- Không có yếu tố ngẫu nhiên.

Hình: `baselines_timeseries.png`. Chi tiết số: `metrics_test.csv`, `metrics_valid.csv`, `metrics_by_station.csv`, `metrics_by_hour.csv`, `metrics_by_season.csv`.
"""
    path.write_text(text, encoding="utf-8")


def plot_timeseries(frame: pd.DataFrame, station: str | None, path: Path) -> str:
    """Hai tuan test cua mot tram: nhan that va cac baseline. Khoang trong = thieu so do OpenAQ."""
    test = frame[frame["split"] == "test"]
    if station is None:  # tram OpenAQ co nhieu cap (t, t+1) nhat trong test
        station = test.assign(ok=test["y"].notna() & test["b0"].notna()).groupby("station_name")["ok"].sum().idxmax()
    g = test[test["station_name"] == station].set_index("hour").sort_index()
    ok = (g["y"].notna() & g["b0"].notna()).astype(int)
    window = 24 * 14
    start = ok.rolling(window).sum().shift(-(window - 1)).idxmax()
    g = g.loc[start : start + pd.Timedelta(hours=window - 1)]
    t = g.index + pd.Timedelta(hours=1)  # truc thoi gian cua nhan (gio t+1)

    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.plot(t, g["y"], color="#1d2320", lw=1.8, label="Thực tế (t+1)")
    ax.plot(t, g["b0"], color="#2f6f5e", lw=1.1, label="B0 Persistence")
    ax.plot(t, g["b1"], color="#e8833a", lw=1.0, alpha=0.85, label="B1 Seasonal (t−23)")
    ax.plot(t, g["b2_3h"], color="#4c7fb8", lw=1.0, alpha=0.85, label="B2 MA 3h")
    ax.set_ylabel("PM2.5 (µg/m³)")
    ax.set_title(f"Baseline vs thực tế, {station}, 14 ngày trong tập test")
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, loc="upper center", frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return station


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--station", help="Ten tram ve hinh (mac dinh: tram nhieu so do nhat trong test)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, negative = load_series()
    scopes = build_scopes(df)

    metrics, by_station, by_hour, by_season = [], [], [], []
    for scope, frame in scopes.items():
        for split in EVAL_SPLITS:
            for kind in ("common", "own"):
                metrics += evaluate(scope, frame, split, kind)
            by_station += evaluate_grouped(scope, frame, split, "station_name")
            by_hour += evaluate_grouped(scope, frame, split, "target_hour")
            by_season += evaluate_grouped(scope, frame, split, "season")

    metrics = pd.DataFrame(metrics)
    by_station = pd.DataFrame(by_station)
    for split in EVAL_SPLITS:
        metrics[metrics.split == split].to_csv(OUT_DIR / f"metrics_{split}.csv", index=False, float_format="%.4f")
    by_station.to_csv(OUT_DIR / "metrics_by_station.csv", index=False, float_format="%.4f")
    pd.DataFrame(by_hour).to_csv(OUT_DIR / "metrics_by_hour.csv", index=False, float_format="%.4f")
    pd.DataFrame(by_season).to_csv(OUT_DIR / "metrics_by_season.csv", index=False, float_format="%.4f")

    station = plot_timeseries(scopes["main6"], args.station, OUT_DIR / "baselines_timeseries.png")
    write_report(metrics, by_station, scopes, negative, OUT_DIR / "baselines.md")

    print(f"PM2.5 am (ma loi) da loai: {negative} dong")
    for scope in ("main3", "main6", "mixed"):
        print(f"\n[{scope}] {SCOPE_NOTES[scope]}")
        sel = metrics[(metrics.scope == scope) & (metrics.split == "test") & (metrics["mask"] == "common")]
        print(sel[["model", "n", "mae", "rmse", "skill_vs_b0"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nHinh ve tram: {station}")
    print(f"Da ghi: {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
