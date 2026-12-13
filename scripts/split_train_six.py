"""Merge 6-station hourly rows and time-split train / validation / test (70 / 15 / 15).

Uses shared chronological cut points on unique local hours so every station
sees the same split dates (no random shuffle).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
SPLITS = INTERIM / "splits"
REPORTS = ROOT / "reports" / "train_six"
TZ = "Asia/Ho_Chi_Minh"
TRAIN_RATIO = 0.70
VALID_RATIO = 0.15


def assign_split(hour: pd.Series, train_end: pd.Timestamp, valid_end: pd.Timestamp) -> pd.Series:
    out = pd.Series("test", index=hour.index, dtype="object")
    out.loc[hour <= train_end] = "train"
    out.loc[(hour > train_end) & (hour <= valid_end)] = "valid"
    return out


def main() -> None:
    hours = pd.read_parquet(INTERIM / "hourly_train_six.parquet")
    hours["hour"] = pd.to_datetime(hours["hour"], utc=True).dt.tz_convert(TZ)
    if "time_utc" in hours.columns:
        hours["time_utc"] = pd.to_datetime(hours["time_utc"], utc=True)

    stations = pd.read_csv(INTERIM / "stations_train_six.csv")
    name_map = stations.set_index("location_id")["name"].to_dict()
    hours["station_name"] = hours["location_id"].map(name_map)

    unique_hours = pd.Series(sorted(hours["hour"].unique()))
    n = len(unique_hours)
    if n < 3:
        raise SystemExit(f"Need at least 3 unique hours to split; got {n}")

    n_train = int(n * TRAIN_RATIO)
    n_valid = int(n * VALID_RATIO)
    # Remainder goes to test so ratios sum to 100% of unique hours.
    n_test = n - n_train - n_valid
    if min(n_train, n_valid, n_test) < 1:
        raise SystemExit(f"Degenerate split on {n} hours: train={n_train} valid={n_valid} test={n_test}")

    train_end = unique_hours.iloc[n_train - 1]
    valid_end = unique_hours.iloc[n_train + n_valid - 1]
    test_start = unique_hours.iloc[n_train + n_valid]
    test_end = unique_hours.iloc[-1]

    hours = hours.sort_values(["hour", "location_id"]).reset_index(drop=True)
    hours["split"] = assign_split(hours["hour"], train_end, valid_end)

    train = hours.loc[hours["split"] == "train"].copy()
    valid = hours.loc[hours["split"] == "valid"].copy()
    test = hours.loc[hours["split"] == "test"].copy()

    SPLITS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    hours.to_parquet(INTERIM / "hourly_train_six_split.parquet", index=False)
    train.to_parquet(SPLITS / "train.parquet", index=False)
    valid.to_parquet(SPLITS / "valid.parquet", index=False)
    test.to_parquet(SPLITS / "test.parquet", index=False)

    def block_stats(frame: pd.DataFrame) -> dict:
        return {
            "rows": int(len(frame)),
            "stations": int(frame["location_id"].nunique()),
            "unique_hours": int(frame["hour"].nunique()),
            "hour_start": str(frame["hour"].min()) if len(frame) else None,
            "hour_end": str(frame["hour"].max()) if len(frame) else None,
            "model_v1_ok": int(frame["model_v1_ok"].sum()) if "model_v1_ok" in frame.columns else None,
            "pm25_source": frame["pm25_source"].value_counts(dropna=False).to_dict()
            if "pm25_source" in frame.columns
            else {},
            "rows_by_station": (
                frame.groupby(["location_id", "station_name"], dropna=False)
                .size()
                .reset_index(name="rows")
                .to_dict(orient="records")
            ),
        }

    summary = {
        "source": "data/interim/hourly_train_six.parquet",
        "method": "time_ordered_unique_hours",
        "ratios": {"train": TRAIN_RATIO, "valid": VALID_RATIO, "test": round(1 - TRAIN_RATIO - VALID_RATIO, 2)},
        "unique_hours_total": n,
        "unique_hours_by_split": {"train": n_train, "valid": n_valid, "test": n_test},
        "cut_points": {
            "train_end": str(train_end),
            "valid_end": str(valid_end),
            "test_start": str(test_start),
            "test_end": str(test_end),
        },
        "outputs": {
            "combined": "data/interim/hourly_train_six_split.parquet",
            "train": "data/interim/splits/train.parquet",
            "valid": "data/interim/splits/valid.parquet",
            "test": "data/interim/splits/test.parquet",
        },
        "splits": {
            "train": block_stats(train),
            "valid": block_stats(valid),
            "test": block_stats(test),
        },
    }

    (SPLITS / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# Split train six — 70 / 15 / 15 theo thời gian",
        "",
        f"- Nguồn: `{summary['source']}` (6 trạm đã gộp)",
        f"- Cách chia: sắp xếp **giờ địa phương** tăng dần, cắt chung mọi trạm",
        f"- Tỉ lệ giờ duy nhất: train {n_train}/{n} · valid {n_valid}/{n} · test {n_test}/{n}",
        "",
        "## Mốc cắt",
        "",
        f"- Train: `{unique_hours.iloc[0]}` → `{train_end}`",
        f"- Valid: `{unique_hours.iloc[n_train]}` → `{valid_end}`",
        f"- Test: `{test_start}` → `{test_end}`",
        "",
        "## Số dòng",
        "",
        "| Tập | Dòng | Giờ duy nhất | model_v1_ok | Bắt đầu | Kết thúc |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for name in ("train", "valid", "test"):
        s = summary["splits"][name]
        lines.append(
            f"| {name} | {s['rows']} | {s['unique_hours']} | {s['model_v1_ok']} "
            f"| {s['hour_start']} | {s['hour_end']} |"
        )

    lines.extend(
        [
            "",
            "## File",
            "",
            f"- Combined + cột `split`: `{summary['outputs']['combined']}`",
            f"- `{summary['outputs']['train']}`",
            f"- `{summary['outputs']['valid']}`",
            f"- `{summary['outputs']['test']}`",
            f"- JSON: `data/interim/splits/split_summary.json`",
            "",
        ]
    )
    (REPORTS / "split-70-15-15.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps(summary["cut_points"], ensure_ascii=False, indent=2))
    for name in ("train", "valid", "test"):
        s = summary["splits"][name]
        print(f"{name}: rows={s['rows']} hours={s['unique_hours']} model_v1_ok={s['model_v1_ok']}")
    print(f"wrote {SPLITS}")
    print(f"wrote {REPORTS / 'split-70-15-15.md'}")


if __name__ == "__main__":
    main()
