# Benchmark foundation / time-series models trên PM2.5 Hà Nội

Branch: `experiment/foundation-ts-models`  
Dữ liệu: `data/interim/splits_v2/` (sau `scripts/rebuild_splits.py`)  
Script: `python -m scripts.foundation_ts.run_benchmark`

## Có chạy được không?

| Model | Loại | Chạy local? | Ghi chú cho bài toán này |
| --- | --- | --- | --- |
| TimesFM-3 | Foundation zero-shot | Có (HF `google/timesfm-3.0-pytorch`) | Hỗ trợ multivariate + covariate. Weight 3.0 là **non-commercial**. Máy CPU chậm. |
| Chronos-2 | Foundation zero-shot | Có (`pip install chronos-forecasting`) | Univariate / multivariate / covariate. Chạy được CPU. |
| Moirai 2.0 | Foundation zero-shot | Có (`uni2ts`, `Salesforce/moirai-2.0-R-small`) | Zero-shot qua GluonTS. |
| TimeGPT | Foundation API | Có nếu có `TIMEGPT_API_KEY` | Cloud Nixtla; không có weight local. |
| PatchTST | Train-from-scratch | Có (`neuralforecast`) | Không phải FM; fit trên train split. |
| iTransformer | Train-from-scratch | Có (`neuralforecast`) | Không phải FM; fit trên train. |
| DLinear | Train-from-scratch | Có (`neuralforecast`) | Nhẹ, baseline DL tốt. |
| B0 / B1 | Baseline | Luôn có | B0 = PM(t); B1 = PM(t−23) từ cột `b1_seasonal`. |

**Kết luận:** cả 7 mô hình đều có đường chạy để so với mô hình hiện tại (Ridge / LightGBM). Foundation chạy **zero-shot rolling 1-step**; PatchTST / iTransformer / DLinear **train trên train rồi dự báo valid/test**. TimeGPT chỉ chạy khi điền khóa API.

## Protocol công bằng

1. Horizon: **1 giờ** (`prediction_length=1`), khớp `pm25_next`.
2. Context: mặc định **168 giờ** (7 ngày) lịch sử trước giờ t.
3. Nhãn chính: chỉ giờ có `pm25_source == "openaq"` và `pm25_next_source == "openaq"`, giá trị ≥ 0.
4. Không đưa `pm25_next` hay bất kỳ giá trị tương lai vào context.
5. Covariate (nếu model hỗ trợ): chỉ feature đã biết tại t — `wind_speed_10m`, `temperature_2m`, `relative_humidity_2m`, `cams_pm25`, lịch. Không dùng giá trị giờ t+1.
6. Metric: MAE, RMSE (µg/m³), skill vs B0 trên **cùng mask**.
7. Chia thời gian giữ nguyên `splits_v2` (train / valid / test).

## Cài đặt theo nhóm

```bash
# Luôn cần
pip install -r requirements.txt

# Baseline + NeuralForecast (DLinear, PatchTST, iTransformer)
pip install -r requirements-foundation-core.txt

# Foundation nặng (tải weight HF)
pip install -r requirements-foundation-extra.txt

# TimeGPT
# điền TIMEGPT_API_KEY vào .env rồi: pip install nixtla
```

## Chạy

```bash
# Chỉ baseline + (nếu có) neuralforecast
python -m scripts.foundation_ts.run_benchmark --models b0,b1,dlinear --split test

# Smoke trên 200 giờ test (CPU)
python -m scripts.foundation_ts.run_benchmark --models b0,b1,chronos2 --split test --max-rows 200

# Đầy đủ khi đã cài extra
python -m scripts.foundation_ts.run_benchmark --models b0,b1,dlinear,patchtst,itransformer,chronos2,timesfm3,moirai2 --split test
```

Báo cáo: `reports/foundation-ts/summary.json` và `metrics.csv`.

## So với mô hình hiện tại

| Nhóm | Cách so |
| --- | --- |
| Persistence / seasonal | Cùng script (`b0`, `b1`) |
| V1 Ridge / V2 LightGBM | Chạy pipeline `feature/v1-linear-v2-lightgbm` trên `splits_v2`, rồi ghép MAE vào cùng bảng |
| Foundation | Zero-shot trên chuỗi OpenAQ; không fine-tune mặc định |
| PatchTST / iTransformer / DLinear | Train local trên train split, early-stop bằng valid nếu hỗ trợ |

Không so raw MAE với paper Bắc Kinh/Delhi: khác số trạm, bước thời gian và định nghĩa sudden change.
