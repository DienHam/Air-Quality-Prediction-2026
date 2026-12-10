# Báo cáo Foundation Models & Experiments — PM2.5 Hà Nội

Ngày tổng hợp: 2026-12-09  
Nguồn chính: `reports/foundation-ts/`, `docs/foundation-ts-benchmark.md`, `scripts/foundation_ts/`  
Branch thí nghiệm gốc: `experiment/foundation-ts-models`

## 1. Mục tiêu

So sánh các mô hình time-series foundation (zero-shot) và neural train-from-scratch với baseline persistence trên bài toán **dự báo PM2.5 giờ tới (t+1)** tại các trạm OpenAQ Hà Nội, dùng cùng protocol và cùng tập đánh giá.

## 2. Protocol thí nghiệm

| Hạng mục | Thiết lập |
| --- | --- |
| Horizon | 1 giờ (`prediction_length=1`), khớp `pm25_next` |
| Context | 168 giờ (7 ngày) lịch sử trước giờ t |
| Split | `data/interim/splits_v2/` (train / valid / test) |
| Nhãn chính | Chỉ giờ `pm25_source == openaq` và `pm25_next_source == openaq`, giá trị ≥ 0 |
| Metric | MAE, RMSE (µg/m³), skill vs B0 = `1 − MAE/MAE_B0` trên cùng mask |
| Script | `python -m scripts.foundation_ts.run_benchmark` |
| Artifact | `reports/foundation-ts/preds_<model>_test.csv`, `metrics.csv`, `summary.json` |

Không đưa `pm25_next` hay giá trị tương lai vào context. Covariate (nếu model hỗ trợ) chỉ dùng feature đã biết tại t.

## 3. Catalog mô hình

### 3.1 Foundation zero-shot

| Model | Adapter / weight | Trạng thái trong repo |
| --- | --- | --- |
| **TimesFM-3** | `google/timesfm-3.0-pytorch` (HF), non-commercial | Đã chạy full test (n=4424) |
| **Chronos-2** | `amazon/chronos-2` qua `chronos-forecasting` | Đã chạy full test (n=4424) |
| **Moirai 2.0** | `Salesforce/moirai-2.0-R-small` + GluonTS (`moirai_rolling.py`) | Có code; **chưa có** file preds trong `reports/foundation-ts/` |
| **TimeGPT** | Nixtla API (`TIMEGPT_API_KEY`) | Có adapter; **chưa chạy** (cần API key) |

### 3.2 Neural train-from-scratch (NeuralForecast)

| Model | Cách chạy | Trạng thái |
| --- | --- | --- |
| **PatchTST** | Fit trên train, `input_size=168`, `max_steps` mặc định 100 | Đã chạy full test |
| **DLinear** | Cùng pipeline NeuralForecast | Đã chạy full test |
| **iTransformer** | Cùng pipeline NeuralForecast | File preds **rỗng** (n=0) — train/eval thất bại hoặc bị skip |

### 3.3 Baseline đối chiếu trong cùng benchmark

| Model | Công thức | Trạng thái |
| --- | --- | --- |
| **B0 Persistence** | ŷ(t+1) = PM2.5(t) | Đã chạy |
| **B1 Seasonal** | ŷ(t+1) = PM2.5(t−23) | Đã chạy |

## 4. Kết quả test (OpenAQ-strict, n=4424)

Tính lại từ `preds_*_test.csv` ngày 2026-12-09:

| Hạng | Model | Loại | MAE | RMSE | Skill vs B0 |
| ---: | --- | --- | ---: | ---: | ---: |
| 1 | **TimesFM-3** | Foundation ZS | **5.71** | **8.28** | **+0.275** |
| 2 | Chronos-2 | Foundation ZS | 5.81 | 8.41 | +0.262 |
| 3 | DLinear† | Train NF | 6.04 | 8.62 | +0.233 |
| 4 | iTransformer† | Train NF | 6.08 | 8.63 | +0.228 |
| 5 | PatchTST | Train NF | 6.20 | 8.80 | +0.213 |
| 6 | B0 Persistence | Baseline | 7.87 | 11.19 | 0.000 |
| 7 | B1 Seasonal | Baseline | 15.42 | 21.27 | −0.958 |

† Sau tối ưu `max_steps=800`. Phân tích từng thuật toán + giải thích metric: `docs/foundation-models-metric-comparison.md`.

**Đọc nhanh**

- Hai foundation zero-shot (**TimesFM-3**, **Chronos-2**) đứng đầu, cải thiện ~26–28% MAE so với B0.
- **PatchTST** gần foundation nhưng vẫn kém TimesFM/Chronos ~0.4–0.5 µg/m³ MAE.
- **DLinear** với budget train ngắn (`max_steps≈100`) kém B0 rõ — không phải kết luận kiến trúc xấu, mà experiment hiện tại under-trained / cấu hình chưa tối.
- **iTransformer** chưa có kết quả hợp lệ trong artifact.

## 5. Experiments đã chạy (theo artifact)

| # | Experiment | Models | Split | n | Bằng chứng |
| --- | --- | --- | ---: | --- |
| E1 | Full OpenAQ-strict test, context=168 | b0, b1, timesfm3, chronos2, dlinear, patchtst | test | 4424 | `preds_*_test.csv` |
| E2 | Chronos-2 (ghi vào summary cũ) | chronos2 | test | 4424 | `summary.json` notes: `device=cpu batch=16` |
| E3 | iTransformer attempt | itransformer | test | 0 | `preds_itransformer_test.csv` rỗng |
| E4 | Protocol / harness (không phải run kết quả) | moirai2, timegpt (code path) | — | — | `adapters.py`, `moirai_rolling.py` |
| E5 | Baseline suite riêng (ngoài foundation harness) | B0/B1/B2 trên main3/main6/mixed | test/valid | xem bảng dưới | `reports/models/`, `reports/models/baselines.md` |

### 5.1 Baseline suite bổ sung (`scripts/train_baselines.py`)

Không phải foundation, nhưng dùng cùng bài toán để neo skill:

- Scope **main3** (3 trạm train chính), mask common, test: B0 MAE ≈ 7.52 (n=3430).
- Scope **main6** own OpenAQ, test: B0 MAE ≈ 7.87 (n=4424) — khớp n của foundation benchmark.
- Ablation **mixed** `pm25_train`: B0 MAE ≈ 4.98 (n=9096) — **không dùng làm kết luận chính** vì nhãn đã bù OpenWeather/CAMS.

Chi tiết: `reports/models/baselines.md`.

## 6. Serving / live (ngoài offline benchmark)

Trên pipeline Mongo/web, foundation được đưa vào predict live khi `PREDICT_HEAVY=1`:

- Models: `timesfm3`, `chronos2` (cùng `b0`, `b1`, `ridge_v1`, `lightgbm_v1`)
- Catch-up tối đa 48 giờ; scheduler 1 giờ
- Metrics registry trên Atlas phản ánh số liệu test OpenAQ-strict gần với bảng mục 4

Đây là **inference production**, không thay thế bảng benchmark offline.

## 7. Gaps & hạn chế

1. **Moirai 2.0 / TimeGPT**: có code, chưa có preds/metrics trong `reports/foundation-ts/`.
2. **iTransformer**: artifact rỗng — cần re-run và log lỗi.
3. **DLinear**: cần experiment lại với `max_steps` lớn hơn / early-stop valid trước khi kết luận.
4. `metrics.csv` / `summary.json` trước đây chỉ còn Chronos; đã compile lại từ toàn bộ preds (2026-12-09).
5. Không so raw MAE với paper Bắc Kinh/Delhi (khác trạm, bước thời gian, định nghĩa sự kiện).

## 8. Cách tái lập

```bash
pip install -r requirements.txt
pip install -r requirements-foundation-core.txt
pip install -r requirements-foundation-extra.txt

# Full foundation + neural (CPU)
python -m scripts.foundation_ts.run_benchmark \
  --models b0,b1,dlinear,patchtst,itransformer,chronos2,timesfm3,moirai2 \
  --split test --device cpu --batch-size 8

# Compile bảng nhanh từ preds có sẵn
python scripts/foundation_ts/compile_results.py
```

TimeGPT: điền `TIMEGPT_API_KEY` rồi thêm `timegpt` vào `--models`.

## 9. Kết luận

Trên protocol OpenAQ-strict test (n=4424, context 168h, horizon 1h):

1. **TimesFM-3** là foundation tốt nhất trong các run đã lưu (MAE 5.71, skill +27.5%).
2. **Chronos-2** sát nút (MAE 5.81, skill +26.2%).
3. **PatchTST** là neural train-from-scratch tốt nhất đã hoàn thành.
4. Các experiment còn mở: iTransformer (fix), Moirai/TimeGPT (chạy lần đầu), DLinear (tăng budget train).
