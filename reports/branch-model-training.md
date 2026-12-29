# Báo cáo quy trình train mô hình trên các branch

Ngày rà soát: 2026-12-22  
Nguồn: mã nguồn, metadata và báo cáo trên các nhánh Git.  
Bài toán chung: dự báo PM2.5 giờ tới (`t+1`) tại các trạm Hà Nội, đơn vị µg/m³.

Metric so sánh chính: **OpenAQ-strict** — giờ `t` và `t+1` đều là số đo OpenAQ, giá trị ≥ 0. Trên split chuẩn, tập test này có **n = 4.424**. Skill = `1 − MAE_model / MAE_B0`.

---

## 1. Kết luận nhanh

Các nhánh mô hình dùng chung bảng 6 trạm `hourly_train_six.parquet` và cùng mốc cắt thời gian:

| Tập | Khoảng giờ (Asia/Ho_Chi_Minh) |
| --- | --- |
| Train | 2025-10-01 00:00 → 2026-07-22 15:00 |
| Valid | 2026-07-22 16:00 → 2026-09-23 18:00 |
| Test | 2026-09-23 19:00 → 2026-11-25 23:00 |

Khác biệt lớn nằm ở **cách làm sạch**, **nhãn train**, **feature**, và **có fit trọng số hay chỉ zero-shot**.

Trên cùng test OpenAQ-strict n=4.424, thứ tự MAE hiện tại:

1. Ensemble V3 (XGBoost + CatBoost, train 3 trạm) — 5.57
2. CatBoost V3 / XGBoost V3 — 5.58 / 5.61
3. TimesFM-3 (zero-shot) — 5.71
4. Chronos-2 (zero-shot) — 5.81
5. DLinear và V4 TFT / N-BEATS — khoảng 6.04–6.06
6. LightGBM V2 — 6.12; iTransformer / PatchTST — 6.08 / 6.20
7. LightGBM V3-Clean — 6.31; LSTM V4 — 6.37
8. B0 persistence — 7.87

Nhánh hiện tại `feature/hanoi-aq-sources` và `main` chuẩn bị dữ liệu, split và dashboard. Các mô hình xếp hạng ở trên nằm trên các nhánh train riêng. Live forecast trên web là inference hoặc refit rút gọn, dùng để phục vụ dashboard.

---

## 2. Nền dữ liệu dùng chung

### 2.1 Bảng train

- 6 trạm: Nhân Chính, ĐHBK, OceanPark (phủ OpenAQ cao) cùng Minh Khai, Lưu Quang Vũ, Nguyễn Văn Cừ (thiếu nhiều).
- Nhãn mixed `pm25_train`: OpenAQ → OpenWeather → CAMS.
- Feature thời tiết: ERA5/Open-Meteo tại giờ `t` (tái phân tích).
- Feature nền: CAMS tại một điểm Hà Nội, lặp cho mọi trạm.
- Split gốc 70/15/15 theo giờ địa phương, cùng mốc cho mọi trạm: `scripts/split_train_six.py`.

### 2.2 Hai thế hệ split

| Bản | Nhánh dùng | Nội dung |
| --- | --- | --- |
| `data/interim/splits/` | `main`, `feature/hanoi-aq-sources`, nhiều pipeline V1–V4 | Split 70/15/15 gốc |
| `data/interim/splits_v2/` | `experiment/foundation-ts-models`, `feature/baselines_lvd`, live train trên `feature/web-aq-dashboard` | Làm sạch sentinel ≤ −900; bỏ 57 giờ −9999 tại Lưu Quang Vũ; tính lại lag/next; thêm `pm25_lag23` cho B1. Train còn 42.375 dòng |

Các pipeline cây/tuyến tính sau này cũng loại 57 dòng −9999 khi đọc split gốc. Sau khi bỏ lag thiếu, train đủ cho mô hình V1 còn **42.205** dòng, trong đó **29.074** dòng OpenAQ-strict. Test mixed còn **9.096** dòng đủ `model_v1_ok`; OpenAQ-strict là **4.424**.

### 2.3 Quy tắc chấm điểm trên các nhánh train chính

- Chia theo thời gian.
- Chọn siêu tham số và early stopping trên **valid**, ưu tiên mask OpenAQ-strict.
- Test chấm sau khi khóa cấu hình.
- MAE mixed (có OpenWeather/CAMS) là ablation phụ.

---

## 3. Từng branch train như thế nào

### 3.1 `main` và `feature/hanoi-aq-sources`

Vai trò: dữ liệu, split, tài liệu quy trình, dashboard.

- Có `docs/mo-hinh-va-quy-trinh-train.md`, `scripts/split_train_six.py`, bảng `hourly_train_six`.
- Snapshot đã commit tập trung vào crawl/split. Pipeline train LightGBM, XGBoost và foundation nằm trên các nhánh khác.
- Working tree hiện tại có crawl đến 2026-12-21 và script live forecast cho dashboard.

`review/datasets-apis` rà nguồn dữ liệu/API. `feature/dashboard-openaq-data` phục vụ UI.

### 3.2 `feature/baselines_lvd`

Mô hình: B0 persistence, B1 seasonal, B2 moving average / EWMA. Baseline giữ công thức nhìn lại quá khứ.

Cách làm trên `splits_v2`:

- B0: `ŷ(t+1) = PM2.5(t)`.
- B1 chính trên bảng test: `ŷ(t+1) = PM2.5(t−23)`. Sweep valid còn so `lag24`, `lag167` và trung bình tuần; tuần thắng valid nhưng bảng cuối vẫn giữ `lag23` làm baseline mùa vụ chuẩn.
- B2: trên valid, MA 2 giờ và EWMA `alpha=0.9` là ứng viên được chọn trong họ của chúng.
- Phạm vi báo cáo chính: 3 trạm đủ phủ, mask OpenAQ ở cả input và nhãn, hàng chung đủ cho mọi baseline.
- Metric mixed 6 trạm là ablation.

Kết quả test:

| Phạm vi | B0 MAE | n |
| --- | ---: | ---: |
| main3 / main6, mask common | 7.5175 | 3.430 |
| main6, mask own (OpenAQ-strict) | 7.8748 | 4.424 |
| mixed 6 trạm | 4.9783 | 9.096 |

B1 và B2 đều có MAE cao hơn B0 trên t+1. Persistence là mốc chuẩn để đo skill.

`dashboard_test` giữ bản baseline cùng hướng đánh giá.

### 3.3 `feature/v1-linear-v2-lightgbm`

Mô hình: Linear/Ridge V1 và LightGBM V1/V2.

Quy trình trong `scripts/train_v1_linear.py` và `scripts/train_v2_lightgbm.py`:

1. Làm sạch sentinel, tạo feature nhân quả: lag, rolling, diff, lịch, ERA5, CAMS, metadata trạm.
2. Ablation trên valid OpenAQ-strict: `direct` vs `residual` (`y − pm25_now`), objective, và train regime (`openaq_strict_only` / `source_weighted` / `all_uniform`).
3. Cấu hình thắng:
   - V1: thêm `pm25_now`; train giờ OpenAQ-strict. Linear direct và Ridge residual cùng MAE test **7.3488**.
   - LightGBM V1: 4 feature, residual L1, `best_iteration=440`, test MAE **7.2996**.
   - LightGBM V2: **72 feature**, residual + `regression_l1` + `openaq_strict_only`, `learning_rate=0.02`, `num_leaves=31`, `best_iteration=2467`.
4. Early stopping 80 vòng trên valid OpenAQ-strict.

V1 đúng tài liệu, dùng `pm25_lag1`/`lag24`/gió và train mixed (`V1_Linear_Doc`), cho MAE test **12.1935**. Thêm giá trị hiện tại và chỉ train OpenAQ-strict đưa V1 xuống 7.35, thắng B0.

Test OpenAQ-strict:

| Model | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: |
| B0 | 7.8748 | 11.1910 | 0.000 |
| V1 Linear / Ridge | 7.3488 | 10.4289 | 0.067 |
| LightGBM V1 | 7.2996 | 10.4520 | 0.073 |
| LightGBM V2 | 6.1246 | 8.8713 | 0.222 |

Valid OpenAQ-strict của LightGBM V2 là 5.53; test là 6.12.

### 3.4 `xgboost_catboost`

Mô hình: XGBoost V1–V3, CatBoost V1–V3, ensemble.

Cùng khung với LightGBM V2: residual, early stopping trên valid OpenAQ-strict, seed 42.

- **V1:** 4 feature, target direct, train mixed đồng đều. MAE test khoảng 7.38–7.44.
- Bản chính thức hiện tại train trên 3 trạm sạch Nhân Chính, ĐHBK, OceanPark; `splits_v2`; V2 có 87 feature, V3 có 97 feature.
- Early stopping và chọn ensemble trên valid `openaq_main3`.
- Ensemble trọng số L1: V2 = `0.6299 XGB + 0.3701 Cat`; V3 = `0.6053 XGB + 0.3947 Cat`.
- Test vẫn chấm 6 trạm, OpenAQ-strict `n=4.424`, kèm `openaq_main3` `n=3.987` và zero-shot `n=437`.

Test OpenAQ-strict:

| Model | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: |
| XGBoost V3 | 5.6065 | 8.0432 | 0.288 |
| CatBoost V3 | 5.5807 | 8.0418 | 0.291 |
| Ensemble V3 | 5.5697 | 8.0114 | 0.293 |

Đây là nhóm tabular có MAE thấp nhất trên n=4.424.

### 3.5 `feature/v3-clean`

Mô hình: pipeline thống nhất Linear/Ridge/LightGBM, feature tăng dần `f3 → g1_5`.

Ràng buộc trong `scripts/clean_*.py`:

- Tune chỉ trên valid; metric chọn là `valid_mae_openaq_strict`.
- LightGBM residual L1, deterministic, seed 42.
- 5 bước tune: depth/leaves → min_child → sampling → regularization → learning rate.
- `clean_3_eval_test.py` chấm test cho 5 mô hình đã khóa.

Feature groups:

- `f4`: `pm25_now`, lag1, lag24, gió
- `g1`: lịch sử PM2.5, 21 cột
- `g1_2`: thêm dynamics, 31 cột
- `g1_3`: thêm thời tiết, 47 cột
- `g1_4`: thêm CAMS, 55 cột
- `g1_5`: thêm lịch / metadata, **78 cột**

Cấu hình LightGBM V3: `num_leaves=63`, `min_child_samples=50`, `learning_rate=0.05`, `best_iteration=1492`. Valid MAE 5.6329; test MAE **6.3136**, skill 0.198.

Ridge trên `g1_5` (`Ridge_V2_g1_5` trong CSV nhánh, tên dashboard là Ridge V3) đạt test MAE **6.9121**.

Pipeline này chặt về chống leakage và tuning. Test MAE LightGBM V3 cao hơn LightGBM V2 (6.12) và cao hơn nhóm XGBoost/CatBoost V3.

### 3.6 `feature/v4_lstm_tft_n-beats`

Mô hình chính: LSTM, N-BEATS, TFT. Nhánh còn có GRU tuning và nhiều ablation.

Cách train của bản `data_test_v4` (`scripts/train_sequence.py`):

- Mỗi mẫu là cửa sổ **24 giờ** của một trạm.
- Input mỗi giờ: PM2.5, 8 biến ERA5, 5 biến CAMS, 5 biến lịch sin/cos (`cams_pm10` bị loại).
- Học **residual quanh B0**.
- Loss MAE; Adam `lr=1e-3`, batch 256, hidden 64, dropout 0.2, weight decay `1e-4`, patience 7, tối đa 30 epoch.
- Train mixed 6 trạm; mẫu OpenWeather/CAMS có `owm_weight=0.25`.
- Split cùng mốc thời gian với split chuẩn, đọc từ `data_test`.
- Checkpoint tốt trên lần chạy này: LSTM epoch 10, N-BEATS 17, TFT 15.

Nhánh này có nhiều bảng số **khác n và khác cách lọc**:

| Nguồn | Mask | n | TFT MAE | N-BEATS MAE | LSTM MAE |
| --- | --- | ---: | ---: | ---: | ---: |
| Lần import dashboard từ artifact đầu | `openaq_only` (nhãn t+1 OpenAQ) | 4.515 | 6.2975 | 6.2990 | 6.6033 |
| `reports/models/data_test_v4/metrics_test.csv` trên nhánh | `openaq_only` | 4.515 | 6.3136 | 6.2866 | 6.6050 |
| Tính lại trên dashboard từ preds | OpenAQ-strict (t và t+1) | 4.424 | 6.0526 | 6.0575 | 6.3669 |
| Báo cáo nội bộ / ablation chuỗi OpenAQ | OpenAQ target, cửa sổ chặt hơn | 3.880 | chỉ dùng trong thí nghiệm đó | | |

Khi so với các nhánh khác, dùng hàng OpenAQ-strict n=4.424. V4 thắng B0 rõ, ngang nhóm DLinear/PatchTST.

Báo cáo V4 còn ghi ablation `pm_only` MAE 5.958 trên 3.880 target, và N-BEATS seq48 MAE trung bình 5.845 trên 3.741 target. Các số đó thuộc thí nghiệm coverage thấp hơn, chưa đưa vào bảng xếp hạng n=4.424.

### 3.7 `experiment/foundation-ts-models` và `feature/web-aq-dashboard`

**Foundation zero-shot:** dùng weight pretrained, context 168 giờ PM2.5, dự báo 1 bước.

- TimesFM-3: `google/timesfm-3.0-pytorch` (license non-commercial).
- Chronos-2: `amazon/chronos-2`.
- Đánh giá rolling trên test OpenAQ-strict, `splits_v2`.
- Context chỉ lấy lịch sử đến giờ `t`.

Nhánh experiment gốc commit số **smoke n=500** trên 3 trạm: Chronos-2 MAE 5.1545, B0 7.3782. Số **full test n=4.424** nằm trên `feature/web-aq-dashboard` và đã import vào dashboard hiện tại.

**NeuralForecast train-from-scratch:** DLinear, PatchTST, iTransformer; `input_size=168`. Báo cáo web ngày 2026-12-09 từng ghi iTransformer chưa có preds; file `metrics.csv` trên nhánh web sau đó đã có đủ n=4.424.

Test OpenAQ-strict full:

| Model | Cách học | MAE | RMSE | Skill vs B0 |
| --- | --- | ---: | ---: | ---: |
| TimesFM-3 | zero-shot | 5.7092 | 8.2774 | 0.275 |
| Chronos-2 | zero-shot | 5.8125 | 8.4095 | 0.262 |
| DLinear | train NF | 6.0419 | 8.6245 | 0.233 |
| iTransformer | train NF | 6.0831 | 8.6337 | 0.228 |
| PatchTST | train NF | 6.1996 | 8.8037 | 0.213 |

Moirai 2.0 có adapter; TimeGPT cần API key. Hai mô hình này chưa có preds đầy đủ trên full test.

`feature/web-aq-dashboard` còn `services/mongo/train_live_models.py`: train lại Ridge/LightGBM V1 với 4 feature từ `splits_v2`, residual, OpenAQ-strict, để serve hourly.

`feature/mongodb-data-pipeline` giữ harness foundation và số smoke n=500 giống nhánh experiment; lớp serving Mongo nằm trên nhánh này.

---

## 4. Bảng đối chiếu quy trình

| Branch | Fit trọng số? | Nhãn train | Feature / context | Chọn model | Metric test chính |
| --- | --- | --- | --- | --- | --- |
| `main`, `hanoi-aq-sources` | Pipeline dữ liệu | — | Bảng 6 trạm + split | — | — |
| `baselines_lvd` | Công thức cố định | OpenAQ | PM2.5 quá khứ | Valid, 3 trạm | B0 MAE 7.52 (n=3430) / 7.87 (n=4424) |
| `v1-linear-v2-lightgbm` | Có | OpenAQ-strict | V1 4 cột; V2 72 cột | Valid OAQ-strict | LGBM V2 MAE 6.12 |
| `xgboost_catboost` | Có | V3: OpenAQ-strict, 3 trạm | V3 97 cột, gồm không gian OpenAQ | Valid `openaq_main3` | Ensemble V3 MAE 5.57 |
| `v3-clean` | Có | Valid/test OAQ-strict | `g1_5` 78 cột | Valid OAQ-strict | LGBM V3 MAE 6.31 |
| `v4_lstm_tft_n-beats` | Có | Mixed, weight 0.25 | Cửa sổ 24h + exogenous | Valid MAE, ưu tiên OpenAQ | TFT 6.05 trên n=4424 |
| `experiment/foundation-ts-models` | Foundation: zero-shot | NF fit train | Context 168h | Protocol cố định | Smoke n=500 trên commit gốc |
| `web-aq-dashboard` | Live V1 rút gọn + ZS | `splits_v2` | 4 feature V1; FM 168h | Serving | TimesFM-3 MAE 5.71 full test |
| `mongodb-data-pipeline`, `dashboard_test` | Harness / baseline cũ | — | Artifact smoke / baseline | — | — |

---

## 5. Bảng xếp hạng cùng protocol (n=4.424)

Chỉ các mô hình đã có MAE OpenAQ-strict trên cùng 4.424 hàng test.

| Hạng | Model | Branch | Học thế nào | MAE | RMSE | Skill |
| ---: | --- | --- | --- | ---: | ---: | ---: |
| 1 | Ensemble V3 | `xgboost_catboost` | Train 3 trạm, residual + spatial | 5.5697 | 8.0114 | 29.3% |
| 2 | CatBoost V3 | `xgboost_catboost` | Train 3 trạm, residual Huber | 5.5807 | 8.0418 | 29.1% |
| 3 | XGBoost V3 | `xgboost_catboost` | Train 3 trạm, residual L1 | 5.6065 | 8.0432 | 28.8% |
| 4 | TimesFM-3 | foundation / web | Zero-shot, context 168h | 5.7092 | 8.2774 | 27.5% |
| 5 | Chronos-2 | foundation / web | Zero-shot, context 168h | 5.8125 | 8.4095 | 26.2% |
| 6 | DLinear | foundation / web | Train NeuralForecast | 6.0419 | 8.6245 | 23.3% |
| 7 | TFT V4 | `v4_lstm_tft_n-beats` | Train seq 24h, residual B0 | 6.0526 | 8.6905 | 23.1% |
| 8 | N-BEATS V4 | `v4_lstm_tft_n-beats` | Train seq 24h | 6.0575 | 8.5142 | 23.1% |
| 9 | iTransformer | foundation / web | Train NeuralForecast | 6.0831 | 8.6337 | 22.8% |
| 10 | LightGBM V2 | `v1-linear-v2-lightgbm` | Train residual L1, 72 feature | 6.1246 | 8.8713 | 22.2% |
| 11 | PatchTST | foundation / web | Train NeuralForecast | 6.1996 | 8.8037 | 21.3% |
| 12 | LightGBM V3 | `v3-clean` | Train residual, pipeline khóa | 6.3136 | 9.1372 | 19.8% |
| 13 | LSTM V4 | `v4_lstm_tft_n-beats` | Train seq 24h | 6.3669 | 9.1531 | 19.2% |
| 14 | Ridge `g1_5` | `v3-clean` | Train residual | 6.9121 | 9.6014 | 12.2% |
| 15 | B0 | baselines | Persistence | 7.8748 | 11.1910 | 0% |

Nguồn số: báo cáo test từng nhánh; V4 lấy từ lần tính lại OpenAQ-strict trên preds dashboard. LightGBM V3 và Ridge `g1_5` có metric test nhưng dashboard hiện chưa gắn preds đầy đủ.

---

## 6. Cách đọc số giữa các branch

1. Cùng n mới so được. Các tập 500 / 3.430 / 3.880 / 4.515 / 9.096 là mask hoặc thí nghiệm khác.
2. Mixed MAE thấp hơn vì khoảng một nửa test là OpenWeather/CAMS, chuỗi mượt hơn số đo trạm.
3. V1 cần `pm25_now`. Persistence đã mang thông tin giờ hiện tại.
4. ERA5/CAMS tại `t` là reanalysis, phù hợp đồ án t+1; pipeline realtime cần bản tin forecast.
5. Ensemble V3 bản 3 trạm đứng đầu bảng n=4.424; TimesFM-3 đứng đầu nhóm zero-shot, weight thuộc license non-commercial.
6. Recrawl đến 2026-12-21 giữ nguyên mốc test cũ của bảng này. Muốn xếp hạng lại thì rebuild split và train/eval lại toàn bộ.

---

## 7. Việc nên làm nếu train tiếp trên dữ liệu mới

1. Giữ protocol OpenAQ-strict và mốc cắt cũ khi mục tiêu là so với bảng này.
2. Nếu kéo test đến hiện tại: rebuild `splits_v2`, train lại toàn bộ nhánh trên split mới.
3. Ưu tiên mang về artifact gốc: LightGBM V2, XGBoost/CatBoost V3, TimesFM-3, Chronos-2.
4. Dùng số liệu báo cáo đồ án từ artifact train chính thức trên từng nhánh.
5. Với V4, báo cáo chính cố định mask OpenAQ-strict n=4.424 như các nhánh còn lại.

---

## 8. File gốc đã đối chiếu

- `docs/mo-hinh-va-quy-trinh-train.md`
- `reports/train_six/split-70-15-15.md`
- `origin/experiment/foundation-ts-models:docs/splits-v2.md`
- `origin/experiment/foundation-ts-models:reports/foundation-ts/metrics.csv` (smoke n=500)
- `origin/feature/baselines_lvd:reports/baselines_v2/`
- `origin/feature/v1-linear-v2-lightgbm:reports/v1_v2_lgbm/`
- `origin/xgboost_catboost:reports/models/`
- `origin/feature/v3-clean:reports/v3_clean/`
- `origin/feature/v4_lstm_tft_n-beats:reports/models/`
- `origin/feature/web-aq-dashboard:docs/foundation-models-experiment-report.md`
- `origin/feature/web-aq-dashboard:reports/foundation-ts/metrics.csv`
- `public/data/models.json` trên working tree hiện tại
