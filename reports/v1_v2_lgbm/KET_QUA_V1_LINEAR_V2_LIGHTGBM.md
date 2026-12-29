# Báo cáo Thực nghiệm — Mục 3.4 (V1 Linear/Ridge) & Mục 3.5 (V2 LightGBM)

- **Git commit:** `04f86fe` | **Seed:** `42`
- **Thư viện:** `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `shap 0.54.1`, `pandas 3.1.2`
- **Dữ liệu sau làm sạch:** loại **57 dòng `-9999.0`** tại trạm Lưu Quang Vũ (tập Train) và **57 dòng `pm25_next < 0`** + các dòng `pm25_next = NaN` cuối tập Test.
  - Train: `42,205` dòng (2025-10-02 00:00:00+07:00 → 2026-07-22 15:00:00+07:00), trong đó `29,074` dòng `openaq -> openaq` (nguồn t: OpenAQ `70.0%`, OpenWeather `29.2%`, CAMS `0.8%`).
  - Valid: `9,090` dòng (2026-07-22 16:00:00+07:00 → 2026-09-23 18:00:00+07:00), trong đó `4,872` dòng `openaq -> openaq`.
  - Test: `9,096` dòng (2026-09-23 19:00:00+07:00 → 2026-11-25 22:00:00+07:00), trong đó `4,424` dòng `openaq -> openaq` (nguồn t: OpenAQ `49.6%`, OpenWeather `49.5%`, CAMS `0.8%`).
- **Nguyên tắc chống rò rỉ (Leakage-free):**
  - Chia dữ liệu hoàn toàn theo thời gian (`train` → `valid` → `test`), không có dòng trùng hoặc chồng lấn giờ giữa các tập.
  - `SimpleImputer` và `StandardScaler` cho V1 chỉ `fit` trên tập `train`.
  - Toàn bộ ablation, chọn `alpha` cho Ridge, chọn `target_mode` / `objective` / `train_regime`, early stopping và tuning siêu tham số của LightGBM chỉ dùng `valid` (`openaq_strict`); tập `test` chỉ chấm **1 lần** sau khi khóa cấu hình.
  - Lưu ý giới hạn vật lý: biến thời tiết ERA5 trong archive là dữ liệu tái phân tích tại cùng giờ `t` (tương tự tài liệu `docs/mo-hinh-va-quy-trinh-train.md` mục 5.5); nếu triển khai realtime cần thay bằng weather forecast.

---

## 1. Bảng kết quả CHÍNH THỨC trên tập Test (`openaq_strict`: `t` và `t+1` đều OpenAQ, `n = 4,424`)

| model | n | mae | rmse | r2 | skill_vs_b0 | notes |
| --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | 4424 | 7.8748 | 11.1910 | 0.7786 | +0.00% |  |
| B1_Seasonal_24h | 4424 | 17.0602 | 22.9197 | 0.0713 | -116.64% |  |
| B2a_MA_3h | 4424 | 11.1814 | 15.3798 | 0.5818 | -41.99% |  |
| B2b_MA_24h | 4424 | 13.4163 | 17.7979 | 0.4400 | -70.37% |  |
| V1_Linear_Doc | 4424 | 12.1935 | 16.6835 | 0.5079 | -54.84% | V1_doc|LinearRegression|direct|all_uniform |
| V1_Linear | 4424 | 7.3488 | 10.4289 | 0.8077 | +6.68% | V1|LinearRegression|direct|openaq_strict_only |
| V1_Ridge | 4424 | 7.3488 | 10.4289 | 0.8077 | +6.68% | V1|Ridge|alpha=0.01|residual|openaq_strict_only |
| LightGBM_V1 | 4424 | 7.2996 | 10.4520 | 0.8069 | +7.30% | residual|regression_l1|openaq_strict_only|iter=440 |
| LightGBM_V2 | 4424 | 6.1246 | 8.8713 | 0.8609 | +22.23% | residual|regression_l1|openaq_strict_only|iter=2467 |

## 2. Đối chiếu trên Test theo cờ `pm25_source == "openaq"` tại `t` (`openaq_t`, `n = 4,515`)

| model | n | mae | rmse | r2 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0_Persistence | 4515 | 8.0703 | 11.5844 | 0.7638 | +0.00% |
| B1_Seasonal_24h | 4515 | 17.0642 | 22.9388 | 0.0740 | -111.44% |
| B2a_MA_3h | 4515 | 11.2892 | 15.5596 | 0.5739 | -39.89% |
| B2b_MA_24h | 4515 | 13.3833 | 17.7670 | 0.4445 | -65.83% |
| V1_Linear_Doc | 4515 | 12.2720 | 16.7837 | 0.5043 | -52.06% |
| V1_Linear | 4515 | 7.5592 | 10.8565 | 0.7926 | +6.33% |
| V1_Ridge | 4515 | 7.5592 | 10.8565 | 0.7926 | +6.33% |
| LightGBM_V1 | 4515 | 7.5080 | 10.8783 | 0.7917 | +6.97% |
| LightGBM_V2 | 4515 | 6.3478 | 9.3765 | 0.8453 | +21.34% |

## 3. Thí nghiệm phụ (Ablation Mixed — toàn bộ 6 trạm, `n = 9,096`)
> *Lưu ý: Trên toàn bộ 6 trạm, 49.6% mẫu Test có nguồn OpenWeather và 0.8% từ CAMS; trạm Nguyễn Văn Cừ có 0% OpenAQ trên Valid & Test.*

| model | n | mae | rmse | r2 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0_Persistence | 9096 | 4.9783 | 8.7791 | 0.8664 | +0.00% |
| B1_Seasonal_24h | 9096 | 15.8942 | 21.4133 | 0.2051 | -219.27% |
| B2a_MA_3h | 9096 | 7.2682 | 11.7395 | 0.7611 | -46.00% |
| B2b_MA_24h | 9096 | 11.0376 | 15.1751 | 0.6008 | -121.71% |
| V1_Linear_Doc | 9096 | 8.4262 | 12.8364 | 0.7143 | -69.26% |
| V1_Linear | 9096 | 5.0405 | 8.3967 | 0.8778 | -1.25% |
| V1_Ridge | 9096 | 5.0405 | 8.3967 | 0.8778 | -1.25% |
| LightGBM_V1 | 9096 | 4.8222 | 8.3645 | 0.8787 | +3.14% |
| LightGBM_V2 | 9096 | 4.4749 | 7.4874 | 0.9028 | +10.11% |

## 4. Phân tích V1 (Mục 3.4 — Hồi quy tuyến tính & Ridge)

Các hệ số của mô hình V1 sau khi khóa cấu hình (trong không gian chuẩn hóa `coef_std` và đơn vị gốc `coef_raw`):

| model | target_mode | feature | coef_std | coef_raw | effective_coef_raw_next |
| --- | --- | --- | --- | --- | --- |
| V1_Linear_Doc | direct | pm25_lag1_clean | 29.0686 | 0.8056 | 0.8056 |
| V1_Linear_Doc | direct | pm25_lag24_clean | 3.8292 | 0.1062 | 0.1062 |
| V1_Linear_Doc | direct | wind_speed_10m | -2.5651 | -0.5768 | -0.5768 |
| V1_Linear | direct | pm25_now | 38.0795 | 1.1133 | 1.1133 |
| V1_Linear | direct | pm25_lag1_clean | -7.2341 | -0.2115 | -0.2115 |
| V1_Linear | direct | pm25_lag24_clean | 1.3697 | 0.0398 | 0.0398 |
| V1_Linear | direct | wind_speed_10m | -1.3619 | -0.3092 | -0.3092 |
| V1_Ridge | residual | pm25_now | 3.8749 | 0.1133 | 1.1133 |
| V1_Ridge | residual | pm25_lag1_clean | -7.2340 | -0.2115 | -0.2115 |
| V1_Ridge | residual | pm25_lag24_clean | 1.3697 | 0.0398 | 0.0398 |
| V1_Ridge | residual | wind_speed_10m | -1.3619 | -0.3092 | -0.3092 |

## 5. Cấu hình LightGBM V2 tối ưu trên Valid (Mục 3.5)

- **Target mode:** `residual` | **Objective:** `regression_l1` | **Train regime:** `openaq_strict_only` | **Best iteration:** `2467`
- **Siêu tham số chính:** `num_leaves=31`, `max_depth=-1`, `learning_rate=0.02`, `min_child_samples=40`, `subsample=0.8`, `colsample_bytree=0.7`, `reg_alpha=1.0`, `reg_lambda=12.0`

### Top 10 Feature Importance (Gain) của LightGBM V2

| feature | gain | split |
| --- | --- | --- |
| accel_1h | 55368.8486 | 2401 |
| diff_1h | 41894.3529 | 1923 |
| station_name | 35056.4088 | 1551 |
| pm25_minus_cams | 24336.3148 | 1465 |
| hour_of_day | 18681.3451 | 971 |
| diff_2h | 17110.3648 | 1576 |
| pm25_lag6_clean | 16373.9183 | 1641 |
| cams_pm25_diff_3h | 16219.3669 | 1491 |
| temperature_2m | 15582.7847 | 1573 |
| wind_u | 15406.3618 | 1731 |

## 6. Phân tích MAE theo từng trạm (Test `openaq_strict`, µg/m³)

| station_name | B0_Persistence | V1_Linear_Doc | V1_Linear | V1_Ridge | LightGBM_V1 | LightGBM_V2 |
| --- | --- | --- | --- | --- | --- | --- |
| DHBK | 12.8169 | 20.2528 | 11.4452 | 11.4452 | 11.4924 | 9.1763 |
| OceanPark | 6.5734 | 9.7367 | 6.3265 | 6.3265 | 6.3029 | 5.8517 |
| Nhan Chinh | 5.6100 | 8.5891 | 5.2313 | 5.2313 | 5.1212 | 3.9973 |
| Minh Khai | 5.4723 | 8.3092 | 5.8497 | 5.8497 | 5.7486 | 5.3575 |
| Luu Quang Vu | 4.1546 | 9.2359 | 5.0977 | 5.0977 | 4.5402 | 4.0785 |

## 7. Phân tích MAE theo mùa trên tập Test (`openaq_strict`, µg/m³)

| model | Mùa mưa (tháng 9–10) | Mùa khô (tháng 11) |
| --- | --- | --- |
| B0_Persistence | 8.2230 | 7.2311 |
| V1_Linear | 7.6453 | 6.8008 |
| V1_Ridge | 7.6453 | 6.8008 |
| LightGBM_V1 | 7.6106 | 6.7247 |
| LightGBM_V2 | 6.4292 | 5.5614 |

## 8. Biểu đồ đã xuất trong `reports/v1_v2_lgbm/`
- `model_comparison.png` — So sánh MAE, RMSE, R² & Skill vs B0
- `station_comparison.png` — MAE theo từng trạm
- `error_by_hour.png` — MAE theo giờ trong ngày (0–23h)
- `timeseries_test_sample.png` — Chuỗi thời gian Thực tế vs Dự báo (ĐHBK & OceanPark, 10 ngày tháng 11)
- `v1_coefficients.png` — Hệ số chuẩn hóa của V1 Linear & V1 Ridge
- `feature_importance_lgbm.png` — Top 15 Feature Importance (Gain vs Split) của LightGBM V2
- `shap_summary_lgbm.png` — Giải thích vật lý bằng TreeSHAP cho LightGBM V2
