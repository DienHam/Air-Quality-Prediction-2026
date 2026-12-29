# Báo cáo Kết quả Thực nghiệm — XGBoost & CatBoost (PM2.5 t+1 Hà Nội)

- **Git commit:** `04f86fe` | **Seed:** `42`
- **Thư viện:** `xgboost 3.4.1`, `catboost 1.2.10`, `scikit-learn 1.9.1`, `shap 0.54.1`
- **Dữ liệu sau làm sạch:** loại **57 dòng `-9999.0`** tại trạm Lưu Quang Vũ (tập Train) và **6 dòng `pm25_next = NaN`** cuối tập Test.
  - Train: `42,205` dòng (2025-10-02 00:00:00+07:00 → 2026-07-22 15:00:00+07:00), trong đó `29,074` dòng `openaq -> openaq`.
  - Valid: `9,090` dòng (2026-07-22 16:00:00+07:00 → 2026-09-23 18:00:00+07:00), trong đó `4,872` dòng `openaq -> openaq` (100% mùa mưa).
  - Test: `9,096` dòng (2026-09-23 19:00:00+07:00 → 2026-11-25 22:00:00+07:00), trong đó `4,424` dòng `openaq -> openaq`.
- **Nguyên tắc chống rò rỉ:** Toàn bộ ablation, tinh chỉnh siêu tham số và trọng số Ensemble (`Ensemble_V2`: `0.42` XGB + `0.57` Cat; `Ensemble_V3`: `0.53` XGB + `0.47` Cat) đều chọn **duy nhất trên `valid` (`openaq_strict`)**; tập `test` chỉ chấm **1 lần** sau khi khóa cấu hình.

---

## 1. Bảng kết quả CHÍNH THỨC trên tập Test (`openaq_strict`: `t` và `t+1` đều OpenAQ, `n = 4,424`)

| model | n | mae | rmse | r2 | skill_vs_b0 | notes |
| --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | 4424 | 7.8748 | 11.1910 | 0.7786 | +0.00% |  |
| B1_Seasonal_24h | 4424 | 17.0602 | 22.9197 | 0.0713 | -116.64% |  |
| B2a_MA_3h | 4424 | 11.1814 | 15.3798 | 0.5818 | -41.99% |  |
| V1_Ridge_OpenAQTrain | 4424 | 7.3533 | 10.4329 | 0.8076 | +6.62% |  |
| XGBoost_V1 | 4424 | 7.4422 | 10.6379 | 0.7999 | +5.49% | direct|reg:absoluteerror|all_uniform|iter=1273 |
| XGBoost_V2 | 4424 | 6.1165 | 8.8501 | 0.8615 | +22.33% | residual|reg:absoluteerror|source_weighted|iter=2253 |
| XGBoost_V3 | 4424 | 5.9939 | 8.6299 | 0.8683 | +23.89% | residual|reg:absoluteerror|openaq_strict_only|iter=2452 |
| CatBoost_V1 | 4424 | 7.3773 | 10.5870 | 0.8018 | +6.32% | direct|MAE|all_uniform|iter=699 |
| CatBoost_V2 | 4424 | 6.0855 | 8.7545 | 0.8645 | +22.72% | residual|Huber:delta=10|openaq_strict_only|iter=1939 |
| CatBoost_V3 | 4424 | 5.9777 | 8.5812 | 0.8698 | +24.09% | residual|Huber:delta=10|openaq_strict_only|iter=2851 |
| Ensemble_V2 | 4424 | 6.0744 | 8.7684 | 0.8641 | +22.86% | 0.42*XGB_V2 + 0.57*Cat_V2 (weight tuned on valid) |
| Ensemble_V3 | 4424 | 5.9608 | 8.5842 | 0.8697 | +24.30% | 0.53*XGB_V3 + 0.47*Cat_V3 (weight tuned on valid) |

## 2. Đối chiếu trên Test theo cờ `pm25_source == "openaq"` tại `t` (`openaq_t`, `n = 4,515`)

| model | n | mae | rmse | r2 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0_Persistence | 4515 | 8.0703 | 11.5844 | 0.7638 | +0.00% |
| B1_Seasonal_24h | 4515 | 17.0642 | 22.9388 | 0.0740 | -111.44% |
| B2a_MA_3h | 4515 | 11.2892 | 15.5596 | 0.5739 | -39.89% |
| V1_Ridge_OpenAQTrain | 4515 | 7.5629 | 10.8591 | 0.7925 | +6.29% |
| XGBoost_V1 | 4515 | 7.6443 | 11.0551 | 0.7849 | +5.28% |
| XGBoost_V2 | 4515 | 6.3372 | 9.3474 | 0.8462 | +21.48% |
| XGBoost_V3 | 4515 | 6.2123 | 9.1212 | 0.8536 | +23.02% |
| CatBoost_V1 | 4515 | 7.5885 | 11.0242 | 0.7861 | +5.97% |
| CatBoost_V2 | 4515 | 6.3024 | 9.2528 | 0.8493 | +21.91% |
| CatBoost_V3 | 4515 | 6.1869 | 9.0650 | 0.8554 | +23.34% |
| Ensemble_V2 | 4515 | 6.2932 | 9.2678 | 0.8488 | +22.02% |
| Ensemble_V3 | 4515 | 6.1752 | 9.0731 | 0.8551 | +23.48% |

## 3. Thí nghiệm phụ (Ablation Mixed — toàn bộ 6 trạm, `n = 9,096`)
> *Lưu ý: Tỉ lệ nguồn trên tập Test là 49.6% OpenAQ, 49.6% OpenWeather, 0.8% CAMS. Trạm Nguyễn Văn Cừ có 0% OpenAQ trên Valid & Test.*

| model | n | mae | rmse | r2 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0_Persistence | 9096 | 4.9783 | 8.7791 | 0.8664 | +0.00% |
| B1_Seasonal_24h | 9096 | 15.8942 | 21.4133 | 0.2051 | -219.27% |
| B2a_MA_3h | 9096 | 7.2682 | 11.7395 | 0.7611 | -46.00% |
| V1_Ridge_OpenAQTrain | 9096 | 5.0448 | 8.3982 | 0.8777 | -1.34% |
| XGBoost_V1 | 9096 | 4.7549 | 8.4465 | 0.8763 | +4.49% |
| XGBoost_V2 | 9096 | 4.0543 | 7.3527 | 0.9063 | +18.56% |
| XGBoost_V3 | 9096 | 4.5924 | 7.3971 | 0.9051 | +7.75% |
| CatBoost_V1 | 9096 | 4.6798 | 8.4381 | 0.8766 | +6.00% |
| CatBoost_V2 | 9096 | 4.5845 | 7.4769 | 0.9031 | +7.91% |
| CatBoost_V3 | 9096 | 4.6139 | 7.3769 | 0.9057 | +7.32% |
| Ensemble_V2 | 9096 | 4.3115 | 7.3724 | 0.9058 | +13.40% |
| Ensemble_V3 | 9096 | 4.5768 | 7.3652 | 0.9060 | +8.07% |

## 4. Phân tích MAE theo từng trạm (Test `openaq_strict`, µg/m³)

| station_name | B0_Persistence | V1_Ridge_OpenAQTrain | XGBoost_V2 | CatBoost_V2 | XGBoost_V3 | CatBoost_V3 | Ensemble_V3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DHBK | 12.8169 | 11.4601 | 9.2201 | 9.1517 | 8.9076 | 8.9117 | 8.8816 |
| OceanPark | 6.5734 | 6.3261 | 5.8412 | 5.8457 | 5.7926 | 5.7971 | 5.7657 |
| Nhan Chinh | 5.6100 | 5.2349 | 3.9625 | 3.8994 | 3.9425 | 3.8518 | 3.8822 |
| Minh Khai | 5.4723 | 5.8449 | 5.2984 | 5.3247 | 5.1400 | 5.2483 | 5.1599 |
| Luu Quang Vu | 4.1546 | 5.0820 | 4.0038 | 4.1799 | 3.9078 | 3.9626 | 3.9005 |

## 5. Phân tích MAE theo mùa trên tập Test (`openaq_strict`, µg/m³)

| model | Mùa mưa (tháng 9–10) | Mùa khô (tháng 11) |
| --- | --- | --- |
| B0_Persistence | 8.2230 | 7.2311 |
| V1_Ridge_OpenAQTrain | 7.6499 | 6.8049 |
| XGBoost_V2 | 6.3959 | 5.6001 |
| CatBoost_V2 | 6.3328 | 5.6284 |
| XGBoost_V3 | 6.2390 | 5.5407 |
| CatBoost_V3 | 6.1902 | 5.5850 |
| Ensemble_V3 | 6.1884 | 5.5402 |

## 6. Biểu đồ đã xuất trong `reports/models/`
- `model_comparison.png` — So sánh MAE, RMSE, R² & Skill vs B0
- `station_comparison.png` — MAE theo từng trạm
- `error_by_hour.png` — MAE theo giờ trong ngày (0–23h)
- `timeseries_test_sample.png` — Chuỗi thời gian Thực tế vs Dự báo (ĐHBK & OceanPark, 10 ngày tháng 11)
- `feature_importance.png` — Top 15 Feature Importance (XGBoost Gain vs CatBoost PredictionValuesChange)
- `shap_summary_xgb.png` & `shap_summary_cat.png` — Giải thích vật lý bằng TreeSHAP
