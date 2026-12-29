# Báo cáo Kết quả Thực nghiệm — Huấn luyện 3 trạm chính (splits_v2)

- **Data SHA-256 (12 ký tự):** train `e2f5b2ebb73e`, valid `ddcc6f9c73f5`, test `124ac7888800`
- **Ensemble V2 (convex L1 on Valid M3):** `0.6299*XGB + 0.3701*Cat` | **Ensemble V3:** `0.6053*XGB + 0.3947*Cat`

## 1. Test `openaq_strict` (`n = 4,424` — gồm cả 3 trạm train & trạm ngoài train)
| model | n | mae | rmse | r2 | skill_vs_b0 | notes |
| --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | 4424 | 7.8748 | 11.1910 | 0.7786 | +0.00% |  |
| B1_Seasonal_24h | 4424 | 15.4173 | 21.2664 | 0.2004 | -95.78% |  |
| B1_Lag24_Offset | 4424 | 17.0602 | 22.9197 | 0.0713 | -116.64% |  |
| B2a_MA_3h | 4424 | 11.1814 | 15.3798 | 0.5818 | -41.99% |  |
| B2c_EWMA_09 | 4424 | 8.1559 | 11.5163 | 0.7655 | -3.57% |  |
| V1_Ridge_OpenAQTrain | 4424 | 7.3813 | 10.4923 | 0.8054 | +6.27% |  |
| XGBoost_V1 | 4424 | 7.3241 | 10.4351 | 0.8075 | +6.99% | residual|reg:absoluteerror|openaq_strict_only|iter=666 |
| XGBoost_V2 | 4424 | 5.6835 | 8.1650 | 0.8821 | +27.83% | residual|reg:absoluteerror|openaq_strict_only|iter=531 |
| XGBoost_V3 | 4424 | 5.6065 | 8.0432 | 0.8856 | +28.81% | residual|reg:absoluteerror|openaq_strict_only|iter=821 |
| CatBoost_V1 | 4424 | 7.3381 | 10.4629 | 0.8065 | +6.82% | residual|Huber:delta=5.0|openaq_strict_only|iter=333 |
| CatBoost_V2 | 4424 | 5.6863 | 8.1838 | 0.8816 | +27.79% | residual|Huber:delta=5.0|openaq_strict_only|iter=678 |
| CatBoost_V3 | 4424 | 5.5807 | 8.0418 | 0.8857 | +29.13% | residual|Huber:delta=5.0|openaq_strict_only|iter=799 |
| Ensemble_V2 | 4424 | 5.6602 | 8.1449 | 0.8827 | +28.12% | 0.6299*XGB_V2 + 0.3701*Cat_V2 (convex L1 opt on valid) |
| Ensemble_V3 | 4424 | 5.5697 | 8.0114 | 0.8865 | +29.27% | 0.6053*XGB_V3 + 0.3947*Cat_V3 (convex L1 opt on valid) |

## 2. Test `openaq_main3` (`n = 3,987` — 3 trạm OpenAQ chính)
| model | n | mae | rmse | r2 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0_Persistence | 3987 | 8.1732 | 11.5101 | 0.7731 | +0.00% |
| B1_Seasonal_24h | 3987 | 14.9773 | 20.5033 | 0.2800 | -83.25% |
| B1_Lag24_Offset | 3987 | 16.7752 | 22.3892 | 0.1414 | -105.25% |
| B2a_MA_3h | 3987 | 11.6297 | 15.8423 | 0.5701 | -42.29% |
| B2c_EWMA_09 | 3987 | 8.4874 | 11.8696 | 0.7587 | -3.84% |
| V1_Ridge_OpenAQTrain | 3987 | 7.5794 | 10.7181 | 0.8032 | +7.27% |
| XGBoost_V1 | 3987 | 7.4980 | 10.6417 | 0.8060 | +8.26% |
| XGBoost_V2 | 3987 | 5.7143 | 8.2065 | 0.8846 | +30.09% |
| XGBoost_V3 | 3987 | 5.6297 | 8.0693 | 0.8885 | +31.12% |
| CatBoost_V1 | 3987 | 7.5115 | 10.6687 | 0.8050 | +8.10% |
| CatBoost_V2 | 3987 | 5.7143 | 8.2282 | 0.8840 | +30.08% |
| CatBoost_V3 | 3987 | 5.6008 | 8.0628 | 0.8887 | +31.47% |
| Ensemble_V2 | 3987 | 5.6918 | 8.1893 | 0.8851 | +30.36% |
| Ensemble_V3 | 3987 | 5.5943 | 8.0375 | 0.8894 | +31.55% |

## 3. Test `openaq_unseen` (`n = 437` — Zero-shot Minh Khai & Lưu Quang Vũ)
| model | n | mae | rmse | r2 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0_Persistence | 437 | 5.1527 | 7.6899 | 0.8344 | +0.00% |
| B1_Seasonal_24h | 437 | 19.4315 | 27.2597 | -1.0808 | -277.11% |
| B1_Lag24_Offset | 437 | 19.6604 | 27.2873 | -1.0850 | -281.56% |
| B2a_MA_3h | 437 | 7.0914 | 10.2366 | 0.7066 | -37.63% |
| B2c_EWMA_09 | 437 | 5.1314 | 7.5658 | 0.8397 | +0.41% |
| V1_Ridge_OpenAQTrain | 437 | 5.5741 | 8.1478 | 0.8141 | -8.18% |
| XGBoost_V1 | 437 | 5.7376 | 8.3165 | 0.8063 | -11.35% |
| XGBoost_V2 | 437 | 5.4030 | 7.7761 | 0.8307 | -4.86% |
| XGBoost_V3 | 437 | 5.3947 | 7.8012 | 0.8296 | -4.70% |
| CatBoost_V1 | 437 | 5.7561 | 8.3537 | 0.8046 | -11.71% |
| CatBoost_V2 | 437 | 5.4308 | 7.7676 | 0.8310 | -5.40% |
| CatBoost_V3 | 437 | 5.3977 | 7.8475 | 0.8276 | -4.75% |
| Ensemble_V2 | 437 | 5.3717 | 7.7287 | 0.8327 | -4.25% |
| Ensemble_V3 | 437 | 5.3444 | 7.7694 | 0.8310 | -3.72% |
