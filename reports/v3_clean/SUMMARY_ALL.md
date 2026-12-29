# V3-Clean Unified Summary (Valid -> Test)

- Chuẩn chọn duy nhất: `argmin valid_mae_openaq_strict` (`pm25_source == 'openaq'` & `next_source == 'openaq'`).
- Không dùng `overfit_gap`, không mở rộng biên lưới, không gộp Train+Valid.

## 1. Tổng hợp 5 mô hình trên tập Valid
| model | eval_scope | n_samples | mae | rmse | bias | mae_ge_50 | r2 | skill_vs_b0 | fit_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | openaq_strict | 4872 | 7.3701 | 9.7722 | 0.0243 | 8.6450 | 0.7253 | 0.0000 | 0.0000 |
| V1_Linear_f4 | openaq_strict | 4872 | 7.2765 | 9.5525 | 1.2365 | 8.3176 | 0.7375 | 0.0127 | 0.0518 |
| LightGBM_V1_f4 | openaq_strict | 4872 | 6.9156 | 9.2317 | 0.6533 | 8.1829 | 0.7548 | 0.0617 | 2.1801 |
| Ridge_V2_g1_5 | openaq_strict | 4872 | 6.3858 | 8.4119 | 0.3733 | 7.9448 | 0.7964 | 0.1336 | 1.2709 |
| LightGBM_V3_g1_5 | openaq_strict | 4872 | 5.6329 | 7.6598 | 0.0197 | 7.7503 | 0.8312 | 0.2357 | 18.7151 |
| B0_Persistence | all_sources | 9090 | 5.3416 | 8.7074 | -0.0063 | 7.2836 | 0.8398 | 0.0000 | 0.0000 |
| V1_Linear_f4 | all_sources | 9090 | 5.6276 | 8.5911 | 1.2154 | 7.2635 | 0.8440 | -0.0535 | 0.0518 |
| LightGBM_V1_f4 | all_sources | 9090 | 4.9217 | 8.2831 | 0.5423 | 6.5180 | 0.8550 | 0.0786 | 2.1801 |
| Ridge_V2_g1_5 | all_sources | 9090 | 5.2178 | 7.9534 | 0.1358 | 7.5383 | 0.8663 | 0.0232 | 1.2709 |
| LightGBM_V3_g1_5 | all_sources | 9090 | 4.0620 | 7.2253 | 0.0069 | 6.1353 | 0.8897 | 0.2395 | 18.7151 |

## 2. Linear/OLS & Ridge (Valid-Only)
### 2.1 Thí nghiệm 3A — Feature progression (`f3..g1_5`, `direct`)
| feature_set | n_features | model | alpha | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all | valid_skill_openaq_strict | fit_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| f3 | 3 | LinearRegression | 0.0000 | 10.4509 | 11.4816 | 9.0139 | -0.5579 | 0.0998 |
| f3 | 3 | Ridge | 1.0000 | 10.4509 | 11.4816 | 9.0140 | -0.5579 | 0.0397 |
| f4 | 4 | LinearRegression | 0.0000 | 6.6023 | 7.2765 | 5.6276 | 0.0127 | 0.0518 |
| f4 | 4 | Ridge | 1.0000 | 6.6027 | 7.2769 | 5.6280 | 0.0126 | 0.0507 |
| f5 | 5 | LinearRegression | 0.0000 | 6.6038 | 7.2566 | 5.6794 | 0.0154 | 0.0614 |
| f5 | 5 | Ridge | 1.0000 | 6.6043 | 7.2571 | 5.6799 | 0.0153 | 0.0507 |
| f6 | 6 | LinearRegression | 0.0000 | 6.5877 | 7.1803 | 5.6175 | 0.0258 | 0.0680 |
| f6 | 6 | Ridge | 1.0000 | 6.5882 | 7.1808 | 5.6180 | 0.0257 | 0.0653 |
| g1 | 21 | LinearRegression | 0.0000 | 6.3912 | 6.4357 | 5.0601 | 0.1268 | 0.3204 |
| g1 | 21 | Ridge | 1.0000 | 6.3997 | 6.4866 | 5.0849 | 0.1199 | 0.2863 |
| g1_2 | 31 | LinearRegression | 0.0000 | 6.4277 | 6.4545 | 5.0359 | 0.1242 | 0.5883 |
| g1_2 | 31 | Ridge | 1.0000 | 6.4330 | 6.5046 | 5.0586 | 0.1174 | 0.3968 |
| g1_3 | 47 | LinearRegression | 0.0000 | 6.3137 | 6.4748 | 5.2351 | 0.1215 | 0.7295 |
| g1_3 | 47 | Ridge | 1.0000 | 6.3170 | 6.5257 | 5.2596 | 0.1146 | 0.6100 |
| g1_4 | 55 | LinearRegression | 0.0000 | 6.2836 | 6.4584 | 5.2593 | 0.1237 | 0.9215 |
| g1_4 | 55 | Ridge | 1.0000 | 6.2874 | 6.5095 | 5.2846 | 0.1168 | 0.7941 |
| g1_5 | 78 | LinearRegression | 0.0000 | 6.2839 | 6.3858 | 5.2178 | 0.1336 | 1.9183 |
| g1_5 | 78 | Ridge | 1.0000 | 6.2884 | 6.4318 | 5.2397 | 0.1273 | 1.3043 |

### 2.2 Ridge theo nhóm `g1..g1_5` (tuned `alpha` theo `openaq_strict`, `residual`)
| feature_set | n_features | alpha | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all | valid_skill_openaq_strict |
| --- | --- | --- | --- | --- | --- | --- |
| g1 | 21 | 0.0000 | 6.3912 | 6.4357 | 5.0601 | 0.1268 |
| g1_2 | 31 | 0.0000 | 6.4277 | 6.4545 | 5.0359 | 0.1242 |
| g1_3 | 47 | 0.0000 | 6.3137 | 6.4748 | 5.2351 | 0.1215 |
| g1_4 | 55 | 0.0000 | 6.2836 | 6.4584 | 5.2593 | 0.1237 |
| g1_5 | 78 | 0.0000 | 6.2839 | 6.3858 | 5.2178 | 0.1336 |

## 3. LightGBM Ablation, Nhóm đặc trưng & Staged Tuning 5 bước (Valid)
### 3.1 Ablation khung bài toán (`g1_5`, `n_estimators=3000`, `early_stopping=50` trên `openaq_strict`)
| target_mode | objective | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_rmse_openaq_strict | valid_mae_all | valid_skill_openaq_strict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| direct | regression_l1 | 1369 | 4.2313 | 5.7870 | 7.8553 | 4.2099 | 0.2148 |
| residual | regression_l1 | 749 | 4.5542 | 5.7438 | 7.8018 | 4.1166 | 0.2207 |
| residual | huber | 1405 | 3.7939 | 5.6290 | 7.6245 | 4.1274 | 0.2362 |
| residual | regression | 989 | 3.6185 | 5.7970 | 7.8033 | 4.4887 | 0.2134 |

### 3.2 `LightGBM_V1_f4` & 5 nhóm đặc trưng (`g1..g1_5`, `residual`, `regression_l1`)
| feature_set | n_features | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all | valid_skill_openaq_strict |
| --- | --- | --- | --- | --- | --- | --- |
| f4 | 4 | 547 | 5.9314 | 6.9156 | 4.9217 | 0.0617 |
| g1 | 21 | 1647 | 5.0110 | 6.2010 | 4.5895 | 0.1586 |
| g1_2 | 31 | 524 | 5.3234 | 6.2128 | 4.4490 | 0.1570 |
| g1_3 | 47 | 504 | 5.1710 | 6.1680 | 4.4360 | 0.1631 |
| g1_4 | 55 | 919 | 4.8639 | 6.1079 | 4.4102 | 0.1713 |
| g1_5 | 78 | 749 | 4.5542 | 5.7438 | 4.1166 | 0.2207 |

### 3.3 Bước 1: `max_depth` x `num_leaves` (Top 10 theo `valid_mae_openaq_strict`)
| max_depth | num_leaves | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all | valid_rmse_openaq_strict |
| --- | --- | --- | --- | --- | --- | --- |
| -1.0000 | 63.0000 | 1294.0000 | 3.7525 | 5.6793 | 4.0820 | 7.7193 |
| 7.0000 | 31.0000 | 1624.0000 | 4.2063 | 5.6936 | 4.0954 | 7.7539 |
| -1.0000 | 47.0000 | 1568.0000 | 3.8249 | 5.7131 | 4.1046 | 7.7393 |
| 5.0000 | 31.0000 | 1810.0000 | 4.4888 | 5.7142 | 4.1221 | 7.7694 |
| 6.0000 | 63.0000 | 1486.0000 | 4.2231 | 5.7267 | 4.1128 | 7.7695 |
| 6.0000 | 15.0000 | 1847.0000 | 4.6311 | 5.7274 | 4.1203 | 7.7701 |
| 7.0000 | 47.0000 | 853.0000 | 4.3338 | 5.7345 | 4.1063 | 7.7772 |
| 8.0000 | 63.0000 | 638.0000 | 4.2620 | 5.7352 | 4.1007 | 7.7680 |
| 6.0000 | 47.0000 | 897.0000 | 4.4601 | 5.7360 | 4.1128 | 7.7768 |
| 6.0000 | 31.0000 | 1042.0000 | 4.4692 | 5.7383 | 4.1191 | 7.7928 |

### 3.4 Bước 2: `min_child_samples`
| min_child_samples | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all | valid_rmse_openaq_strict |
| --- | --- | --- | --- | --- | --- |
| 10.0000 | 297.0000 | 4.6474 | 5.8064 | 4.1313 | 7.8765 |
| 20.0000 | 1294.0000 | 3.7525 | 5.6793 | 4.0820 | 7.7193 |
| 30.0000 | 678.0000 | 4.1327 | 5.6990 | 4.0793 | 7.7567 |
| 50.0000 | 1275.0000 | 3.8637 | 5.6634 | 4.0833 | 7.7031 |
| 80.0000 | 820.0000 | 4.1782 | 5.6978 | 4.0923 | 7.7336 |
| 120.0000 | 432.0000 | 4.5861 | 5.7269 | 4.1033 | 7.7718 |
| 200.0000 | 832.0000 | 4.4144 | 5.6883 | 4.0959 | 7.7249 |

### 3.5 Bước 3a (`colsample_bytree`) & Bước 3b (`subsample`)
| param_value | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all |
| --- | --- | --- | --- | --- |
| 0.5000 | 1600.0000 | 3.7313 | 5.6690 | 4.1087 |
| 0.6000 | 951.0000 | 4.0638 | 5.6902 | 4.1083 |
| 0.7000 | 2000.0000 | 3.5836 | 5.6650 | 4.0914 |
| 0.8000 | 1118.0000 | 3.9072 | 5.6434 | 4.0679 |
| 0.9000 | 1277.0000 | 3.8507 | 5.6498 | 4.0655 |
| 1.0000 | 1275.0000 | 3.8637 | 5.6634 | 4.0833 |

| param_value | subsample_freq | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all |
| --- | --- | --- | --- | --- | --- |
| 0.6000 | 1.0000 | 1076.0000 | 4.0304 | 5.6512 | 4.0931 |
| 0.7000 | 1.0000 | 900.0000 | 4.1044 | 5.6717 | 4.0991 |
| 0.8000 | 1.0000 | 756.0000 | 4.1848 | 5.6838 | 4.0999 |
| 0.9000 | 1.0000 | 934.0000 | 4.0322 | 5.6762 | 4.0767 |
| 1.0000 | 0.0000 | 1118.0000 | 3.9072 | 5.6434 | 4.0679 |

### 3.6 Bước 4a (`reg_lambda`) & Bước 4b (`reg_alpha`)
| param_value | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all |
| --- | --- | --- | --- | --- |
| 0.0000 | 1118.0000 | 3.9072 | 5.6434 | 4.0679 |
| 0.1000 | 674.0000 | 4.2186 | 5.7027 | 4.0917 |
| 0.5000 | 739.0000 | 4.2084 | 5.6945 | 4.1032 |
| 1.0000 | 940.0000 | 4.0423 | 5.6563 | 4.0811 |
| 5.0000 | 1035.0000 | 3.9504 | 5.6626 | 4.0789 |
| 10.0000 | 793.0000 | 4.1746 | 5.6864 | 4.0922 |
| 20.0000 | 1055.0000 | 4.0359 | 5.6596 | 4.0827 |

| param_value | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all |
| --- | --- | --- | --- | --- |
| 0.0000 | 1118.0000 | 3.9072 | 5.6434 | 4.0679 |
| 0.1000 | 1064.0000 | 3.9910 | 5.6752 | 4.0910 |
| 0.5000 | 795.0000 | 4.1343 | 5.6819 | 4.0901 |
| 1.0000 | 1074.0000 | 3.9638 | 5.6901 | 4.0978 |
| 5.0000 | 1284.0000 | 3.8842 | 5.6501 | 4.0819 |
| 10.0000 | 540.0000 | 4.4473 | 5.6980 | 4.0931 |

### 3.7 Bước 5: `learning_rate` (`n_estimators=5000`, `early_stopping=80`)
| learning_rate | best_iteration | train_mae_openaq_strict | valid_mae_openaq_strict | valid_mae_all | fit_time_sec |
| --- | --- | --- | --- | --- | --- |
| 0.0500 | 1492.0000 | 3.7436 | 5.6329 | 4.0620 | 31.0474 |
| 0.0300 | 1754.0000 | 3.9829 | 5.6616 | 4.0700 | 46.9735 |
| 0.0100 | 3820.0000 | 4.1185 | 5.6705 | 4.0699 | 85.6028 |

### 3.8 Cấu hình chốt `lgbm_v3_best_config.json`
```json
{
  "feature_set": "g1_5",
  "n_features": 78,
  "target_mode": "residual",
  "objective": "regression_l1",
  "params": {
    "n_estimators": 5000,
    "learning_rate": 0.05,
    "max_depth": -1,
    "num_leaves": 63,
    "min_child_samples": 50,
    "colsample_bytree": 0.8,
    "subsample": 1.0,
    "subsample_freq": 0,
    "reg_lambda": 0.0,
    "reg_alpha": 0.0,
    "objective": "regression_l1",
    "random_state": 42,
    "n_jobs": 4,
    "deterministic": true,
    "force_row_wise": true,
    "verbose": -1
  },
  "early_stopping_rounds": 80,
  "early_stopping_scope": "valid_openaq_strict",
  "best_iteration": 1492,
  "fit_time_sec_3runs": 18.71507130000585,
  "valid_mae_openaq_strict": 5.632944622816223,
  "valid_mae_all": 4.062034399199901,
  "lightgbm_v1_f4_fit_time_sec_3runs": 2.1801308666472323,
  "lightgbm_v1_f4_best_iteration": 547
}
```

## 4. Đánh giá 1 lần trên tập Test
### 4.1 `test_summary_overall.csv`
| model | eval_scope | n_samples | mae | rmse | bias | mae_ge_50 | r2 | skill_vs_b0 | fit_time_sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | openaq_strict | 4424 | 7.8748 | 11.1910 | -0.0415 | 11.2445 | 0.7786 | 0.0000 | 0.0000 |
| V1_Linear_f4 | openaq_strict | 4424 | 7.6712 | 10.8049 | 0.7167 | 10.6724 | 0.7936 | 0.0259 | 0.0518 |
| LightGBM_V1_f4 | openaq_strict | 4424 | 7.4330 | 10.6396 | 0.3507 | 10.6736 | 0.7999 | 0.0561 | 2.1801 |
| Ridge_V2_g1_5 | openaq_strict | 4424 | 6.9121 | 9.6014 | 0.2584 | 9.6625 | 0.8370 | 0.1223 | 1.2709 |
| LightGBM_V3_g1_5 | openaq_strict | 4424 | 6.3136 | 9.1372 | -0.2471 | 9.2830 | 0.8524 | 0.1983 | 18.7151 |
| B0_Persistence | all_sources | 9096 | 4.9783 | 8.7791 | -0.0067 | 7.1488 | 0.8664 | 0.0000 | 0.0000 |
| V1_Linear_f4 | all_sources | 9096 | 5.1835 | 8.5732 | 0.7249 | 7.0641 | 0.8726 | -0.0412 | 0.0518 |
| LightGBM_V1_f4 | all_sources | 9096 | 4.6211 | 8.4339 | 0.3594 | 6.5991 | 0.8767 | 0.0718 | 2.1801 |
| Ridge_V2_g1_5 | all_sources | 9096 | 4.7999 | 7.8361 | 0.0630 | 6.5924 | 0.8935 | 0.0358 | 1.2709 |
| LightGBM_V3_g1_5 | all_sources | 9096 | 3.9246 | 7.3890 | -0.0597 | 5.7127 | 0.9053 | 0.2117 | 18.7151 |

### 4.2 `test_breakdown_6stations.csv`
| model | station_name | location_id | n_samples | pct_openaq_strict | mae | rmse | bias | mae_ge_50 | r2 | b0_mae | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | DHBK | 4946813 | 1516 | 81.3325 | 11.2613 | 15.1482 | -0.0203 | 14.5599 | 0.6021 | 11.2613 | 0.0000 |
| B0_Persistence | Luu Quang Vu | 2161292 | 1516 | 6.9921 | 2.2905 | 6.0789 | -0.0049 | 3.4572 | 0.9348 | 2.2905 | 0.0000 |
| B0_Persistence | Minh Khai | 2161306 | 1516 | 21.8338 | 3.1998 | 6.5495 | -0.0049 | 4.8025 | 0.9191 | 3.1998 | 0.0000 |
| B0_Persistence | Nguyen Van Cu | 4946811 | 1516 | 0.0000 | 1.6005 | 3.1616 | -0.0080 | 2.4156 | 0.9845 | 1.6005 | 0.0000 |
| B0_Persistence | Nhan Chinh | 4946812 | 1516 | 90.3694 | 5.2843 | 7.0487 | -0.0074 | 4.3496 | 0.8441 | 5.2843 | 0.0000 |
| B0_Persistence | OceanPark | 6123215 | 1516 | 91.2929 | 6.2337 | 9.6661 | 0.0056 | 10.2156 | 0.8729 | 6.2337 | 0.0000 |
| Ridge_V2_g1_5 | DHBK | 4946813 | 1516 | 81.3325 | 9.2772 | 12.4281 | -0.2508 | 11.7014 | 0.7322 | 11.2613 | 0.1762 |
| Ridge_V2_g1_5 | Luu Quang Vu | 2161292 | 1516 | 6.9921 | 2.9216 | 6.2595 | -0.2431 | 4.3663 | 0.9309 | 2.2905 | -0.2755 |
| Ridge_V2_g1_5 | Minh Khai | 2161306 | 1516 | 21.8338 | 3.6984 | 6.6163 | 0.6071 | 4.7985 | 0.9174 | 3.1998 | -0.1558 |
| Ridge_V2_g1_5 | Nguyen Van Cu | 4946811 | 1516 | 0.0000 | 2.1432 | 3.4085 | -0.0028 | 2.6824 | 0.9820 | 1.6005 | -0.3391 |
| Ridge_V2_g1_5 | Nhan Chinh | 4946812 | 1516 | 90.3694 | 4.6874 | 6.2690 | -0.1921 | 4.3787 | 0.8767 | 5.2843 | 0.1129 |
| Ridge_V2_g1_5 | OceanPark | 6123215 | 1516 | 91.2929 | 6.0716 | 8.9494 | 0.4595 | 9.3022 | 0.8910 | 6.2337 | 0.0260 |
| LightGBM_V3_g1_5 | DHBK | 4946813 | 1516 | 81.3325 | 8.6706 | 12.1194 | -0.2157 | 11.1646 | 0.7453 | 11.2613 | 0.2300 |
| LightGBM_V3_g1_5 | Luu Quang Vu | 2161292 | 1516 | 6.9921 | 1.7440 | 5.8412 | 0.1371 | 2.4417 | 0.9398 | 2.2905 | 0.2386 |
| LightGBM_V3_g1_5 | Minh Khai | 2161306 | 1516 | 21.8338 | 2.6838 | 6.2976 | -0.0488 | 4.0256 | 0.9252 | 3.1998 | 0.1613 |
| LightGBM_V3_g1_5 | Nguyen Van Cu | 4946811 | 1516 | 0.0000 | 1.0195 | 2.4046 | 0.1845 | 1.4934 | 0.9910 | 1.6005 | 0.3630 |
| LightGBM_V3_g1_5 | Nhan Chinh | 4946812 | 1516 | 90.3694 | 3.8464 | 5.2188 | -0.2841 | 3.5736 | 0.9146 | 5.2843 | 0.2721 |
| LightGBM_V3_g1_5 | OceanPark | 6123215 | 1516 | 91.2929 | 5.5834 | 8.5969 | -0.1314 | 8.9163 | 0.8994 | 6.2337 | 0.1043 |

### 4.3 `test_breakdown_4sources.csv`
| model | source_group | n_samples | pct_rows | mae | rmse | bias | mae_ge_50 | r2 | b0_mae | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0_Persistence | openaq -> openaq | 4424 | 48.6368 | 7.8748 | 11.1910 | -0.0415 | 11.2445 | 0.7786 | 7.8748 | 0.0000 |
| B0_Persistence | openweather -> openweather | 4416 | 48.5488 | 1.6228 | 3.2167 | 0.0211 | 2.4938 | 0.9826 | 1.6228 | 0.0000 |
| B0_Persistence | cams_openmeteo | 81 | 0.8905 | 3.2313 | 6.6163 | 0.0680 | 30.6145 | -0.9032 | 3.2313 | 0.0000 |
| B0_Persistence | cross_source | 175 | 1.9239 | 17.2382 | 23.6347 | 0.1382 | 30.1819 | -0.0176 | 17.2382 | 0.0000 |
| Ridge_V2_g1_5 | openaq -> openaq | 4424 | 48.6368 | 6.9121 | 9.6014 | 0.2584 | 9.6625 | 0.8370 | 7.8748 | 0.1223 |
| Ridge_V2_g1_5 | openweather -> openweather | 4416 | 48.5488 | 2.2244 | 3.5083 | -0.1591 | 2.9582 | 0.9792 | 1.6228 | -0.3707 |
| Ridge_V2_g1_5 | cams_openmeteo | 81 | 0.8905 | 3.5769 | 6.4710 | 0.5748 | 31.5607 | -0.8205 | 3.2313 | -0.1069 |
| Ridge_V2_g1_5 | cross_source | 175 | 1.9239 | 16.9626 | 23.0472 | 0.4891 | 29.3147 | 0.0324 | 17.2382 | 0.0160 |
| LightGBM_V3_g1_5 | openaq -> openaq | 4424 | 48.6368 | 6.3136 | 9.1372 | -0.2471 | 9.2830 | 0.8524 | 7.8748 | 0.1983 |
| LightGBM_V3_g1_5 | openweather -> openweather | 4416 | 48.5488 | 1.0226 | 2.4948 | 0.1332 | 1.5334 | 0.9895 | 1.6228 | 0.3699 |
| LightGBM_V3_g1_5 | cams_openmeteo | 81 | 0.8905 | 3.0070 | 5.8572 | 0.2806 | 24.9600 | -0.4915 | 3.2313 | 0.0694 |
| LightGBM_V3_g1_5 | cross_source | 175 | 1.9239 | 17.1861 | 23.5431 | -0.3493 | 30.6600 | -0.0097 | 17.2382 | 0.0030 |

### 4.4 `test_breakdown_hour_delta.csv`
| breakdown_type | bucket | model | n_samples | mae | rmse | bias | b0_mae | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hour_group | 20h-08h (Night) | B0_Persistence | 4932 | 5.2820 | 9.5906 | -0.2801 | 5.2820 | 0.0000 |
| hour_group | 20h-08h (Night) | Ridge_V2_g1_5 | 4932 | 5.1642 | 8.5768 | 0.0747 | 5.2820 | 0.0223 |
| hour_group | 20h-08h (Night) | LightGBM_V3_g1_5 | 4932 | 4.3688 | 8.2869 | -0.2909 | 5.2820 | 0.1729 |
| hour_group | 09h-19h (Day) | B0_Persistence | 4164 | 4.6187 | 7.7081 | 0.3172 | 4.6187 | 0.0000 |
| hour_group | 09h-19h (Day) | Ridge_V2_g1_5 | 4164 | 4.3684 | 6.8560 | 0.0491 | 4.6187 | 0.0542 |
| hour_group | 09h-19h (Day) | LightGBM_V3_g1_5 | 4164 | 3.3985 | 6.1583 | 0.2141 | 4.6187 | 0.2642 |
| delta_bin | 0-2 | B0_Persistence | 4420 | 0.7559 | 0.9386 | -0.1100 | 0.7559 | 0.0000 |
| delta_bin | 0-2 | Ridge_V2_g1_5 | 4420 | 1.8871 | 2.5349 | 0.1060 | 0.7559 | -1.4965 |
| delta_bin | 0-2 | LightGBM_V3_g1_5 | 4420 | 0.9956 | 1.6765 | 0.0211 | 0.7559 | -0.3170 |
| delta_bin | 2-5 | B0_Persistence | 2009 | 3.2135 | 3.3192 | -0.3948 | 3.2135 | 0.0000 |
| delta_bin | 2-5 | Ridge_V2_g1_5 | 2009 | 2.9645 | 3.7020 | -0.2169 | 3.2135 | 0.0775 |
| delta_bin | 2-5 | LightGBM_V3_g1_5 | 2009 | 2.2627 | 3.0996 | -0.0772 | 3.2135 | 0.2959 |
| delta_bin | 5-10 | B0_Persistence | 1286 | 7.1770 | 7.3146 | -0.0978 | 7.1770 | 0.0000 |
| delta_bin | 5-10 | Ridge_V2_g1_5 | 1286 | 6.0045 | 6.7833 | -0.0364 | 7.1770 | 0.1634 |
| delta_bin | 5-10 | LightGBM_V3_g1_5 | 1286 | 5.1613 | 6.1359 | -0.3187 | 7.1770 | 0.2809 |
| delta_bin | 10-20 | B0_Persistence | 906 | 13.9372 | 14.2044 | 1.5497 | 13.9372 | 0.0000 |
| delta_bin | 10-20 | Ridge_V2_g1_5 | 906 | 11.5525 | 12.3539 | 0.9112 | 13.9372 | 0.1711 |
| delta_bin | 10-20 | LightGBM_V3_g1_5 | 906 | 10.1983 | 11.3148 | 0.7231 | 13.9372 | 0.2683 |
| delta_bin | >20 | B0_Persistence | 475 | 28.6931 | 29.8562 | -0.1254 | 28.6931 | 0.0000 |
| delta_bin | >20 | Ridge_V2_g1_5 | 475 | 23.5257 | 25.3461 | -0.5026 | 28.6931 | 0.1801 |
| delta_bin | >20 | LightGBM_V3_g1_5 | 475 | 22.8945 | 25.1515 | -1.5299 | 28.6931 | 0.2021 |

## 5. Thông tin tái lập (`reproducibility_info.json`)
```json
{
  "python": "3.12.10",
  "packages": {
    "pandas": "3.1.2",
    "numpy": "2.5.5",
    "scikit_learn": "1.9.1",
    "lightgbm": "4.7.0"
  },
  "splits_v2_sha256_12": {
    "train.parquet": "f53852f7ceb7",
    "valid.parquet": "e38887d0abd4",
    "test.parquet": "74f64a9d892d"
  },
  "git_commit": "8621ab8"
}
```
