# Kết quả tuning XGBoost / CatBoost và Ensemble V4

Branch: `feature/ensemble-v4-xgb-cat`  
Script: `python scripts/tune_ensemble_v4.py`  
Feature: bộ V3 spatial, 82 cột, giống pipeline `xgboost_catboost`.

## Protocol

- Split thời gian giữ nguyên: train đến 2026-07-22 15:00, valid đến 2026-09-23 18:00, test 2026-09-23 19:00 → 2026-11-25.
- Chọn target, loss, train regime và siêu tham số trên **valid OpenAQ-strict** (`n=4.872`).
- Trọng số ensemble chọn trên valid, bước 0.01.
- Test OpenAQ-strict `n=4.424` được chấm **một lần** sau khi khóa cấu hình.
- Metric chính: MAE µg/m³. Skill = `1 − MAE / MAE_B0`.

## Cấu hình khóa

### XGBoost V4

- Residual, `reg:pseudohubererror`, train `openaq_strict_only`
- `max_depth=10`, `min_child_weight=8`, `subsample=0.8`, `colsample_bytree=0.75`
- `reg_lambda=8`, `reg_alpha=0.5`, `gamma=0.05`, `learning_rate=0.04`
- `best_iteration=2204`, valid MAE **5.3707**

### CatBoost V4

- Residual, `Huber:delta=5`, train `openaq_strict_only`
- Ordered boosting, `depth=7`, `l2_leaf_reg=30`, `rsm=0.75`, `border_count=64`
- `max_ctr_complexity=4`, `has_time=False`, `learning_rate=0.045`
- `best_iteration=3600`, valid MAE **5.2903**

### Ensemble V4

`0.21 * XGBoost_V4 + 0.79 * CatBoost_V4`  
Valid MAE **5.2827**

## Test OpenAQ-strict (`n=4.424`)

| Model | MAE | RMSE | Skill vs B0 |
| --- | ---: | ---: | ---: |
| B0 Persistence | 7.8748 | 11.1910 | 0.000 |
| **Ensemble V3** | **5.5697** | **8.0114** | **0.293** |
| CatBoost V3 | 5.5807 | 8.0418 | 0.291 |
| XGBoost V3 | 5.6065 | 8.0432 | 0.288 |
| TimesFM-3 | 5.7092 | 8.2774 | 0.275 |
| Chronos-2 | 5.8125 | 8.4095 | 0.262 |
| Ensemble V4 | 5.8893 | 8.4769 | 0.252 |
| CatBoost V4 | 5.8970 | 8.4842 | 0.251 |
| XGBoost V4 | 5.9918 | 8.5880 | 0.239 |

Ensemble V3 trên bảng này là bản chính thức mới: train 3 trạm, blend `0.6053 XGB + 0.3947 Cat`. Ensemble V4 vẫn là bản train 6 trạm trên pipeline local.

## MAE test theo trạm (OpenAQ-strict)

| Trạm | n | Ensemble V4 | CatBoost V4 | XGBoost V4 | B0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lưu Quang Vũ | 106 | 3.8210 | 3.8036 | 3.9456 | 4.1546 |
| Minh Khai | 331 | 5.1420 | 5.1529 | 5.2368 | 5.4723 |
| Nhân Chính | 1370 | 3.8275 | 3.8312 | 3.9546 | 5.6100 |
| ĐHBK | 1233 | 8.6670 | 8.6795 | 8.7752 | 12.8169 |
| OceanPark | 1384 | 5.7927 | 5.8015 | 5.8659 | 6.5734 |

Nguyễn Văn Cừ không có hàng OpenAQ-strict trên test.

## File

- `reports/ensemble_v4/tuning_trials.csv`
- `reports/ensemble_v4/ensemble_weight_valid.csv`
- `reports/ensemble_v4/metrics.csv`
- `reports/ensemble_v4/metrics_by_station.csv`
- `reports/ensemble_v4/preds_valid.parquet`, `preds_test.parquet`
- `reports/ensemble_v4/summary.json`
- `models/ensemble_v4/xgb_v4.json`, `models/ensemble_v4/cat_v4.cbm`
