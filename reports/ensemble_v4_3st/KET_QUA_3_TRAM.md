# Ensemble V4 tune lại trên 3 trạm (Nhân Chính, ĐHBK, OceanPark)

Ngày chạy: 23/12/2026. Lệnh: `python scripts/tune_ensemble_v4.py --three-stations`.

## Cách làm

- Lọc 3 trạm trước khi tạo đặc trưng, nên train, valid, test và đặc trưng liên trạm chỉ dùng 3 trạm này.
- Pipeline là bản V3 cũ (82 đặc trưng), giống Ensemble V4 train 6 trạm.
- Chọn cấu hình và trọng số trên valid OpenAQ-strict (4.276 hàng). Test OpenAQ-strict (3.987 hàng) được chấm sau khi khóa.
- Train OpenAQ-strict còn 19.081 hàng (bản 6 trạm: 29.074).

## Cấu hình khóa

- XGBoost: residual, pseudo-Huber, `source_weighted`, `max_depth=10`, `min_child_weight=8`, `reg_lambda=20`, `learning_rate=0.02`, `best_iteration=5367`
- CatBoost: residual, `Huber:delta=5`, `openaq_strict_only`, Plain, `depth=8`, `l2_leaf_reg=20`, `learning_rate=0.07`, `best_iteration=1717`
- Ensemble: `0.36 * XGBoost + 0.64 * CatBoost`

## MAE trên cùng hàng 3 trạm

| Bản | Tập | XGBoost | CatBoost | Ensemble |
| --- | --- | ---: | ---: | ---: |
| V4 train 6 trạm | valid | 5.5413 | 5.4555 | 5.4487 |
| V4 train 3 trạm | valid | 5.5320 | 5.5046 | 5.4916 |
| V4 train 6 trạm | test | 6.1089 | 6.0145 | 6.0063 |
| V4 train 3 trạm | test | 6.1960 | 6.0988 | 6.1049 |
| V3 mới của `origin/xgboost_catboost` (commit 8b5d37f) | test | 5.6297 | 5.6008 | 5.5943 |

Tham chiếu test: TimesFM-3 5.7656, Chronos-2 5.8238, B0 8.1732.

Chênh lệch Ensemble (3 trạm trừ 6 trạm) trên test: +0.0986, khoảng tin cậy 95% [+0.0442, +0.1507] (bootstrap theo ngày, 60 ngày).

## Test theo trạm (Ensemble V4)

| Trạm | n | Train 6 trạm | Train 3 trạm |
| --- | ---: | ---: | ---: |
| ĐHBK | 1233 | 8.6670 | 8.9642 |
| Nhân Chính | 1370 | 3.8275 | 3.8477 |
| OceanPark | 1384 | 5.7927 | 5.7921 |

## Giới hạn

- Lần chạy này đổi cùng lúc hai thứ: bớt hàng train và bớt đặc trưng từ trạm khác. Chưa tách được thứ nào làm MAE tăng.
- V3 mới dùng bộ đặc trưng khác, nên không phải phép so sánh một biến với V4. V3 mới chưa được kiểm tra rò rỉ dữ liệu trong lần này.
- Test này đã được xem nhiều lần qua các bản model.
