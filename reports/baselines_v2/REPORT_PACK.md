# Gói dữ liệu cho báo cáo: Baseline B0/B1/B2, PM2.5 t+1 Hà Nội

Sinh tự động bởi `scripts/train_baselines.py`. Mọi con số dưới đây lấy từ chạy thật trên `data/interim/splits_v2`. Không có con số nào ước lượng tay.

## 1. Bài toán và cách đánh giá

- Dự báo PM2.5 tại giờ t+1 cho từng trạm, đơn vị µg/m³. Chỉ dùng thông tin tại hoặc trước giờ t.
- Metric: MAE (chính), RMSE (phạt sai số lớn), bias = trung bình (dự báo − thực tế), P90 sai số tuyệt đối, MAE trên giờ ô nhiễm cao (thực tế ≥ 50). Skill = 1 − MAE_model / MAE_B0, tính trên cùng các hàng.
- **Quy tắc nhãn:** kết quả chính chỉ tính trên giờ mà cả input (giờ t) và nhãn (t+1) đều là số đo OpenAQ thật. Không dùng chuỗi đã bù OpenWeather/CAMS làm nhãn chính (chỉ làm ablation).
- **Phạm vi chính:** 3 trạm OpenAQ đủ phủ: Nhan Chinh, DHBK, OceanPark.
- **Chia dữ liệu theo thời gian**, mốc cắt cố định: train 2025-10-01 00:00:00+07:00 → 2026-07-22 15:00:00+07:00; valid → 2026-09-23 18:00:00+07:00; test 2026-09-23 19:00:00+07:00 → 2026-11-25 23:00:00+07:00. Không xáo dữ liệu, vì các giờ liền nhau gần như giống nhau nên chia ngẫu nhiên sẽ làm rò rỉ.
- **Chọn tham số chỉ trên valid**, test chỉ chạy một lần với cấu hình đã chốt.
- Mọi baseline so trên **cùng một tập hàng** (hàng có đủ dữ liệu cho tất cả mô hình), nên chênh lệch là do mô hình, không do khác mẫu.

## 2. Dữ liệu và tiền xử lý

### 2.1 Nguồn
- Số đo PM2.5 theo giờ từ OpenAQ (mẫu 5 phút được lấy trung bình trong giờ) cho 6 trạm Hà Nội. Thời tiết ERA5, nền CAMS được ghép theo giờ. File gốc: `data/interim/hourly_train_six.parquet`, tách bằng `scripts/rebuild_splits.py` (bản v2 của Rapidsnopp).
- Số dòng: train 42,375, valid 9,090, test 9,102 (6 trạm × số giờ).

### 2.2 Đặc điểm dữ liệu (đo trên dữ liệu thật)

Theo trạm (toàn bộ khoảng thời gian, chỉ số đo OpenAQ):

| station | rows | openaq_coverage | openaq_coverage_test | mean | median | p95 | max | skew | share_ge50 | zeros | abs_delta_median | abs_delta_p90 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DHBK | 10104 | 0.91 | 0.84 | 42.20 | 33.70 | 110.80 | 249.60 | 1.89 | 0.29 | 0 | 6.08 | 18.69 |
| Luu Quang Vu | 10047 | 0.40 | 0.08 | 27.60 | 24.00 | 57.30 | 125.60 | 1.96 | 0.08 | 3 | 3.37 | 8.43 |
| Minh Khai | 10104 | 0.17 | 0.24 | 39.50 | 34.50 | 94.20 | 681.80 | 5.44 | 0.26 | 47 | 4.08 | 13.60 |
| Nguyen Van Cu | 10104 | 0.57 | 0.00 | 50.70 | 40.90 | 122.00 | 252.60 | 1.58 | 0.38 | 0 | 4.68 | 17.38 |
| Nhan Chinh | 10104 | 0.94 | 0.91 | 34.00 | 29.10 | 76.00 | 161.40 | 1.43 | 0.19 | 0 | 4.36 | 11.74 |
| OceanPark | 10104 | 0.87 | 0.91 | 53.40 | 44.10 | 128.90 | 326.10 | 1.71 | 0.40 | 18 | 4.50 | 17.71 |

(`openaq_coverage` = tỉ lệ giờ có số đo thật; `abs_delta` = |PM2.5(t) − PM2.5(t−1)|, đo độ "giật" giờ-sang-giờ.)

Phân bố PM2.5 train, 3 trạm chính: n: 19257, mean: 47.0, median: 37.8, p95: 118.5, p99: 176.0, max: 326.1, skew: 1.86, share_ge50: 0.337, share_ge100: 0.084.

Tự tương quan PM2.5 (train, 3 trạm) theo độ trễ giờ (độ trễ: hệ số): 1: 0.959, 2: 0.902, 3: 0.852, 6: 0.753, 12: 0.637, 23: 0.655, 24: 0.656, 48: 0.501, 167: 0.39, 168: 0.396.

PM2.5 trung bình theo giờ trong ngày (train, 3 trạm; giờ: µg/m³): 0: 51.5, 1: 49.3, 2: 48.1, 3: 48.3, 4: 49.9, 5: 50.4, 6: 50.4, 7: 48.7, 8: 48.2, 9: 47.6, 10: 48.4, 11: 47.3, 12: 45.5, 13: 42.4, 14: 39.2, 15: 39.3, 16: 40.8, 17: 41.2, 18: 43.2, 19: 44.4, 20: 47.3, 21: 50.0, 22: 52.8, 23: 52.5.

PM2.5 trung bình theo tháng (3 trạm, toàn bộ dữ liệu; tháng: µg/m³): 1: 73.7, 2: 55.8, 3: 40.0, 4: 48.2, 5: 30.0, 6: 29.8, 7: 27.0, 8: 26.8, 9: 35.7, 10: 38.4, 11: 38.4, 12: 76.8.

Tỉ lệ nguồn nhãn t+1 trên chuỗi bù (6 trạm, dùng cho ablation): test: cams_openmeteo: 0.008, openaq: 0.496, openweather: 0.495; train: cams_openmeteo: 0.008, openaq: 0.7, openweather: 0.293; valid: cams_openmeteo: 0.027, openaq: 0.548, openweather: 0.425.

Hình: `figures/data_profile.png` (phân bố, chu kỳ ngày, tự tương quan, theo tháng).

### 2.3 Các bước làm sạch đã áp dụng (bản v2) và lý do
- OpenAQ / OWM / CAMS values <= -900 set to NA before fill
- OpenAQ sentinel hours not imputed and removed from train/valid/test
- pm25_train rebuilt as OpenAQ -> OpenWeather -> CAMS on remaining hours
- pm25_lag1, pm25_lag24, pm25_lag168, pm25_next recomputed from cleaned pm25_train
- pm25_lag23 / b1_seasonal added for B1: yhat(t+1) = PM2.5(t-23)
- rolling stats recomputed with min_periods equal to window
- 57 giờ có giá trị −9999 (mã lỗi cảm biến, trạm Lưu Quang Vũ, 11–13/01/2026) bị bỏ hẳn khỏi dữ liệu, không bù. Danh sách: `data/interim/splits_v2/dropped_openaq_sentinel_hours.csv`.
- Trong script baseline: lag được tra **theo mốc thời gian** (không dịch theo vị trí dòng), vì sau khi bỏ 57 giờ thì chuỗi không còn liền mạch; dịch theo dòng sẽ lấy nhầm giờ.
- Không nội suy PM2.5 để tạo nhãn chính. Cửa sổ trung bình phải đủ k giờ, thiếu giờ nào thì bỏ hàng đó (không lấy trung bình cửa sổ thiếu).
- Đã bỏ các cột lag/next tính sẵn trong file vì chúng tính trên chuỗi bù; script tự tính lại từ `pm25` OpenAQ.

## 3. Quá trình thử tham số (chỉ trên VALID, 3 trạm)

Baseline không có trọng số để học; tham số duy nhất là cách nhìn lại quá khứ. Mỗi họ so trên tập hàng chung của họ.

| family | model | n | mae | rmse | bias | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | B1 lag23 | 3947 | 12.94 | 17.99 | 0.00 | -67.7% |
| B1 | B1 lag24 | 3947 | 14.63 | 19.61 | -0.14 | -89.6% |
| B1 | B1 lag167 | 3947 | 17.57 | 23.33 | -2.28 | -127.7% |
| B1 | B1 week_mean | 3947 | 12.54 | 17.09 | -1.60 | -62.4% |
| B2-MA | B2 MA 2h | 3530 | 9.15 | 11.90 | -0.03 | -25.3% |
| B2-MA | B2 MA 3h | 3530 | 10.27 | 13.24 | -0.04 | -40.7% |
| B2-MA | B2 MA 4h | 3530 | 10.73 | 13.80 | -0.04 | -47.0% |
| B2-MA | B2 MA 6h | 3530 | 10.66 | 13.91 | -0.02 | -46.0% |
| B2-MA | B2 MA 12h | 3530 | 11.81 | 15.30 | -0.02 | -61.8% |
| B2-MA | B2 MA 24h | 3530 | 11.82 | 15.41 | -0.06 | -62.0% |
| B2-EWMA | B2 EWMA a=0.3 | 3816 | 9.89 | 12.70 | -0.01 | -32.1% |
| B2-EWMA | B2 EWMA a=0.5 | 3816 | 9.03 | 11.68 | -0.01 | -20.6% |
| B2-EWMA | B2 EWMA a=0.7 | 3816 | 8.35 | 10.90 | -0.00 | -11.5% |
| B2-EWMA | B2 EWMA a=0.9 | 3816 | 7.76 | 10.21 | 0.01 | -3.6% |

Cấu hình chốt (MAE valid thấp nhất trong họ): B1: b1_week_mean, B2-MA: b2_ma2, B2-EWMA: b2_ewma09. B1 chính thức giữ PM2.5(t−23) theo tài liệu; bảng cho thấy so sánh với các biến thể. Hình: `figures/valid_sweep.png`.

### 3.2 Kiểm tra lại các cấu hình trên TEST (chỉ để xem lựa chọn trên valid có đứng vững, không dùng để chọn)
| family | model | n | mae | rmse | bias | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- | --- |
| B1 | B1 lag23 | 3723 | 15.17 | 20.74 | 0.47 | -87.1% |
| B1 | B1 lag24 | 3723 | 17.02 | 22.67 | 0.36 | -109.9% |
| B1 | B1 lag167 | 3723 | 25.83 | 33.23 | 2.00 | -218.6% |
| B1 | B1 week_mean | 3723 | 17.87 | 23.15 | 1.78 | -120.4% |
| B2-MA | B2 MA 2h | 3430 | 9.55 | 13.32 | -0.04 | -27.0% |
| B2-MA | B2 MA 3h | 3430 | 10.75 | 14.84 | -0.06 | -42.9% |
| B2-MA | B2 MA 4h | 3430 | 11.17 | 15.42 | -0.07 | -48.6% |
| B2-MA | B2 MA 6h | 3430 | 11.25 | 15.52 | -0.06 | -49.6% |
| B2-MA | B2 MA 12h | 3430 | 12.78 | 17.27 | 0.08 | -70.1% |
| B2-MA | B2 MA 24h | 3430 | 13.15 | 17.51 | 0.47 | -74.9% |
| B2-EWMA | B2 EWMA a=0.3 | 3670 | 10.52 | 14.25 | 0.14 | -35.8% |
| B2-EWMA | B2 EWMA a=0.5 | 3670 | 9.52 | 13.03 | 0.11 | -22.9% |
| B2-EWMA | B2 EWMA a=0.7 | 3670 | 8.75 | 12.12 | 0.09 | -13.0% |
| B2-EWMA | B2 EWMA a=0.9 | 3670 | 8.06 | 11.33 | 0.08 | -4.0% |

## 4. Kết quả cuối

### 4.1 TEST, 3 trạm OpenAQ (kết quả chính)
| model | n | mae | rmse | bias | p90_abs_err | mae_high_y50 | n_high_y50 | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 Persistence | 3430 | 7.52 | 10.75 | -0.01 | 17.71 | 10.92 | 831 | +0.0% |
| B1 Seasonal (t-23) | 3430 | 15.21 | 20.79 | 1.12 | 34.90 | 22.48 | 831 | -102.3% |
| B2 MA 2h | 3430 | 9.55 | 13.32 | -0.04 | 22.40 | 13.80 | 831 | -27.0% |
| B2 EWMA a=0.9 | 3430 | 7.81 | 11.08 | -0.02 | 18.46 | 11.35 | 831 | -3.8% |
| B2 MA 3h | 3430 | 10.75 | 14.84 | -0.06 | 24.70 | 15.64 | 831 | -42.9% |
| B2 MA 24h | 3430 | 13.15 | 17.51 | 0.47 | 29.28 | 19.47 | 831 | -74.9% |

### 4.2 VALID, 3 trạm (tham khảo)
| model | n | mae | rmse | bias | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0 Persistence | 3530 | 7.30 | 9.66 | -0.01 | +0.0% |
| B1 Seasonal (t-23) | 3530 | 13.08 | 18.28 | -0.26 | -79.3% |
| B2 MA 2h | 3530 | 9.15 | 11.90 | -0.03 | -25.3% |
| B2 EWMA a=0.9 | 3530 | 7.55 | 9.94 | -0.01 | -3.4% |
| B2 MA 3h | 3530 | 10.27 | 13.24 | -0.04 | -40.7% |
| B2 MA 24h | 3530 | 11.82 | 15.41 | -0.06 | -62.0% |

### 4.3 TEST, 6 trạm, chỉ giờ OpenAQ thật
| model | n | mae | rmse | bias | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0 Persistence | 3430 | 7.52 | 10.75 | -0.01 | +0.0% |
| B1 Seasonal (t-23) | 3430 | 15.21 | 20.79 | 1.12 | -102.3% |
| B2 MA 2h | 3430 | 9.55 | 13.32 | -0.04 | -27.0% |
| B2 EWMA a=0.9 | 3430 | 7.81 | 11.08 | -0.02 | -3.8% |
| B2 MA 3h | 3430 | 10.75 | 14.84 | -0.06 | -42.9% |
| B2 MA 24h | 3430 | 13.15 | 17.51 | 0.47 | -74.9% |

### 4.4 TEST, ablation chuỗi bù `pm25_train` (KHÔNG phải kết quả chính)
| model | n | mae | rmse | bias | skill_vs_b0 |
| --- | --- | --- | --- | --- | --- |
| B0 Persistence | 9096 | 4.98 | 8.78 | -0.01 | +0.0% |
| B1 Seasonal (t-23) | 9096 | 14.83 | 20.29 | 0.34 | -198.0% |
| B2 MA 2h | 9096 | 6.33 | 10.58 | -0.01 | -27.2% |
| B2 EWMA a=0.9 | 9096 | 5.18 | 8.98 | -0.01 | -4.0% |
| B2 MA 3h | 9096 | 7.27 | 11.74 | -0.01 | -46.0% |
| B2 MA 24h | 9096 | 11.04 | 15.18 | 0.09 | -121.7% |

### 4.5 Chi phí tính toán
| model | seconds_all_rows | microseconds_per_prediction |
| --- | --- | --- |
| B0 Persistence | 0.0057 | 0.094 |
| B1 lag23 | 0.0084 | 0.139 |
| B1 lag24 | 0.0082 | 0.135 |
| B1 lag167 | 0.0095 | 0.157 |
| B1 week_mean | 0.0526 | 0.868 |
| B2 MA 2h | 0.0008 | 0.013 |
| B2 MA 3h | 0.0008 | 0.013 |
| B2 MA 4h | 0.0011 | 0.017 |
| B2 MA 6h | 0.0021 | 0.034 |
| B2 MA 12h | 0.0032 | 0.053 |
| B2 MA 24h | 0.0039 | 0.065 |
| B2 EWMA a=0.3 | 0.0033 | 0.055 |
| B2 EWMA a=0.5 | 0.0034 | 0.057 |
| B2 EWMA a=0.7 | 0.0041 | 0.067 |
| B2 EWMA a=0.9 | 0.0037 | 0.061 |
(Tính trên 60,567 hàng, CPU laptop, không cần GPU; bộ nhớ không đáng kể.)

## 5. Phân tích lỗi (TEST, 3 trạm, cùng tập hàng)

Mục này so 4 mô hình đã chốt (B0, B1 t−23, MA tốt nhất, EWMA tốt nhất) trên tập hàng chung của riêng 4 mô hình, nên số hàng lớn hơn mục 4 (mục 4 có thêm MA 24h, đòi đủ 24 giờ lịch sử).

Tỉ lệ hàng theo mức biến động |PM2.5(t+1) − PM2.5(t)| (µg/m³: tỉ lệ): 0-2: 0.232, 2-5: 0.244, 5-10: 0.257, 10-20: 0.18, >20: 0.086. Lưu ý: sai số tuyệt đối của B0 đúng bằng mức biến động này.

### 5.1 Theo mức biến động giờ kế tiếp (MAE)
| bucket | n | B0 Persistence | B1 Seasonal (t-23) | B2 MA 2h | B2 EWMA a=0.9 |
| --- | --- | --- | --- | --- | --- |
| 0-2 | 839 | 0.92 | 14.75 | 3.13 | 1.18 |
| 2-5 | 883 | 3.39 | 13.98 | 4.81 | 3.49 |
| 5-10 | 930 | 7.22 | 14.68 | 9.13 | 7.54 |
| 10-20 | 652 | 13.77 | 15.12 | 16.44 | 14.26 |
| >20 | 310 | 27.39 | 21.18 | 30.59 | 27.94 |

### 5.2 Theo hướng biến động (bias âm = dự báo thấp hơn thực tế)
| direction | n | B0 Persistence | B1 Seasonal (t-23) | B2 MA 2h | B2 EWMA a=0.9 |
| --- | --- | --- | --- | --- | --- |
| tăng >5 | 937 | -12.83 | -4.47 | -15.30 | -13.29 |
| ổn định (±5) | 1729 | -0.01 | 2.29 | 0.13 | 0.02 |
| giảm >5 | 948 | 12.79 | 3.10 | 14.87 | 13.17 |

MAE theo hướng:
| direction | n | B0 Persistence | B1 Seasonal (t-23) | B2 MA 2h | B2 EWMA a=0.9 |
| --- | --- | --- | --- | --- | --- |
| tăng >5 | 937 | 12.83 | 16.71 | 15.42 | 13.29 |
| ổn định (±5) | 1729 | 2.20 | 14.37 | 3.99 | 2.37 |
| giảm >5 | 948 | 12.79 | 15.07 | 15.00 | 13.17 |

### 5.3 Theo mức ô nhiễm của nhãn
| level | n | B0 Persistence | B1 Seasonal (t-23) | B2 MA 2h | B2 EWMA a=0.9 |
| --- | --- | --- | --- | --- | --- |
| Tốt (<25) | 1197 | 6.46 | 12.53 | 8.37 | 6.71 |
| Trung bình (25-49) | 1544 | 6.84 | 12.97 | 8.61 | 7.09 |
| Cao (50-99) | 778 | 10.63 | 21.34 | 13.40 | 11.03 |
| Rất cao (>=100) | 95 | 14.55 | 33.30 | 19.43 | 15.43 |

### 5.4 Theo trạm
| station_name | n | B0 Persistence | B1 Seasonal (t-23) | B2 MA 2h | B2 EWMA a=0.9 |
| --- | --- | --- | --- | --- | --- |
| DHBK | 952 | 12.37 | 15.26 | 16.55 | 13.03 |
| Nhan Chinh | 1313 | 5.60 | 11.50 | 7.00 | 5.80 |
| OceanPark | 1349 | 6.54 | 18.66 | 7.88 | 6.68 |

### 5.5 Theo mùa
| season | n | B0 Persistence | B1 Seasonal (t-23) | B2 MA 2h | B2 EWMA a=0.9 |
| --- | --- | --- | --- | --- | --- |
| khô (11-4) | 1208 | 6.80 | 15.93 | 8.50 | 7.02 |
| mưa (5-10) | 2406 | 8.20 | 14.78 | 10.52 | 8.55 |

### 5.6 Theo giờ trong ngày
File `test_by_hour.csv`, hình `figures/test_error_breakdown.png`.

### 5.7 12 trường hợp B0 sai nhiều nhất (kèm thời tiết tại giờ t)
| station_name | t | pm25_t | pm25_t+1 | change | pred_b0 | pred_b2_ma2 | wind_speed_10m | precipitation | boundary_layer_height | b0_abs_err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OceanPark | 2026-10-15 08:00:00+07:00 | 127.10 | 73.80 | -53.30 | 127.10 | 138.20 | 1.50 | 0.00 | 255.00 | 53.30 |
| DHBK | 2026-10-08 20:00:00+07:00 | 18.72 | 65.35 | 46.63 | 18.72 | 14.56 | 3.40 | 0.00 | 30.00 | 46.63 |
| DHBK | 2026-10-10 00:00:00+07:00 | 71.00 | 25.70 | -45.31 | 71.00 | 72.91 | 2.50 | 0.00 | 35.00 | 45.31 |
| OceanPark | 2026-10-12 18:00:00+07:00 | 46.90 | 91.50 | 44.60 | 46.90 | 46.15 | 7.50 | 0.00 | 190.00 | 44.60 |
| DHBK | 2026-10-16 00:00:00+07:00 | 66.82 | 22.25 | -44.56 | 66.82 | 60.20 | 7.70 | 0.00 | 190.00 | 44.56 |
| OceanPark | 2026-10-11 20:00:00+07:00 | 116.50 | 72.60 | -43.90 | 116.50 | 111.15 | 12.70 | 0.00 | 235.00 | 43.90 |
| DHBK | 2026-11-15 23:00:00+07:00 | 31.24 | 73.31 | 42.07 | 31.24 | 18.87 | 12.10 | 0.00 | 350.00 | 42.07 |
| DHBK | 2026-11-04 08:00:00+07:00 | 16.45 | 58.47 | 42.02 | 16.45 | 16.29 | 4.60 | 0.00 | 335.00 | 42.02 |
| DHBK | 2026-10-13 13:00:00+07:00 | 97.54 | 55.92 | -41.62 | 97.54 | 108.28 | 5.90 | 0.00 | 1535.00 | 41.62 |
| DHBK | 2026-10-30 00:00:00+07:00 | 48.38 | 6.78 | -41.60 | 48.38 | 45.37 | 2.60 | 0.00 | 80.00 | 41.60 |
| OceanPark | 2026-10-17 08:00:00+07:00 | 109.00 | 67.50 | -41.50 | 109.00 | 109.10 | 2.70 | 0.00 | 475.00 | 41.50 |
| OceanPark | 2026-10-09 05:00:00+07:00 | 145.00 | 104.00 | -41.00 | 145.00 | 139.15 | 7.60 | 0.00 | 95.00 | 41.00 |

Số lần PM2.5 nhảy ≥ 40 µg/m³ trong một giờ ở tập test: 15 (file `test_spikes_ge40.csv`). Số giờ có số đo bằng 0 trong các hàng test được chấm: nhãn 15, input 15.

Hình chuỗi thời gian 10 ngày: `figures/test_timeseries_nhanchinh.png`, `figures/test_timeseries_dhbk.png`.

## 6. Các quan sát đã kiểm chứng bằng số (dùng làm cơ sở diễn giải)
- Tự tương quan độ trễ 1 giờ = 0.959, giảm còn 0.753 ở 6 giờ và 0.656 ở 24 giờ. Sai số tuyệt đối của B0 ở mỗi giờ chính là |PM2.5(t+1) − PM2.5(t)|, nên MAE của B0 bằng mức thay đổi trung bình giờ-sang-giờ: trên 3,614 hàng của mục 5 cả hai đều bằng 7.73 (tính riêng: 7.73). Ở mục 4, tập hàng chung nhỏ hơn (3,430 hàng, vì có thêm MA 24h đòi đủ 24 giờ lịch sử) nên MAE B0 = 7.52.
- Trên valid, MAE của EWMA giảm đều khi alpha tăng (a=0.3: 9.89, a=0.5: 9.03, a=0.7: 8.35, a=0.9: 7.76), tiến dần về B0 (7.49). MA cũng tốt nhất ở cửa sổ ngắn nhất (k=2: 9.15, k=3: 10.27, k=4: 10.73, k=6: 10.66, k=12: 11.81, k=24: 11.82). Làm mượt càng nhiều thì sai càng nhiều ở chân trời 1 giờ.
- Khi PM2.5 đổi > 20 µg/m³ trong 1 giờ (9% số giờ test), B1 (t−23) sai ít hơn B0: 21.18 so với 27.39. Ở giờ ổn định (đổi 0–2) thì ngược lại: B1 14.75, B0 0.92.
- Khi PM2.5 tăng > 5 µg/m³, B0 dự báo thấp trung bình -12.83 và b2_ma2 thấp -15.30; khi giảm > 5, B0 dự báo cao +12.79. Sai số của B0/B2 là trễ pha: luôn đi sau thực tế một nhịp.
- DHBK có MAE B0 12.37, gần gấp đôi Nhân Chính 5.60. DHBK cũng 'giật' hơn: trung vị |ΔPM2.5| giờ-sang-giờ 6.08 so với 4.36, P90 18.69 so với 11.74.
- Sai số tăng theo mức ô nhiễm: B0 có MAE 6.46 ở giờ tốt, 10.63 ở giờ cao và 14.55 ở giờ rất cao. Giờ ≥ 50 µg/m³ chiếm 34% dữ liệu train, giờ ≥ 100 chỉ 8%: dữ liệu lệch phải (skew 1.86), đỉnh ô nhiễm hiếm.
- 12 lỗi lớn nhất của B0 (đều 41–53 µg/m³) rơi vào giờ [0, 0, 0, 5, 8, 8, 8, 13, 18, 20, 20, 23]; trung vị độ cao lớp biên tại các giờ này 212 m so với 415 m của cả tập test, không có mưa. 8/12 là giảm đột ngột, 4/12 là tăng đột ngột.
- Ablation: trên chuỗi đã bù bằng mô hình, B0 có MAE 4.98 so với 7.52 trên số đo thật. Chuỗi bù mượt hơn số đo thật nên làm điểm số đẹp giả; vì vậy kết quả chính chỉ tính trên OpenAQ.
- B1: tốt nhất trên valid là b1_week_mean (MAE 12.54) nhưng trên test nó chỉ xếp thứ 3/4 (MAE 17.87); tốt nhất trên test là b1_lag23 (MAE 15.17). Thứ tự valid: ['b1_week_mean', 'b1_lag23', 'b1_lag24', 'b1_lag167']; test: ['b1_lag23', 'b1_lag24', 'b1_week_mean', 'b1_lag167'].
- B2-MA: cấu hình tốt nhất trên valid (b2_ma2, MAE 9.15) cũng tốt nhất trên test (MAE 9.55).
- B2-EWMA: cấu hình tốt nhất trên valid (b2_ewma09, MAE 7.76) cũng tốt nhất trên test (MAE 8.06).
- B1 lệch 1 giờ (t−24) kém hơn đúng công thức (t−23): valid 14.63 so với 12.94, test 17.02 so với 15.17.
- Mọi baseline chạy dưới 1 micro giây mỗi dự báo trên CPU, không cần huấn luyện, không cần GPU: chi phí không phải yếu tố phân biệt ở đây.

## 7. Tái lập
- Lệnh: `python scripts/train_baselines.py` (cần `data/interim/splits_v2/`).
- Dữ liệu sha256 (12 ký tự): train: f53852f7ceb7, valid: e38887d0abd4, test: 74f64a9d892d. Commit: 4520ed6.
- Thư viện: python 3.13.5, pandas 3.0.2, numpy 2.4.4. Không có yếu tố ngẫu nhiên.
