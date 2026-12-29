# Top 10 lượt train LSTM theo test skill

Xếp hạng 29 lượt train có `run_metadata.json` và `metrics_test.csv` trong thư mục tuning, theo `test_skill_vs_b0` giảm dần. Tất cả được đánh giá trên cùng split `data_test_v2`, subset OpenAQ gồm 3.880 mẫu; B0 persistence MAE = 8.029 µg/m³.

Skill được tính bằng `100 × (1 − MAE_LSTM / MAE_B0)`. Tất cả lượt trong bảng dùng seed 42, batch size 64, seq_len 24, LSTM 2 lớp và station embedding 8 chiều. Các giá trị cột `LR`, `Weight decay`, `Clip` lần lượt là learning rate, weight decay và gradient clipping max norm. `Max epoch/patience` ghi giới hạn epoch và early stopping; `Best epoch` là checkpoint được chọn theo validation MAE.

| Hạng | Run | Hidden | Dropout | LR | Weight decay | Clip | Max epoch/patience | Best epoch | Valid MAE | Test MAE | Test RMSE | Test skill |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `lr_sweep_10/lr_5e-3` | 64 | 0.20 | 0.005 | 0.0001 | 1 | 40/8 | 9 | 5.831 | 6.313 | 9.046 | **21.37%** |
| 2 | `wd_sweep4/wd_3e-5` | 64 | 0.20 | 0.001 | 3e-5 | 1 | 40/8 | 16 | 5.811 | 6.344 | 8.932 | **20.98%** |
| 3 | `lr_sweep_10/lr_2e-4` | 64 | 0.20 | 0.0002 | 0.0001 | 1 | 40/8 | 27 | 5.900 | 6.372 | 9.005 | **20.64%** |
| 4 | `lr_sweep_10/lr_5e-4` | 64 | 0.20 | 0.0005 | 0.0001 | 1 | 40/8 | 10 | 5.730 | 6.373 | 9.065 | **20.62%** |
| 5 | `lr_sweep_10/lr_7e-4` | 64 | 0.20 | 0.0007 | 0.0001 | 1 | 40/8 | 10 | 5.767 | 6.389 | 9.078 | **20.43%** |
| 6 | `lr_sweep_10/lr_1p5e-3` | 64 | 0.20 | 0.0015 | 0.0001 | 1 | 40/8 | 16 | 5.777 | 6.391 | 9.059 | **20.40%** |
| 7 | `combined_best_skill` | 64 | 0.20 | 0.005 | 3e-5 | 0.1 | 100/15 | 9 | 5.824 | 6.391 | 9.101 | **20.39%** |
| 8 | `grad_clip_sweep/clip_0p1` | 64 | 0.20 | 0.001 | 0.0001 | 0.1 | 40/8 | 15 | 5.815 | 6.393 | 9.063 | **20.38%** |
| 9 | `lr_sweep_10/lr_2e-3` | 64 | 0.20 | 0.002 | 0.0001 | 1 | 40/8 | 11 | 5.843 | 6.397 | 9.083 | **20.32%** |
| 10 | `default` | 64 | 0.20 | 0.001 | 0.0001 | 1 | 40/8 | 16 | 5.798 | 6.402 | 9.035 | **20.27%** |

CSV đầy đủ: [`top10_skill_runs.csv`](top10_skill_runs.csv).

## Cách diễn giải

Đây là bảng xếp hạng mô tả trên test set đã được dùng lặp lại để so sánh 29 cấu hình. Vì vậy thứ hạng có thể lạc quan do chọn lọc theo cùng tập test; không nên xem đây là ước lượng hiệu năng độc lập hoặc dùng riêng để chốt tham số. Hãy chọn ứng viên theo validation và xác nhận cuối trên một holdout thời gian mới.
