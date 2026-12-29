# Báo cáo tuning LSTM

## Mục tiêu

So sánh các lượt train LSTM khi thay đổi từng tham số riêng lẻ so với cấu hình LSTM mặc định. Các kết quả được tổng hợp từ cùng split thời gian và cùng seed.

## Thiết lập thí nghiệm

- Split: `data_test_v2`; train/validation/test theo thứ tự thời gian.
- Dataset mode: `mixed_six`; đầu vào PM2.5 chỉ dùng OpenAQ, chế độ `causal_ffill` tối đa 2 giờ; feature set `all`.
- Cửa sổ: 24 giờ; seed: 42; tối đa 40 epoch, early stopping với patience 8.
- Các metric trong bảng là trên target OpenAQ; test có 3.880 mẫu.
- Do lần chạy batch mặc định 256 bị thiếu bộ nhớ CPU, tất cả lượt trong báo cáo được chạy với `batch_size=64`. Batch size được giữ giống nhau giữa các lượt để so sánh công bằng; vì vậy “mặc định” trong báo cáo này là các tham số LSTM mặc định, nhưng batch size dùng chung là 64 thay vì 256.

| Cấu hình | Hidden dim | Dropout | Batch size | Epoch tốt nhất |
|---|---:|---:|---:|---:|
| Mặc định | 64 | 0.2 | 64* | 16 |
| Hidden 32 | 32 | 0.2 | 64* | 14 |
| Hidden 128 | 128 | 0.2 | 64* | 11 |
| Dropout 0.3 | 64 | 0.3 | 64* | 6 |
| Dropout 0.1 | 64 | 0.1 | 64* | 5 |

`*` Batch size 64 được cố định cho tất cả cấu hình do giới hạn bộ nhớ CPU.

## Kết quả tổng hợp

MAE validation được dùng để chọn cấu hình; test chỉ dùng để báo cáo cuối, không dùng để chọn tham số.

| Cấu hình | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill so với B0 |
|---|---:|---:|---:|---:|
| Mặc định | 5.798 | **6.402** | **9.035** | **20.27%** |
| Hidden 32 | 5.835 | 6.446 | 9.170 | 19.72% |
| Hidden 128 | 5.909 | 6.442 | 9.130 | 19.76% |
| Dropout 0.3 | 5.785 | 6.543 | 9.316 | 18.50% |
| Dropout 0.1 | **5.684** | 6.440 | 9.099 | 19.79% |

Trên test OpenAQ, B0 persistence có MAE 8.029 µg/m³. Tất cả cấu hình LSTM trong thử nghiệm đều tốt hơn B0. `Dropout 0.1` có validation MAE thấp nhất, thấp hơn mặc định 0.114 µg/m³; nhưng không có test MAE tốt nhất. Cấu hình mặc định có test MAE thấp nhất, chỉ thấp hơn `Dropout 0.1` 0.039 µg/m³. Chênh lệch nhỏ này chưa đủ để kết luận có cải thiện ổn định nếu chưa chạy nhiều seed.

![So sánh MAE validation và test của các cấu hình](comparison_mae.png)

![Test MAE theo từng trạm OpenAQ](station_test_mae.png)

## Tuning learning rate

Đã chạy 10 mức learning rate. Giữ `weight_decay=1e-4` cùng các tham số còn lại cố định; mỗi lượt chỉ đổi `lr`. Ba mức `3e-4`, `1e-3` và `3e-3` đã chạy trong sweep trước với cùng split, seed và batch size; bảy mức còn lại được train bổ sung. Tất cả đều dùng batch size 64 do giới hạn RAM CPU.

`Skill vs B0` = \(100 \times (1 - \mathrm{MAE}_{LSTM}/\mathrm{MAE}_{B0})\); trên test OpenAQ, B0 MAE = 8.029 µg/m³. Giá trị dương nghĩa là LSTM giảm MAE so với persistence.

| Learning rate | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ | Epoch tốt nhất |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 5.935 | 6.472 | 9.180 | 19.39% | 38 |
| 2e-4 | 5.900 | 6.372 | 9.005 | 20.64% | 27 |
| 3e-4 | 5.869 | 6.405 | 9.075 | 20.23% | 16 |
| **5e-4** | **5.730** | 6.373 | 9.065 | 20.62% | 10 |
| 7e-4 | 5.767 | 6.389 | 9.078 | 20.43% | 10 |
| 1e-3 (mặc định) | 5.798 | 6.402 | **9.035** | 20.27% | 16 |
| 1.5e-3 | 5.777 | 6.391 | 9.059 | 20.40% | 16 |
| 2e-3 | 5.843 | 6.397 | 9.083 | 20.32% | 11 |
| 3e-3 | 5.821 | 6.467 | 9.166 | 19.45% | 6 |
| 5e-3 | 5.831 | **6.313** | 9.046 | **21.37%** | 9 |

Theo tiêu chí chọn bằng validation, `5e-4` là ứng viên tốt nhất (MAE 5.730), so với 5.798 ở mức mặc định. `5e-3` có test MAE thấp nhất, nhưng validation không tốt nhất; không chọn learning rate theo test để tránh điều chỉnh theo tập hold-out. Kết quả hiện tại là một seed, nên nên xác nhận ứng viên `5e-4` bằng nhiều seed trước khi thay đổi cấu hình dùng chính thức.

![Sweep 10 mức learning rate: MAE validation và test](lr_10_sweep.png)

Bảng đầy đủ, bao gồm từng giá trị hyperparameter và đường dẫn kết quả: [`lr_10_comparison.csv`](lr_10_comparison.csv). Metadata, predictions, metrics và biểu đồ train của bảy lượt mới nằm trong `lr_sweep_10/`; checkpoint được lưu dưới `models/lstm_lr_sweep_10/`. Ba lượt đã có từ trước nằm tại `lr_3e-4/`, `default/`, `lr_3e-3/`; checkpoint `3e-4` và `3e-3` ở `models/lstm_lr_weight_decay/`, còn checkpoint mặc định ở `models/lstm_tuning/default/`.

## Tuning weight decay

Giữ `lr=1e-3` cùng các tham số còn lại ở mặc định; mỗi lượt chỉ đổi `weight_decay`.

| Weight decay | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ | Epoch tốt nhất |
|---:|---:|---:|---:|---:|---:|
| 0 | **5.772** | 6.416 | 8.996 | 20.09% | 15 |
| 1e-5 | **5.772** | 6.416 | 8.996 | 20.09% | 15 |
| 3e-5 | 5.811 | **6.344** | **8.932** | **20.98%** | 16 |
| 1e-4 (mặc định) | 5.798 | 6.402 | 9.035 | 20.27% | 16 |
| 3e-4 | 5.842 | 6.440 | 9.153 | 19.79% | 10 |
| 1e-3 | 5.842 | 6.471 | 9.134 | 19.40% | 9 |
| 3e-3 | 5.848 | 6.481 | 9.073 | 19.28% | 16 |
| 1e-2 | 5.835 | 6.445 | 9.075 | 19.73% | 16 |

Trong 8 mức, validation MAE thấp nhất ở `weight_decay=0` và `1e-5` (bằng nhau đến độ chính xác báo cáo). `3e-5` có test MAE thấp nhất (6.344) và skill cao nhất (20.98%). Đây chỉ là kết quả test của một seed; chọn tham số nên dựa trên validation và xác nhận thêm qua nhiều seed.

![Sweep 8 mức weight decay: MAE validation và test](weight_decay_8_sweep.png)

Hai sweep được thực hiện độc lập quanh cấu hình mặc định để mỗi lượt chỉ thay đổi một tham số. Vì vậy chưa kiểm tra tương tác giữa learning rate và weight decay; muốn thử kết hợp cần làm sweep riêng sau khi chốt được ứng viên.

## Tuning gradient clipping

Đã thêm tham số CLI `--grad-clip-norm` (mặc định `1.0`) thay cho ngưỡng hard-code. Chạy sáu ngưỡng `0.1`, `0.25`, `0.5`, `1.0`, `2.0`, `5.0`; mỗi lượt chỉ đổi ngưỡng clipping, giữ các tham số khác, split và seed cố định.

| Max gradient norm | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ | Epoch tốt nhất |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 5.815 | **6.393** | 9.063 | **20.38%** | 15 |
| **0.25** | **5.792** | 6.457 | 9.106 | 19.57% | 9 |
| 0.5 | 5.829 | 6.485 | 9.171 | 19.23% | 9 |
| 1.0 (mặc định) | 5.798 | 6.402 | **9.035** | 20.27% | 16 |
| 2.0 | 5.839 | 6.429 | 9.121 | 19.93% | 11 |
| 5.0 | 5.853 | 6.511 | 9.251 | 18.90% | 10 |

Theo validation, `0.25` có MAE thấp nhất (5.792), sát với mặc định `1.0` (5.798). Ngưỡng `0.1` có test MAE thấp nhất trong sáu lượt, nhưng test không dùng để chọn tham số. Chênh lệch validation rất nhỏ và chỉ có một seed; cần chạy thêm seed trước khi kết luận ngưỡng nào ổn định hơn.

![Sweep sáu mức gradient clipping](grad_clip_sweep.png)

Kết quả đầy đủ: [`grad_clip_comparison.csv`](grad_clip_comparison.csv). Checkpoint, metadata và metrics từng lượt nằm trong `models/lstm_grad_clip_sweep/` và `grad_clip_sweep/`.

## Kết hợp các mức có test skill cao

Đã ghép các mức có **test skill** cao nhất trong sweep riêng: hidden dimension 64, dropout 0.2, `lr=5e-3`, `weight_decay=3e-5`, `grad_clip_norm=0.1`. Các sweep trước đó gợi ý riêng lẻ từng mức này; tổ hợp được train mới để xem tương tác giữa tham số. Dùng seed 42, batch size 64, tối đa 100 epoch và early stopping patience 15.

Để so sánh cùng điều kiện dừng, có thêm một lượt control với bộ tham số mặc định, cũng chạy tối đa 100 epoch/patience 15. Cả hai lượt dùng cùng split và 3.880 target OpenAQ trong test.

| Cấu hình | LR | Weight decay | Clip norm | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tổ hợp high-skill | 5e-3 | 3e-5 | 0.1 | 9 | 5.824 | **6.391** | 9.102 | **20.39%** |
| Control mặc định | 1e-3 | 1e-4 | 1.0 | 16 | **5.798** | 6.402 | **9.035** | 20.27% |

Tổ hợp giảm test MAE khoảng 0.010 µg/m³ và tăng skill khoảng 0.13 điểm phần trăm so với control, nhưng validation MAE lại cao hơn 0.025 µg/m³. Mức chênh lệch test rất nhỏ. Vì các mức thành phần được chọn theo test skill từ cùng tập test này, kết quả tổ hợp **không còn là đánh giá holdout độc lập**; xem đây là thí nghiệm khám phá, không dùng để khẳng định mô hình cải thiện tổng quát. Nên chọn bằng validation và xác nhận sau này trên một khoảng thời gian test mới chưa từng dùng trong tuning.

![Tổ hợp tham số high-skill và control mặc định](combined_best_skill/comparison.png)

Tham số đầy đủ và metrics: [`combined_best_skill/comparison.csv`](combined_best_skill/comparison.csv). Checkpoint, metadata, prediction và báo cáo chi tiết ở `models/lstm_combined_best_skill/` và `combined_best_skill/`.

## Nhận xét

- **Hidden dimension:** tăng lên 128 không cải thiện so với mặc định; giảm xuống 32 làm validation và test MAE tăng nhẹ.
- **Dropout:** 0.1 cho validation MAE tốt nhất nhưng test gần như bằng mặc định; 0.3 có test MAE cao nhất trong các cấu hình.
- **Learning rate:** trong 10 mức, `5e-4` đạt validation MAE thấp nhất; đây mới là ứng viên để xác nhận qua nhiều seed, chưa nên chốt dựa trên một lượt.
- **Weight decay:** theo validation, `0`/`1e-5` là ứng viên; `3e-5` cho test MAE và skill cao nhất trong lượt chạy này. Cần xác nhận bằng nhiều seed trước khi đổi cấu hình mặc định.
- **Gradient clipping:** `0.25` thấp nhất về validation MAE, còn `0.1` thấp nhất về test MAE; chênh lệch validation so với mặc định rất nhỏ, nên cần xác nhận qua nhiều seed.
- **Kết hợp tham số:** tổ hợp đã thử có skill test cao hơn default control rất nhẹ, nhưng validation không tốt hơn và test đã tham gia chọn các giá trị thành phần. Chưa có cơ sở đổi cấu hình mặc định.
- Theo nguyên tắc chọn bằng validation, `Dropout 0.1` là ứng viên để kiểm chứng thêm trong nhóm thử hidden dimension/dropout. Không nên thay cấu hình chính chỉ dựa vào test của một seed.
- Kết quả theo trạm không đồng nhất: cấu hình tốt hơn ở trung bình tổng thể không nhất thiết thắng tại mọi trạm. Biểu đồ thứ hai thể hiện độ biến thiên này.

## Đường dẫn kết quả chi tiết

Mỗi thư mục cấu hình có checkpoint, metadata, metrics CSV và biểu đồ train:

- `default/`
- `hidden32/`
- `hidden128/`
- `dropout03/`
- `dropout01/`

Bảng máy đọc được: [`comparison.csv`](comparison.csv).

Kết quả LR/weight decay: [`lr_weight_decay_comparison.csv`](lr_weight_decay_comparison.csv). Checkpoint của bốn lượt weight decay mới nằm trong `models/lstm_wd_sweep4/`; metadata, metrics và predictions nằm trong `wd_sweep4/`. Các checkpoint trước đó nằm trong `models/lstm_lr_weight_decay/` và `models/lstm_tuning/`.

## Top 10 lượt train theo test skill

Xếp hạng 29 lượt train đã lưu theo `test_skill_vs_b0` giảm dần. Tất cả dùng cùng split `data_test_v2`, subset test OpenAQ gồm 3.880 mẫu; các tham số cố định là LSTM 2 lớp, station embedding 8, seq_len 24, batch size 64 và seed 42. Skill được tính bằng `100 × (1 − MAE_LSTM / MAE_B0)`. `Max epoch/patience` ghi giới hạn epoch và early stopping; `Best epoch` là checkpoint tốt nhất theo validation MAE.

| Hạng | Run | Hidden | Dropout | LR | Weight decay | Clip norm | Max epoch/patience | Best epoch | Valid MAE | Test MAE | Test RMSE | Test skill |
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

Bảng CSV đầy đủ: [`top10_skill_runs.csv`](top10_skill_runs.csv). Bản riêng để xem/in: [`top10_skill_runs.md`](top10_skill_runs.md).

**Lưu ý:** thứ hạng dùng chung tập test đã được xem qua trong nhiều lượt tuning nên có thể lạc quan do chọn lọc. Chỉ xem đây là xếp hạng tham khảo; chọn cấu hình bằng validation và xác nhận trên holdout thời gian mới.

## Thử nghiệm GRU trên cùng split

Đã train GRU trên cùng split `data_test_v2` và cùng cấu hình control LSTM để cô lập khác biệt kiến trúc: `mixed_six`, OpenAQ làm nguồn PM2.5 đầu vào, `causal_ffill` tối đa 2 giờ, feature set `all`, seq_len 24, seed 42, batch size 64, hidden dimension 64, 2 lớp, station embedding 8, dropout 0.2, learning rate 1e-3, weight decay 1e-4, gradient clip 1.0, tối đa 100 epoch và patience 15. Cả hai dùng cùng 3.880 target OpenAQ trong test.

| Mô hình | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill so với B0 ↑ |
|---|---:|---:|---:|---:|---:|
| LSTM control | 16 | 5.798 | 6.402 | 9.035 | 20.27% |
| GRU | 15 | **5.764** | **6.308** | **8.941** | **21.43%** |

Ở lượt chạy này, GRU thấp hơn LSTM khoảng 0.094 µg/m³ về test MAE và cao hơn 1.17 điểm phần trăm về skill; validation MAE cũng thấp hơn khoảng 0.035 µg/m³. Đây là tín hiệu tích cực nhưng chênh lệch nhỏ và chỉ có một seed. Ngoài ra, test split đã được dùng trong các lượt tuning trước, vì vậy kết quả chỉ mang tính khám phá, không chứng minh GRU tổng quát hóa tốt hơn. Cần xác nhận bằng nhiều seed và một holdout thời gian mới trước khi chọn kiến trúc.

![So sánh LSTM control và GRU trên OpenAQ test](../gru_lstm_comparison/comparison.png)

Bảng so sánh: [`comparison.csv`](../gru_lstm_comparison/comparison.csv). Metrics, metadata và biểu đồ train của GRU: [`gru/`](../gru_lstm_comparison/gru/); checkpoint: `models/gru_lstm_comparison/gru/v4_gru_mixed_six.pt`. GRU được báo cáo riêng, không đưa vào bảng top 10 lượt tuning LSTM ở trên.

## Tuning GRU theo cùng protocol LSTM

Đã chạy 27 cấu hình GRU: một control mặc định, hidden dimension 32/128, dropout 0.1/0.3, 10 mức learning rate, 8 mức weight decay, 6 mức gradient clipping và một cấu hình kết hợp. Các sweep đơn tham số dùng tối đa 40 epoch/patience 8; cấu hình kết hợp dùng 100 epoch/patience 15. Giữ nguyên split `data_test_v2`, `mixed_six`, OpenAQ input, `causal_ffill` gap 2, feature set `all`, seq_len 24, seed 42, batch size 64, 2 lớp và station embedding 8. Trong từng sweep đơn, các tham số khác giữ mặc định; dòng mặc định được dùng chung từ control 40/8, không train lặp lại.

### Hidden dimension và dropout

| Tham số | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---|---:|---:|---:|---:|---:|
| Default: hidden 64, dropout 0.2 | 15 | 5.764 | 6.308 | 8.941 | 21.43% |
| Hidden 32 | 25 | 5.733 | 6.370 | 9.097 | 20.66% |
| **Hidden 128** | **16** | **5.725** | **6.237** | **8.826** | **22.32%** |
| Dropout 0.1 | 7 | 5.809 | 6.310 | 8.968 | 21.41% |
| Dropout 0.3 | 12 | 5.882 | 6.468 | 9.079 | 19.44% |

### Learning rate

| Learning rate | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 39 | 5.826 | 6.447 | 9.157 | 19.70% |
| **2e-4** | 23 | **5.718** | 6.388 | 9.051 | 20.44% |
| 3e-4 | 25 | 5.735 | 6.317 | 8.951 | 21.32% |
| 5e-4 | 23 | 5.761 | 6.366 | 8.996 | 20.71% |
| 7e-4 | 15 | 5.770 | 6.305 | 8.930 | 21.47% |
| 1e-3 (default) | 15 | 5.764 | 6.308 | 8.941 | 21.43% |
| 1.5e-3 | 17 | 5.728 | **6.282** | **8.891** | **21.75%** |
| 2e-3 | 7 | 5.735 | 6.355 | 9.059 | 20.84% |
| 3e-3 | 13 | 5.815 | 6.391 | 9.037 | 20.40% |
| 5e-3 | 7 | 6.010 | 6.492 | 9.256 | 19.14% |

### Weight decay

| Weight decay | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---:|---:|---:|---:|---:|---:|
| 0 | 7 | 5.764 | 6.410 | 9.099 | 20.16% |
| 1e-5 | 7 | 5.764 | 6.410 | 9.099 | 20.16% |
| 3e-5 | 13 | 5.764 | 6.314 | **8.929** | 21.36% |
| 1e-4 (default) | 15 | 5.764 | 6.308 | 8.941 | 21.43% |
| **3e-4** | 7 | **5.737** | 6.379 | 9.036 | 20.55% |
| 1e-3 | 13 | 5.771 | 6.312 | 8.940 | 21.38% |
| 3e-3 | 15 | 5.825 | 6.349 | 8.992 | 20.92% |
| 1e-2 | 15 | 5.782 | **6.301** | 8.933 | **21.52%** |

### Gradient clipping

| Max gradient norm | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 15 | 5.772 | 6.300 | 8.900 | 21.53% |
| 0.25 | 15 | 5.775 | 6.325 | 8.949 | 21.23% |
| 0.5 | 12 | 5.803 | 6.318 | 8.903 | 21.31% |
| 1.0 (default) | 15 | 5.764 | 6.308 | 8.941 | 21.43% |
| **2.0** | 13 | **5.745** | 6.279 | 8.904 | 21.79% |
| 5.0 | 16 | 5.768 | **6.266** | **8.856** | **21.96%** |

### Kết hợp tham số

Tổ hợp dùng các giá trị có test skill cao trong sweep LSTM trước đó (`lr=5e-3`, `weight_decay=3e-5`, `grad_clip_norm=0.1`); các tham số còn lại giữ mặc định. So sánh với GRU default control cùng lịch 100/15 đã train ở phần trước:

| Cấu hình | LR | Weight decay | Clip norm | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GRU default control, 100/15 | 1e-3 | 1e-4 | 1.0 | 15 | **5.764** | **6.308** | **8.941** | **21.43%** |
| GRU kết hợp, 100/15 | 5e-3 | 3e-5 | 0.1 | 7 | 5.908 | 6.543 | 9.341 | 18.50% |

Trong các lượt đơn tham số, hidden dimension 128 có validation và test MAE thấp nhất; theo validation, ứng viên tốt nhất của các sweep còn lại lần lượt là LR `2e-4`, weight decay `3e-4` và clip norm `2.0`. Kết quả không cho thấy các giá trị chọn từ LSTM tự động chuyển tốt sang GRU: tổ hợp GRU kém hơn default cả trên validation lẫn test. Không nên ghép các giá trị “tốt nhất” thành cấu hình mới nếu chưa xác nhận riêng bằng validation và seed khác.

![GRU tuning: validation/test MAE theo từng nhóm tham số](../gru_tuning/gru_sweeps.png)

Bảng máy đọc được cho 27 lượt: [`all_runs_comparison.csv`](../gru_tuning/all_runs_comparison.csv). So sánh tổ hợp và control: [`combined_control_comparison.csv`](../gru_tuning/combined_control_comparison.csv). Mỗi run có checkpoint riêng trong `models/gru_tuning/` và metadata, metrics, predictions cùng biểu đồ trong `reports/models/gru_tuning/`.

**Giới hạn:** tất cả kết quả chỉ có một seed. Test split đã được dùng trong các lượt tuning LSTM và GRU, nên test skill không phải đánh giá holdout độc lập và có thể lạc quan do chọn lọc. Chọn tham số theo validation; cần chạy nhiều seed và xác nhận trên holdout thời gian mới trước khi kết luận.

## Xác nhận tổ hợp LSTM theo validation qua 3 seed

Đã train ba cấu hình trên cùng split `data_test_v2`, với seed 42, 123 và 2026. Cả ba dùng batch size 64, tối đa 100 epoch, patience 15, hidden dimension 64 và 2 lớp. Hai candidate cùng dùng dropout 0.1, learning rate `5e-4`, gradient clip `0.25`; chỉ khác weight decay (`0` hoặc `1e-5`). Control giữ mặc định: dropout 0.2, learning rate `1e-3`, weight decay `1e-4`, clip 1.0.

| Cấu hình | Weight decay | Validation MAE trung bình ↓ (± SD) | Test MAE trung bình ↓ (± SD) | Test RMSE trung bình | Test skill trung bình |
|---|---:|---:|---:|---:|---:|
| Default control | 1e-4 | 5.832 ± 0.059 | 6.449 ± 0.068 | 9.136 | 19.67% |
| Candidate | 0 | **5.804 ± 0.015** | **6.388 ± 0.045** | **9.075** | **20.44%** |
| Candidate | 1e-5 | **5.804 ± 0.015** | **6.388 ± 0.045** | **9.075** | **20.44%** |

Hai candidate có kết quả giống nhau đến độ chính xác báo cáo ở cả ba seed; trong vùng này, khác biệt giữa weight decay 0 và `1e-5` không tạo khác biệt đo được. So với control, candidate giảm validation MAE trung bình khoảng 0.028 µg/m³ và độ dao động giữa seed thấp hơn. Đây là tín hiệu cải thiện nhỏ nhưng nhất quán trong các seed đã chạy, chưa đủ để kết luận tổng quát. Dựa trên validation, có thể tiếp tục dùng cấu hình candidate làm ứng viên; chọn `weight_decay=0` hoặc `1e-5` đều hợp lý, chưa có căn cứ để ưu tiên một mức.

Test MAE/skill trong bảng chỉ để tham khảo, không dùng để chọn cấu hình: test split đã được dùng trong các vòng tuning trước. Cần xác nhận trên một holdout thời gian mới trước khi tuyên bố cải thiện dự báo ngoài mẫu.

Chi tiết từng seed và hyperparameter: [`runs.csv`](../lstm_validation_candidates/runs.csv). Bảng trung bình/độ lệch chuẩn: [`summary_by_configuration.csv`](../lstm_validation_candidates/summary_by_configuration.csv). Checkpoint, metadata và metrics từng lượt được lưu tách biệt trong `models/lstm_validation_candidates/` và `reports/models/lstm_validation_candidates/`.
