# Báo cáo bài toán và mô hình dự báo PM2.5

## 1. Tóm tắt

Báo cáo mô tả bài toán dự báo PM2.5 trước một giờ tại các trạm quan trắc Hà Nội, quy trình dữ liệu, kiến trúc mô hình, cách đánh giá và kết quả thực nghiệm hiện có.

## 2. Bài toán

Với mỗi trạm `s` và thời điểm dự báo `t`, mô hình sử dụng dữ liệu đã có đến `t` để dự đoán PM2.5 tại `t+1`:

$$
\hat y_{s,t+1} = f(X_{s,t-23:t}, e_s)
$$

Trong đó:

- `X` là chuỗi 24 giờ gồm PM2.5, khí tượng, CAMS và feature lịch.
- `e_s` là embedding định danh trạm.
- `y` và dự báo có đơn vị `µg/m³`.
- Tầm dự báo là một giờ; không sử dụng giá trị quan sát sau thời điểm `t`.

Mỗi mẫu là một chuỗi của **một trạm**. Station embedding giúp mô hình phân biệt các trạm, nhưng kiến trúc hiện tại không trực tiếp truyền chuỗi PM2.5 giữa các trạm như mô hình đồ thị không gian.

### Dữ liệu và chia tập

Thí nghiệm dùng split thời gian `data_test_v2`, chế độ `mixed_six`:

| Tập | Khoảng thời gian target (giờ Hà Nội) | Số cửa sổ hợp lệ | Nhãn OpenAQ |
|---|---|---:|---:|
| Train | đến 22/07/2026 15:00 | 24.778 | 24.417 |
| Validation | 22/07/2026 15:00 – 23/09/2026 18:00 | 4.285 | 4.216 |
| Test | sau 23/09/2026 18:00 – 25/11/2026 23:00 | 3.947 | 3.880 |

Target train lấy từ `pm25_train` ghép OpenAQ, OpenWeather và CAMS/Open-Meteo. Các chỉ số validation/test trong báo cáo được tính chỉ trên target **OpenAQ**; test có 3.880 mẫu. Đầu vào PM2.5 của thí nghiệm lấy từ OpenAQ.

## 3. Input và output

Mỗi mẫu đầu vào có shape `(24, 20)`:

| Nhóm | Feature |
|---|---|
| PM2.5 và trạng thái quan sát | `pm25_seq`, `pm25_observed` |
| ERA5 / khí tượng | `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `wind_speed_10m`, `wind_u`, `wind_v`, `precipitation`, `boundary_layer_height` |
| CAMS | `cams_pm25`, `cams_no2`, `cams_o3`, `cams_dust`, `cams_aod` |
| Lịch | `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `is_dry_season` |
| Định danh trạm | station index, ánh xạ thành embedding 8 chiều |

**Output:** một giá trị PM2.5 dự báo cho giờ tiếp theo. Mô hình học phần dư quanh persistence B0:

$$
B_0(s,t) = \text{PM2.5}_{s,t}, \qquad
\hat y_{s,t+1} = \max(0, B_0(s,t) + \widehat{\Delta}_{s,t})
$$

Do đó output cuối không âm. Các biến khí tượng/CAMS được dùng như input chỉ với giả định chúng có thể được truy xuất tại thời điểm phát dự báo; triển khai thực tế cần đảm bảo thời điểm phát hành và độ trễ của từng nguồn dữ liệu không làm lộ thông tin tương lai.

Trong huấn luyện, MAE tính trên output thô của mạng trước bước chặn không âm; validation và inference đánh giá trên output sau `max(0, ·)`.

## 4. Tiền xử lý

1. Đọc các split parquet có sẵn; kiểm tra các hàng khớp ranh giới thời gian trong `split_summary.json`.
2. Chuẩn hóa timestamp về múi giờ `Asia/Ho_Chi_Minh`, sắp theo trạm và thời gian; từ chối các hàng station-hour trùng lặp.
3. Giá trị PM2.5 âm được xem là missing (bao gồm sentinel như `-9999`). Giá trị input PM2.5 được forward-fill **chỉ từ quá khứ**, tối đa 2 giờ; `pm25_observed` phân biệt số đo thật với giá trị điền.
4. Giá trị vô hạn và sentinel `<= -900` trong các feature ngoại sinh được đổi thành missing. Các feature ngoại sinh không được forward-fill trong cấu hình này; cửa sổ có feature thiếu sẽ bị loại.
5. Tạo cửa sổ 24 giờ liên tục theo từng trạm, từ `[t-23, ..., t]` tới target `t+1`. Loại cửa sổ thiếu feature, thiếu target, thiếu PM2.5 tại `t`, hoặc không đúng khoảng cách một giờ.
6. Fit `StandardScaler` **chỉ trên các feature values của cửa sổ train** (reshape các cửa sổ thành ma trận 2D), sau đó áp dụng scaler đó cho validation và test. Target PM2.5 không được chuẩn hóa.
7. Không có feature tương lai trong danh sách input; `cams_pm10` bị loại. Các kiểm tra leakage xác nhận thứ tự thời gian train < validation < test, giá trị hữu hạn và horizon chính xác một giờ.

Trong train, mẫu có target OpenAQ được gán trọng số 1.0; target không phải OpenAQ có trọng số 0.25. Validation MAE dùng riêng các target OpenAQ khi có nhãn OpenAQ.

## 5. Kiến trúc mô hình đề xuất

### 5.1. Station embedding và LSTM

Với feature vector `x_{s,τ}` tại giờ `τ`, embedding trạm `e_s` được lặp trên các bước thời gian và nối với input:

$$
z_{s,\tau} = [x_{s,\tau}; e_s]
$$

Mỗi lớp LSTM cập nhật input gate, forget gate, output gate, cell state và hidden state:

$$
i_\tau = \sigma(W_i z_\tau + U_i h_{\tau-1} + b_i)
$$
$$
f_\tau = \sigma(W_f z_\tau + U_f h_{\tau-1} + b_f), \quad
o_\tau = \sigma(W_o z_\tau + U_o h_{\tau-1} + b_o)
$$
$$
g_\tau = \tanh(W_g z_\tau + U_g h_{\tau-1} + b_g)
$$
$$
c_\tau = f_\tau \odot c_{\tau-1} + i_\tau \odot g_\tau, \quad
h_\tau = o_\tau \odot \tanh(c_\tau)
$$

Hai lớp LSTM xử lý chuỗi theo thứ tự thời gian. Hidden state cuối `h_t` đi qua prediction head:

$$
q = \operatorname{LayerNorm}(h_t)
$$
$$
u = \operatorname{GELU}(W_1\operatorname{Dropout}(q) + b_1)
$$
$$
\widehat{\Delta}_{s,t} = W_2 u + b_2
$$
$$
\hat y_{s,t+1} = \max(0, B_0(s,t) + \widehat{\Delta}_{s,t})
$$

Head có kích thước `64 → 32 → 1`. Residual giúp mô hình học mức điều chỉnh so với dự báo persistence thay vì phải học lại toàn bộ mức PM2.5.

### 5.2. Cấu hình huấn luyện được đề xuất

| Tham số | Giá trị |
|---|---:|
| Kiến trúc | LSTM residual hai lớp |
| Sequence length | 24 giờ |
| Số input feature | 20 |
| Số trạm / station embedding | 6 / 8 chiều |
| Hidden dimension | 64 |
| Dropout | 0.1 |
| Prediction head | LayerNorm → Dropout → Linear 64→32 → GELU → Linear 32→1 |
| Loss | MAE có trọng số theo nguồn target |
| Optimizer | AdamW |
| Learning rate | `5e-4` |
| Weight decay | 0 hoặc `1e-5` (không phân biệt được trong các lượt đã chạy) |
| Gradient clipping | norm 0.25 |
| Batch size | 64 |
| Giới hạn epoch / early stopping | 100 / patience 15 |
| LR scheduler | ReduceLROnPlateau, factor 0.5, patience 3 |
| Seed trong các sweep được báo cáo | 42 |
| Tham số của mô hình | 59.633 |

Số tham số là tổng của LSTM, station embedding và prediction head với 20 feature đầu vào, hidden 64, 2 lớp, embedding 8 chiều và 6 station ID.

Cấu hình ở bảng trên là ứng viên ghép từ kết quả tuning từng tham số; không nên hiểu là kết quả của một lượt train tổ hợp.

### 5.3. Objective và chỉ số

Loss train là weighted MAE:

$$
\mathcal{L}_{\text{train}}
= \frac{\sum_{i=1}^{N} w_i |y_i-\hat y_i|}
{\sum_{i=1}^{N}w_i}, \qquad
w_i =
\begin{cases}
1.0 & \text{target OpenAQ}\\
0.25 & \text{target nguồn khác}
\end{cases}
$$

Validation chọn checkpoint theo OpenAQ MAE tốt nhất; early stopping khi không cải thiện trong 15 epoch.

Các metric báo cáo:

$$
\operatorname{MAE} = \frac{1}{N}\sum_i |y_i-\hat y_i|
$$
$$
\operatorname{RMSE} = \sqrt{\frac{1}{N}\sum_i (y_i-\hat y_i)^2}
$$
$$
\operatorname{Skill}_{B0}(\%) =
100\left(1-\frac{\operatorname{MAE}_{\text{model}}}
{\operatorname{MAE}_{B0}}\right)
$$

MAE là metric chọn mô hình; RMSE nhấn mạnh lỗi lớn. Skill dương nghĩa là mô hình có MAE thấp hơn persistence B0.

## 6. Baseline

Các baseline được tính trên đúng 3.880 target OpenAQ của test:

| Baseline | Dự báo | MAE ↓ | RMSE ↓ | Skill so với B0 |
|---|---|---:|---:|---:|
| B0 Persistence | PM2.5 tại `t` | 8.029 | 11.323 | 0.00% |
| B1 Daily persistence | PM2.5 tại `t-23` | 15.079 | 20.549 | -87.81% |
| B2 Moving average 3h | Trung bình PM2.5 3 giờ gần nhất | 11.463 | 15.641 | -42.77% |
| B2 Moving average 24h | Trung bình PM2.5 24 giờ gần nhất | 13.357 | 17.656 | -66.36% |

Persistence B0 là baseline chính: dự báo không đổi so với giá trị gần nhất tại thời điểm phát dự báo.

## 7. Kết quả huấn luyện và tuning

Các bảng dưới đây tổng hợp những sweep LSTM và GRU đã hoàn tất. Các sweep đơn tham số dùng seed 42, tối đa 40 epoch/patience 8; hai thí nghiệm tổ hợp dùng tối đa 100 epoch/patience 15. Tất cả metric test là trên cùng 3.880 nhãn OpenAQ, nên skill và thứ hạng test chỉ mang tính tham khảo.

### 7.1. LSTM — hidden dimension và dropout

| Cấu hình | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---|---:|---:|---:|---:|---:|
| Default: hidden 64, dropout 0.2 | 16 | 5.798 | **6.402** | **9.035** | **20.27%** |
| Hidden 32 | 14 | 5.835 | 6.446 | 9.170 | 19.72% |
| Hidden 128 | 11 | 5.909 | 6.442 | 9.130 | 19.76% |
| Dropout 0.3 | 6 | 5.785 | 6.543 | 9.316 | 18.50% |
| **Dropout 0.1** | 5 | **5.684** | 6.440 | 9.099 | 19.79% |

Dropout 0.1 có validation MAE thấp nhất trong nhóm; control có test MAE thấp nhất. Chênh lệch này chưa xác nhận được tính ổn định qua nhiều seed.

### 7.2. LSTM — learning rate

Các lượt giữ `weight_decay=1e-4` và các tham số khác cố định.

| Learning rate | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---:|---:|---:|---:|---:|---:|
| 1e-4 | 38 | 5.935 | 6.472 | 9.180 | 19.39% |
| 2e-4 | 27 | 5.900 | 6.372 | 9.005 | 20.64% |
| 3e-4 | 16 | 5.869 | 6.405 | 9.075 | 20.23% |
| **5e-4** | 10 | **5.730** | 6.373 | 9.065 | 20.62% |
| 7e-4 | 10 | 5.767 | 6.389 | 9.078 | 20.43% |
| 1e-3 (default) | 16 | 5.798 | 6.402 | **9.035** | 20.27% |
| 1.5e-3 | 16 | 5.777 | 6.391 | 9.059 | 20.40% |
| 2e-3 | 11 | 5.843 | 6.397 | 9.083 | 20.32% |
| 3e-3 | 6 | 5.821 | 6.467 | 9.166 | 19.45% |
| 5e-3 | 9 | 5.831 | **6.313** | 9.046 | **21.37%** |

Theo validation, `5e-4` là ứng viên tốt nhất; `5e-3` có test MAE thấp nhất nhưng không được chọn theo test.

### 7.3. LSTM — weight decay

| Weight decay | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---:|---:|---:|---:|---:|---:|
| **0** | 15 | **5.772** | 6.416 | 8.996 | 20.09% |
| **1e-5** | 15 | **5.772** | 6.416 | 8.996 | 20.09% |
| 3e-5 | 16 | 5.811 | **6.344** | **8.932** | **20.98%** |
| 1e-4 (default) | 16 | 5.798 | 6.402 | 9.035 | 20.27% |
| 3e-4 | 10 | 5.842 | 6.440 | 9.153 | 19.79% |
| 1e-3 | 9 | 5.842 | 6.471 | 9.134 | 19.40% |
| 3e-3 | 16 | 5.848 | 6.481 | 9.073 | 19.28% |
| 1e-2 | 16 | 5.835 | 6.445 | 9.075 | 19.73% |

Validation thấp nhất ở 0 và `1e-5` (bằng nhau đến độ chính xác báo cáo); `3e-5` cho test MAE thấp nhất.

### 7.4. LSTM — gradient clipping

| Max gradient norm | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 15 | 5.815 | **6.393** | 9.063 | **20.38%** |
| **0.25** | 9 | **5.792** | 6.457 | 9.106 | 19.57% |
| 0.5 | 9 | 5.829 | 6.485 | 9.171 | 19.23% |
| 1.0 (default) | 16 | 5.798 | 6.402 | **9.035** | 20.27% |
| 2.0 | 11 | 5.839 | 6.429 | 9.121 | 19.93% |
| 5.0 | 10 | 5.853 | 6.511 | 9.251 | 18.90% |

`0.25` có validation MAE thấp nhất, trong khi `0.1` có test MAE thấp nhất; kết quả chỉ có một seed.

### 7.5. LSTM — tổ hợp tham số và control 100/15

Tổ hợp được chọn theo test skill từ các sweep riêng, vì vậy đây là thí nghiệm khám phá chứ không phải đánh giá holdout độc lập.

| Cấu hình | LR | Weight decay | Clip norm | Best epoch | Validation MAE ↓ | Test MAE ↓ | Test RMSE ↓ | Skill vs B0 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tổ hợp high-skill | 5e-3 | 3e-5 | 0.1 | 9 | 5.824 | **6.391** | 9.101 | **20.39%** |
| Control mặc định 100/15 | 1e-3 | 1e-4 | 1.0 | 16 | **5.798** | 6.402 | **9.035** | 20.27% |

Tổ hợp có validation MAE kém hơn control `0.025 µg/m³`; test MAE thấp hơn chỉ khoảng `0.010 µg/m³`, nên chưa có cơ sở kết luận tổ hợp tốt hơn.

### 7.6. GRU — toàn bộ sweep 27 cấu hình

GRU (Gated Recurrent Unit) là mạng hồi tiếp xử lý chuỗi thời gian bằng hai cổng chính: **reset** điều chỉnh lượng trạng thái cũ dùng để tạo trạng thái ứng viên, còn **update** điều hòa việc giữ trạng thái cũ hay thay bằng trạng thái mới. Khác với LSTM, GRU không tách riêng cell state và các cổng input/forget/output.

Ở mỗi giờ `t`, feature `x_t` được nối với embedding trạm `e_s`, tạo đầu vào `a_t = [x_t; e_s]`. Một dạng viết các phép cập nhật của GRU là:

$$
r_t = \sigma(W_{ir}a_t + b_{ir} + W_{hr}h_{t-1} + b_{hr})
$$
$$
u_t = \sigma(W_{iu}a_t + b_{iu} + W_{hu}h_{t-1} + b_{hu})
$$
$$
n_t = \tanh\left(W_{in}a_t + b_{in}
 + r_t \odot (W_{hn}h_{t-1} + b_{hn})\right)
$$
$$
h_t = (1-u_t)\odot n_t + u_t\odot h_{t-1}
$$

Trong đó `r_t` là reset gate, `u_t` là update gate, `n_t` là trạng thái ứng viên và `h_t` là trạng thái ẩn mới. Trạng thái cuối `h_T` đi qua prediction head để dự đoán phần dư quanh persistence:

$$
q = \operatorname{LayerNorm}(h_T), \qquad
v = \operatorname{GELU}(W_1\operatorname{Dropout}(q)+b_1)
$$
$$
\widehat{\Delta}_{s,t} = W_2v+b_2, \qquad
\hat y_{s,t+1} = \max(0, B_0(s,t)+\widehat{\Delta}_{s,t})
$$

Trong thử nghiệm này, GRU dùng cùng chuỗi đầu vào 24 giờ và station embedding như LSTM, với 2 lớp recurrent, hidden dimension mặc định 64 và station embedding 8 chiều. Mục đích là so sánh hai kiến trúc trên cùng dữ liệu và protocol; phần này không thay đổi mô hình LSTM được đề xuất.

Các dòng control và sweep đơn dùng 40/8; dòng tổ hợp dùng 100/15. Tham số của một nhóm được đổi riêng so với default. Skill được tính trên cùng B0 và test OpenAQ.  

| Nhóm | Cấu hình | Hidden | Dropout | LR | WD | Clip | Best epoch | Validation MAE | Test MAE | RMSE | Skill |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Control | Default | 64 | 0.20 | 0.001 | 0.0001 | 1 | 15 | 5.764 | 6.308 | 8.941 | 21.43% |
| Hidden | 32 | 32 | 0.20 | 0.001 | 0.0001 | 1 | 25 | 5.733 | 6.370 | 9.097 | 20.66% |
| Hidden | 128 | 128 | 0.20 | 0.001 | 0.0001 | 1 | 16 | 5.725 | 6.237 | 8.826 | **22.32%** |
| Dropout | 0.1 | 64 | 0.10 | 0.001 | 0.0001 | 1 | 7 | 5.809 | 6.310 | 8.968 | 21.41% |
| Dropout | 0.3 | 64 | 0.30 | 0.001 | 0.0001 | 1 | 12 | 5.882 | 6.468 | 9.079 | 19.44% |
| Learning rate | 1e-4 | 64 | 0.20 | 0.0001 | 0.0001 | 1 | 39 | 5.826 | 6.447 | 9.157 | 19.70% |
| Learning rate | 2e-4 | 64 | 0.20 | 0.0002 | 0.0001 | 1 | 23 | **5.718** | 6.388 | 9.051 | 20.44% |
| Learning rate | 3e-4 | 64 | 0.20 | 0.0003 | 0.0001 | 1 | 25 | 5.735 | 6.317 | 8.951 | 21.32% |
| Learning rate | 5e-4 | 64 | 0.20 | 0.0005 | 0.0001 | 1 | 23 | 5.761 | 6.366 | 8.996 | 20.71% |
| Learning rate | 7e-4 | 64 | 0.20 | 0.0007 | 0.0001 | 1 | 15 | 5.770 | 6.305 | 8.930 | 21.47% |
| Learning rate | 1.5e-3 | 64 | 0.20 | 0.0015 | 0.0001 | 1 | 17 | 5.728 | 6.282 | 8.891 | 21.75% |
| Learning rate | 2e-3 | 64 | 0.20 | 0.002 | 0.0001 | 1 | 7 | 5.735 | 6.355 | 9.059 | 20.84% |
| Learning rate | 3e-3 | 64 | 0.20 | 0.003 | 0.0001 | 1 | 13 | 5.815 | 6.391 | 9.037 | 20.40% |
| Learning rate | 5e-3 | 64 | 0.20 | 0.005 | 0.0001 | 1 | 7 | 6.010 | 6.492 | 9.256 | 19.14% |
| Weight decay | 0 | 64 | 0.20 | 0.001 | 0 | 1 | 7 | 5.764 | 6.410 | 9.099 | 20.16% |
| Weight decay | 1e-5 | 64 | 0.20 | 0.001 | 1e-5 | 1 | 7 | 5.764 | 6.410 | 9.099 | 20.16% |
| Weight decay | 3e-5 | 64 | 0.20 | 0.001 | 3e-5 | 1 | 13 | 5.764 | 6.314 | 8.929 | 21.36% |
| Weight decay | 3e-4 | 64 | 0.20 | 0.001 | 0.0003 | 1 | 7 | 5.737 | 6.379 | 9.036 | 20.55% |
| Weight decay | 1e-3 | 64 | 0.20 | 0.001 | 0.001 | 1 | 13 | 5.771 | 6.312 | 8.940 | 21.38% |
| Weight decay | 3e-3 | 64 | 0.20 | 0.001 | 0.003 | 1 | 15 | 5.825 | 6.349 | 8.992 | 20.92% |
| Weight decay | 1e-2 | 64 | 0.20 | 0.001 | 0.01 | 1 | 15 | 5.782 | 6.301 | 8.933 | 21.52% |
| Gradient clipping | 0.1 | 64 | 0.20 | 0.001 | 0.0001 | 0.1 | 15 | 5.772 | 6.300 | 8.900 | 21.53% |
| Gradient clipping | 0.25 | 64 | 0.20 | 0.001 | 0.0001 | 0.25 | 15 | 5.775 | 6.325 | 8.949 | 21.23% |
| Gradient clipping | 0.5 | 64 | 0.20 | 0.001 | 0.0001 | 0.5 | 12 | 5.803 | 6.318 | 8.903 | 21.31% |
| Gradient clipping | 2 | 64 | 0.20 | 0.001 | 0.0001 | 2 | 13 | 5.745 | 6.279 | 8.904 | 21.79% |
| Gradient clipping | 5 | 64 | 0.20 | 0.001 | 0.0001 | 5 | 16 | 5.768 | 6.266 | 8.856 | 21.96% |
| Combined | High-skill combination | 64 | 0.20 | 0.005 | 3e-5 | 0.1 | 7 | 5.908 | 6.543 | 9.341 | 18.50% |

Trong sweep GRU, learning rate `2e-4` có validation MAE thấp nhất (`5.718`); hidden 128 có test MAE thấp nhất (`6.237`) và skill test cao nhất (`22.32%`). Do chọn lọc nhiều cấu hình trên cùng test, các giá trị test không chứng minh cấu hình nào tổng quát hóa tốt hơn. Tổ hợp high-skill GRU với control cùng lịch 100/15 cũng không cải thiện validation: lần lượt `5.908` so với `5.764` MAE.

![Các sweep GRU](./gru_tuning/gru_sweeps.png)

## 8. Kết luận, phạm vi và giới hạn

- Các sweep LSTM gợi ý dropout 0.1, LR `5e-4`, weight decay 0/`1e-5` và clip norm 0.25 làm ứng viên kiểm chứng; đây là kết quả riêng từng tham số, chưa xác nhận tương tác.
- Trong các sweep GRU, hidden 128 có test skill cao nhất, còn LR `2e-4` có validation MAE thấp nhất; đây là kết quả đơn seed và cần kiểm chứng thêm.
- Những lượt LSTM/GRU được báo cáo tốt hơn B0 persistence trên split test hiện tại; các moving-average baseline trong thử nghiệm này kém B0.
- Chưa thể gọi đây là mô hình SOTA: không có so sánh với benchmark công bố cùng dữ liệu/phân chia, và chưa có holdout mới độc lập.
- Mỗi cấu hình tuning hiện chỉ có một seed; không thể suy ra độ ổn định hoặc khoảng tin cậy từ những lượt này.
- Phân tích tiếp theo nên dùng một giai đoạn thời gian mới làm test chưa đụng tới, xác nhận ứng viên qua nhiều seed, và báo cáo metric theo trạm/mùa cùng độ phủ.

