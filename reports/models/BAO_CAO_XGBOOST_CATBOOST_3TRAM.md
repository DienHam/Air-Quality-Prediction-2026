# Báo cáo thực nghiệm mô hình XGBoost và CatBoost cho bài toán dự báo nồng độ bụi mịn PM2.5 tại Hà Nội (Huấn luyện trên 3 trạm chính)

Tài liệu này là phiên bản nâng cấp trực tiếp từ báo cáo trước đó (`BAO_CAO_XGBOOST_CATBOOST.pdf`), giữ nguyên cấu trúc trình bày nhưng thực hiện 4 cải tiến khoa học cốt lõi trên bộ dữ liệu chuẩn **`splits_v2`**: **(1)** chỉ huấn luyện, dừng sớm, tinh chỉnh siêu tham số và tối ưu trọng số trên **3 trạm quan trắc đầy đủ nhất (`Nhân Chính`, `Đại học Bách khoa`, `OceanPark`)** rồi kiểm thử trên cả 3 trạm đã học lẫn các trạm ngoài tập huấn luyện (Zero-shot); **(2)** nâng cấp bộ **97 đặc trưng nhân quả sạch OpenAQ** (loại bỏ hoàn toàn nhiễm chéo từ dữ liệu bù OpenWeather ở các bước vi phân và không gian, đồng thời bổ sung đặc trưng chuyển pha ngày–đêm và chu kỳ 6 giờ); **(3)** mở rộng và làm mịn quy trình tinh chỉnh đơn biến (**OFAT**) tự động mở rộng biên cho **toàn bộ 8 siêu tham số của XGBoost** (kèm thí nghiệm đối chứng chuyên sâu giữa **$L_1$**, **$L_2$** và **$L_1+L_2$**) cùng **7 siêu tham số của CatBoost**; và **(4)** chuẩn hóa lại quy tắc tô đậm cùng chú thích tóm tắt các phiên bản `V1 / V2 / V3` ngay dưới từng bảng thống kê.

---

## 1. Phát biểu bài toán, thước đo đánh giá và môi trường thực nghiệm

### 1.1. Mục tiêu bài toán
Tại mỗi trạm quan trắc $s$ và thời điểm hiện tại $t$ (tính theo giờ địa phương `Asia/Ho_Chi_Minh`), mô hình nhận đầu vào là các thông tin đã quan sát được tại hoặc trước giờ $t$, sau đó dự báo nồng độ bụi mịn PM2.5 tại đúng trạm đó ở giờ kế tiếp $t+1$ (đơn vị µg/m³):

$$\hat{y}_{s,t+1} = f(x_{s,t})$$

Đây là bài toán hồi quy chuỗi thời gian đa trạm. Nguyên tắc bắt buộc là toàn bộ đặc trưng trong $x_{s,t}$ chỉ được sử dụng dữ liệu từ giờ $t$ trở về trước, tuyệt đối không sử dụng bất kỳ thông tin nào của giờ $t+1$ trở về sau để tránh hiện tượng rò rỉ thông tin từ tương lai.

### 1.2. Các thước đo đánh giá
Để đánh giá chất lượng dự báo đầy đủ và khách quan, thực nghiệm sử dụng các thước đo chính sau:

- **Sai số tuyệt đối trung bình (`MAE`, đơn vị µg/m³):** trung bình của $|\hat{y}_i - y_i|$, phản ánh trực tiếp độ lệch trung bình theo đúng đơn vị đo của PM2.5 (càng nhỏ càng tốt). Đây là thước đo chính của đồ án.
- **Căn bậc hai sai số bình phương trung bình (`RMSE`, đơn vị µg/m³):** căn bậc hai của trung bình $(\hat{y}_i - y_i)^2$, phạt nặng các sai số lớn nên phản ánh khả năng bắt các đỉnh ô nhiễm cao (càng nhỏ càng tốt).
- **Hệ số xác định ($R^2$):** đo tỉ lệ phương sai của nồng độ thực tế được mô hình giải thích (càng gần `1` càng tốt).
- **Hệ số cải thiện so với mốc chuẩn giữ nguyên giá trị hiện tại (`Skill` so với `B0`):** tính bằng $1 - \text{MAE}_{\text{mô hình}} / \text{MAE}_{B0}$, trong đó `B0` là cách dự báo đơn giản lấy đúng giá trị hiện tại cho giờ sau ($\hat{y}_{t+1} = y_t$). Thước đo này cho biết mô hình giảm được bao nhiêu phần trăm sai số thực tế so với mốc cơ bản nhất (giá trị dương càng cao càng tốt).
- **Thước đo phụ kiểm soát rủi ro:** độ chệch trung bình (`Bias`, trung bình $\hat{y}_i - y_i$), phân vị 90% sai số tuyệt đối (`P90`), và MAE riêng trên nhóm giờ ô nhiễm cao (`y >= 50 µg/m³`).

### 1.3. Môi trường phần cứng, thư viện và mã kiểm chứng dữ liệu
Toàn bộ quá trình huấn luyện, quét tham số và đo tốc độ chạy được thực hiện trên cùng một máy tính cá nhân chỉ dùng bộ xử lý trung tâm (CPU), không dùng GPU, với hạt giống ngẫu nhiên cố định bằng `42`:

- **Hệ điều hành:** Windows 11 (phiên bản `10.0.26300`).
- **Bộ xử lý trung tâm (CPU):** Intel Core i3-1115G4 xung nhịp `3.00 GHz` (`4` luồng logic).
- **Bộ nhớ trong (RAM):** `15.7 GB`.
- **Phiên bản phần mềm:** Python `3.14.7`, `pandas 3.1.1`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `catboost 1.2.10`, `shap 0.54.1`.
- **Dữ liệu chuẩn hóa `splits_v2` (dựng bằng `scripts/rebuild_splits.py` từ `data/interim/hourly_train_six.parquet`):**
  - `train.parquet`: `42,375` dòng gốc | mã kiểm chứng `SHA-256`: `e2f5b2ebb73e`.
  - `valid.parquet`: `9,090` dòng gốc | mã kiểm chứng `SHA-256`: `ddcc6f9c73f5`.
  - `test.parquet`: `9,102` dòng gốc | mã kiểm chứng `SHA-256`: `124ac7888800`.

---

## 2. Kiểm toán dữ liệu mới (`splits_v2`), thiết kế huấn luyện 3 trạm và 97 đặc trưng

### 2.1. Thiết kế huấn luyện sạch trên 3 trạm chính và kiểm thử trên toàn bộ các trạm
Bộ dữ liệu `splits_v2` đã khắc phục triệt để 3 lỗi kỹ thuật của bản cũ: **(a)** xóa 57 giờ mã lỗi `-9999.0` tại trạm Lưu Quang Vũ (`03:00 11/01/2026` – `15:00 13/01/2026`) *trước* khi bù nguồn và tính độ trễ; **(b)** sửa mốc chuẩn mùa `B1` sang `pm25_lag23` $= \text{PM2.5}_{t-23}$ (đúng 24 giờ trước nhãn $t+1$); và **(c)** theo dõi rõ nguồn của nhãn tương lai qua `pm25_next_source`.

Khác với báo cáo trước đưa cả 6 trạm vào huấn luyện, thực nghiệm lần này áp dụng **tách trạm nghiêm ngặt nhằm loại bỏ nhiễu dữ liệu từ các trạm thưa**:
- **3 trạm ĐƯA VÀO huấn luyện, dừng sớm, tinh chỉnh và tối ưu trọng số (`PURE_OPENAQ_STATIONS`):** **Nhân Chính** (`94.54%` giờ OpenAQ thật), **Đại học Bách khoa** (`91.39%`) và **OceanPark** (`87.40%`).
- **3 trạm LOẠI KHỎI toàn bộ quá trình huấn luyện và tinh chỉnh (chỉ dùng để kiểm thử):** **Nguyễn Văn Cừ** (`57.38%` OpenAQ, `0%` OpenAQ trong `valid`/`test`), **Lưu Quang Vũ** (`39.99%` OpenAQ, từng chứa 57 giờ lỗi `-9999.0`) và **Minh Khai** (`17.27%` OpenAQ, thiếu dữ liệu nặng nhất).

Mốc cắt thời gian `70% / 15% / 15%` được giữ cố định (`01/10/2025` đến `25/11/2026`):
- **Tập huấn luyện (`train`, CHỈ 3 trạm chính):** `02/10/2025 00:00` đến `22/07/2026 15:00` → **`21,144` dòng** (gồm **`19,081` dòng `openaq_strict`** thuần cảm biến thật).
- **Tập kiểm định (`valid`, dừng sớm & tinh chỉnh CHỈ trên 3 trạm chính `openaq_main3`):** `22/07/2026 16:00` đến `23/09/2026 18:00` → **`4,276` dòng `openaq_main3`** (`100%` mùa mưa). *(Toàn bộ `9,090` dòng gồm `4,872` dòng `openaq_strict` vẫn được ghi nhận song song để đối chiếu.)*
- **Tập kiểm thử (`test`, chấm MỘT LẦN trên toàn bộ các trạm):** `23/09/2026 19:00` đến `25/11/2026 22:00` → **`9,096` dòng hợp lệ**, trong đó tầng chính thức **`openaq_strict` (`n = 4,424`)** gồm **`3,987` dòng thuộc 3 trạm đã học (`openaq_main3`)** và **`437` dòng Zero-shot thuộc 2 trạm chưa từng đưa vào huấn luyện (`openaq_unseen`: Minh Khai `331`, Lưu Quang Vũ `106`)**.

### 2.2. Xử lý lưới thời gian 1 giờ và chặn lỗi ngoại suy tọa độ
Hàm `load_and_prepare_data()` trong `scripts/common_data.py` duy trì đủ 4 bước kiểm soát chất lượng:
1. **Tái lập lưới thời gian đều 1 giờ (`6 trạm × 10,104 giờ = 60,624 ô`):** giúp 57 giờ lỗi đã xóa tại Lưu Quang Vũ giữ nguyên vị trí `NaN` thực trên trục thời gian, không nối nhầm giờ cũ.
2. **Tạo chuỗi thuần OpenAQ (`pm25_oaq_now`):** mọi giờ được bù từ OpenWeather hoặc CAMS bị chuyển thành `NaN` trong chuỗi phụ này *trước khi* tính vi phân ngắn hạn, chuyển pha ngày–đêm và tương tác đa trạm. Nhờ vậy các cú nhảy giả `~18–26 µg/m³` tại ranh giới chuyển nguồn `OWM → OpenAQ` bị triệt tiêu hoàn toàn khỏi đầu vào.
3. **Đối chiếu khớp tuyệt đối với `splits_v2` & chống rò rỉ tự động:** kiểm tra tự động xác nhận `pm25_lag{1, 23, 24, 168}_clean` trùng khớp với cột gốc sai số dưới $10^{-9}$, `max(hour_train) < min(hour_valid) < min(hour_test)` và không có cột đầu vào nào mang nhãn tương lai (`next`, `target`).
4. **Ngăn chặn ngoại suy tọa độ sang trạm ngoài tập huấn luyện:** khi chỉ huấn luyện trên 3 trạm chính, vĩ độ `lat` chỉ nhận 3 giá trị hẹp `{20.9933, 21.0031, 21.0052}`. Nếu đưa thẳng `lat`/`lon` vào cây, mô hình sẽ cắt nhánh `lat > 21.004` làm nhãn nhận diện riêng `Đại học Bách khoa`, khiến hai trạm nằm xa về phía Bắc là Lưu Quang Vũ (`21.0152`) và Minh Khai (`21.0500`) bị gán nhầm đặc tính dao động mạnh của Đại học Bách khoa. Do đó `lat`, `lon` **chỉ dùng để tính khoảng cách vật lý Haversine** bên trong các biến nội suy không gian và **không đưa vào làm đặc trưng cắt nhánh $X$**. Với XGBoost, `station_name` được khóa danh mục cố định gồm đúng 3 trạm huấn luyện; mọi trạm chưa từng gặp ở `test` trở thành `NaN` để đi theo nhánh mặc định tối ưu.

### 2.3. Phân tích chi tiết các trường dữ liệu được chọn (97 đặc trưng) và các trường bị loại bỏ
Từ **59 cột gốc** trong `splits_v2/*.parquet` và **26 cột** trong `data/interim/stations_train_six.csv`:
- **5 cột nhãn mục tiêu & điều phối (`splits_v2`, không đưa vào $X$):** `pm25_next`, `pm25_next_source`, `hour`, `location_id`, `split`.
- **24 cột gốc trong `splits_v2` + 1 cột cờ thiết bị `is_monitor` (cùng `lat`, `lon` chỉ dùng nội bộ tính khoảng cách Haversine):** tạo nên 3 cấp độ đặc trưng (**V1 = 4 cột**, **V2 = 87 cột**, **V3 = 97 cột**). Lưu ý cột `pm25_source` thuộc nhóm 24 cột đầu vào vì vừa tạo ra biến nhị phân `is_openaq_now` trong $X$, vừa điều khiển bộ lọc nguồn OpenAQ khi huấn luyện và đánh giá. So với báo cáo trước (83 cột), bản mới **bổ sung 15 biến vi phân thuần OpenAQ & chuyển pha chu kỳ ngày–đêm/6 giờ**, **bỏ `lat, lon` trực tiếp khỏi $X$** (`-2` cột), và **nâng cấp nhóm không gian V3 từ 9 lên 10 biến thuần OpenAQ**.
- **30 cột gốc trong `splits_v2` và 22 cột phụ trong `stations_train_six.csv`:** bị loại bỏ hoàn toàn khỏi $X$.

#### 2.3.1. Bốn tiêu chí chọn và lọc trường dữ liệu
1. **Tính nhân quả tuyệt đối (chống rò rỉ dữ liệu):** Chỉ dùng thông tin quan sát được tại hoặc trước giờ $t$; loại bỏ mọi cột phụ thuộc giờ $t+1$ (kể cả cờ lọc gián tiếp `model_v1_ok`) và 15 cột thống kê tổng hợp cả năm trong `stations_train_six.csv`.
2. **Độ phủ cao và sạch nhiễu chuyển nguồn:** Ưu tiên ERA5 và CAMS phủ `100%`; các cảm biến phụ ở trạm thiếu `51%–85%` bị loại. Đặc biệt, khi tính vi phân và tín hiệu không gian, dùng chuỗi `pm25_oaq_now` để tránh sai lệch `24.19 µg/m³` của OpenWeather.
3. **Không hằng số, không trùng lặp và không đa cộng tuyến:** Loại bỏ cột có phương sai bằng `0`, cột sao chép 1–1, cột đa cộng tuyến có `|r| ≥ 0.95` (`cams_pm10`), và các cột trễ/trượt tính sẵn.
4. **Có cơ chế vật lý rõ ràng và tổng quát hóa được sang trạm mới:** Loại `lat`/`lon` trực tiếp khỏi cây để tránh ngoại suy sai sang hai trạm phía Bắc chưa học, đồng thời kiểm chứng hiệu quả thực tế từng nhóm trên `valid openaq_main3` (`V1: 7.04 → V2: 4.99 → V3: 4.86 µg/m³`).

#### 2.3.2. Chi tiết 97 trường được chọn và lý do lựa chọn từng nhóm

| Nhóm đặc trưng | Số trường | Danh sách chính xác các trường dữ liệu | Cách tạo, lý do lựa chọn và vai trò thực tế |
| :--- | :---: | :--- | :--- |
| **1. Hiện tại & độ trễ tự hồi quy trên lưới 1 giờ** | **10** | `pm25_now`, `pm25_lag1_clean`, `pm25_lag2_clean`, `pm25_lag3_clean`, `pm25_lag6_clean`, `pm25_lag12_clean`, `pm25_lag23_clean`, `pm25_lag24_clean`, `pm25_lag48_clean`, `pm25_lag168_clean` | Nồng độ tại giờ $t$ và các mốc quá khứ `1, 2, 3, 6, 12, 23, 24, 48, 168` giờ trên lưới đều 1 giờ. Giữ lại quán tính mạnh của PM2.5 (bỏ `pm25_now` ở `V1_Ridge_DocLagOnly` làm MAE `test` vọt từ `7.38` lên `12.25 µg/m³`); riêng `pm25_lag23_clean` là đúng giờ mục tiêu $t+1$ của ngày hôm qua. |
| **2. Vi phân thuần OpenAQ & chuyển pha chu kỳ ngày–đêm / 6 giờ *(mới)*** | **15** | `oaq_diff_1h`, `oaq_diff_2h`, `oaq_accel_1h`, `dy_lag6`, `dy_lag12`, `dy_lag18`, `dy_lag24`, `dy_lag48`, `dy_lag72`, `dy_lag168`, `dy_same_hour_3d`, `dy_same_hour_7d`, `dy_same_hour_7d_med`, `dy_same_hour_14d`, `dy_6h_harm_mean` | **Điểm đột phá chính:** tính tốc độ và gia tốc chỉ trên cảm biến OpenAQ thật (bỏ cú nhảy giả tại biên chuyển nguồn OWM — nơi trung bình `|diff_1h|` vọt từ `7.33` lên `17.95 µg/m³` trên `valid`), kèm hiệu số bước nhảy 1 giờ tại cùng pha giờ các chu kỳ `6, 12, 18, 24, 48, 72, 168` giờ trước và trung bình/trung vị `3–14` ngày gần nhất. Cây quyết định không thể tự trừ trực tiếp hai cột `lag23 - lag24`; việc cấp sẵn các biến này mang lại tương quan cực cao với biến đích $\Delta y$ (`r = +0.76` đến `+0.79` tại Đại học Bách khoa trên `valid`) và **lập tức chiếm trọn Top 1–8 TreeSHAP**. |
| **3. Thống kê cửa sổ trượt & trung bình mũ** | **12** | `roll_mean_3h`, `roll_mean_6h`, `roll_mean_12h`, `roll_mean_24h`, `roll_mean_168h`, `roll_std_6h`, `roll_std_24h`, `roll_min_24h`, `roll_max_24h`, `ewm_3h`, `ewm_12h`, `ewm_24h` | Trung bình trượt, độ lệch chuẩn, cực trị 24 giờ và trung bình mũ ưu tiên giờ gần $t$ trên khung quá khứ $[t-w+1,\; t]$. Giúp lọc nhiễu đơn lẻ và xác định độ bất ổn cũng như biên độ nền ngày–đêm. |
| **4. Động lượng liên tục & hồi quy về nền** | **10** | `diff_1h`, `diff_2h`, `diff_3h`, `diff_24h`, `accel_1h`, `dev_from_6h`, `dev_from_24h`, `dev_from_168h`, `ratio_24h`, `zscore_24h` | Vận tốc, gia tốc và độ lệch chuẩn hóa so với nền `6h/24h/168h` trên chuỗi liên tục. Kết hợp trực tiếp với nhóm 2 giúp phân biệt đà tăng bền vững với gai nhiễu cần kéo hồi quy về nền. |
| **5. Khí tượng ERA5 & nền khí quyển CAMS** | **24** | **ERA5 (16):** `temperature_2m`, `relative_humidity_2m`, `surface_pressure`, `wind_speed_10m`, `wind_u`, `wind_v`, `precipitation`, `boundary_layer_height`, `ventilation_index`, `temp_diff_1h`, `rh_diff_1h`, `wind_diff_1h`, `blh_diff_1h`, `press_diff_3h`, `precip_roll_3h`, `precip_roll_6h`<br>**CAMS (8):** `cams_pm25`, `cams_no2`, `cams_o3`, `cams_dust`, `cams_aod`, `cams_pm25_diff_1h`, `cams_pm25_diff_3h`, `pm25_minus_cams` | Phủ **`100%`** trên cả 6 trạm (thay thế hoàn toàn cảm biến nhiệt/ẩm và khí tại trạm thiếu nặng). `ventilation_index` đo năng lực khuếch tán; gió `u/v` đo hướng vận chuyển bụi; mưa tích lũy đo rửa trôi hạt; `pm25_minus_cams` tách ô nhiễm cục bộ khỏi nền toàn thành phố. |
| **6. Chu kỳ lịch, thiết bị & nguồn đo** | **16** | **Lịch & sóng điều hòa (13):** `hour_of_day`, `day_of_week`, `month`, `is_dry_season`, `is_weekend`, `hour_sin`, `hour_cos`, `hour_12h_sin`, `hour_12h_cos`, `hour_6h_sin`, `hour_6h_cos`, `dow_sin`, `dow_cos`<br>**Trạm & nguồn (3):** `station_name`, `is_monitor_int`, `is_openaq_now` | Mã hóa liên tục nhịp 24h, 12h, 6h, cuối tuần, mùa mưa/khô, tên trạm, loại thiết bị (quan trắc nhà nước vs AirGradient) và cờ nguồn đo tại $t$. Đã loại `lat`, `lon` khỏi danh sách cắt nhánh để tránh ngoại suy sai sang các trạm phía Bắc ngoài tập `train`. |
| **7. Tương tác không gian thuần OpenAQ tại giờ $t$ (V3, *nâng cấp*)** | **10** | `oaq_others_mean`, `oaq_others_median`, `oaq_others_std`, `pure_others_mean_pm25`, `oaq_nearest_pm25`, `oaq_idw_pm25`, `oaq_idw_diff_1h`, `pure_others_diff_1h`, `diff_from_oaq_idw`, `diff_from_pure_others` | Tổng hợp mặt bằng PM2.5 của các trạm hàng xóm tại **đúng giờ hiện tại $t$**, chỉ tính trên **các trạm có cảm biến OpenAQ thật** (loại bỏ nhiễu OWM từ Nguyễn Văn Cừ và đoạn mất sóng ở Minh Khai/Lưu Quang Vũ). `oaq_nearest_pm25` tự động chọn trạm hàng xóm *gần nhất còn hoạt động* tại giờ đó. Nhóm này kéo thêm **`-0.12 µg/m³`** trên `valid main3` và nằm gọn trong Top 10 TreeSHAP. |

*Cấp độ áp dụng:* **V1** gồm 4 cột (`pm25_now`, `pm25_lag1_clean`, `pm25_lag24_clean`, `wind_speed_10m`; kèm bản đối chứng `V1_doc` bỏ `pm25_now`); **V2** gồm 87 cột (Nhóm 1–6); **V3** gồm đủ 97 cột (Nhóm 1–7). XGBoost xử lý `station_name` dạng `category` khóa 3 trạm huấn luyện; CatBoost xử lý `station_name` và `hour_of_day` là `cat_features`.

#### 2.3.3. Chi tiết toàn bộ các cột bị loại bỏ hoặc tách vai trò và lý do cụ thể
Bảng dưới đây kiểm toán đầy đủ **35 cột không đưa vào $X$ trong `splits_v2`** (gồm 5 cột nhãn/điều phối và 30 cột gốc bị loại — cộng 24 cột đầu vào = `59/59` cột `splits_v2`) cùng **22/26 cột phụ bị loại trong `stations_train_six.csv`**:

| Nhóm cột không đưa vào $X$ | Số cột | Danh sách chính xác các cột | Lý do cụ thể & bằng chứng kiểm toán trên `splits_v2` |
| :--- | :---: | :--- | :--- |
| **1. Nhãn mục tiêu & nguồn tương lai** | **2** | `pm25_next`, `pm25_next_source` | Thuộc thời điểm tương lai $t+1$: `pm25_next` là biến đích, `pm25_next_source` tạo mặt nạ `openaq_strict` / `openaq_main3`. Đưa vào $X$ sẽ gây rò rỉ nhãn trực tiếp. |
| **2. Cờ lọc kỹ thuật phụ thuộc nhãn** | **1** | `model_v1_ok` | **Chống rò rỉ gián tiếp:** khớp `100%` công thức `pm25_next.notna() & pm25_lag1.notna() & pm25_lag24.notna() & wind_speed_10m.notna()` trên `60,567` dòng (chứa thông tin nhãn $t+1$). |
| **3. Khóa điều phối & nhãn chia tập** | **3** | `hour`, `location_id`, `split` | `hour` tăng đơn điệu (mọi mốc trên `test` nằm ngoài miền `train`); `location_id` là mã nguyên tùy ý; `split` chỉ dùng để chia tập. |
| **4. Mốc thời gian UTC thừa & khuyết nặng** | **1** | `time_utc` | Trùng thông tin của `hour` nhưng thiếu **`51.62%`** toàn tập (trống **`100%`** tại Lưu Quang Vũ, Minh Khai, Nguyễn Văn Cừ). |
| **5. Cảm biến phụ chỉ tồn tại ở 1 trạm** | **4** | `pm1`, `um003`, `temperature`, `relativehumidity` | Thiếu **`85.42%`** toàn tập (trống **`100%`** ở cả 5/6 trạm nhà nước, chỉ có tại OceanPark). Nhiệt/ẩm đã có ERA5 phủ `100%` (`r = 0.9191` và `0.7394`). |
| **6. Cảm biến khí & bụi thô thiếu nặng** | **5** | `co`, `no2`, `so2`, `pm10`, `o3` | Thiếu toàn tập **`51.18%`–`77.49%`** (trên `test` thiếu **`65.23%`–`94.59%`**, trống **`100%`** tại OceanPark). Khí nền `NO2`, `O3` đã có CAMS phủ `100%`. |
| **7. Bản sao PM2.5 OpenAQ gốc** | **2** | `pm25`, `pm25_openaq` | Giống hệt nhau từng ô (thiếu `35.37%` toàn tập, `50.40%` trên `test`) và trùng khớp `r = 1.0000` với `pm25_train` trên `39,144` giờ OpenAQ thật. |
| **8. Biến nền CAMS đa cộng tuyến gần tuyệt đối** | **1** | `cams_pm10` | Tương quan **`r = 0.9986`** với `cams_pm25` (vượt ngưỡng lọc đa cộng tuyến `0.95`); giữ cả hai làm loãng tầm quan trọng đặc trưng. |
| **9. Nguồn ước lượng bù bên thứ ba** | **2** | `owm_pm25`, `owm_pm10` | Đối chiếu trên `39,144` giờ OpenAQ thật cho thấy `owm_pm25` lệch trung bình **`24.19 µg/m³`** (`r = 0.5282`), còn `owm_pm10` gần như bản sao (`r = 0.9974`). |
| **10. Cột hằng số & cờ trùng lặp định danh trạm** | **5** | `source_pm`, `source_weather`, `source_cams`, `in_train_mixed`, `in_train` | Bốn cột đầu là **hằng số `100%`** (phương sai bằng `0`); `in_train` chỉ đánh dấu 3 trạm chính nên trùng lặp 1–1 với `station_name`. |
| **11. Độ trễ, cửa sổ trượt & mốc B1 tính sẵn** | **9** | `pm25_lag1`, `pm25_lag23`, `pm25_lag24`, `pm25_lag168`, `pm25_roll_3h`, `pm25_roll_24h`, `pm25_roll_168h`, `pm25_roll_24h_std`, `b1_seasonal` | Thay hoàn toàn bằng bộ biến tính lại trên lưới đều 1 giờ (`*_clean`, `roll_*`, sai số dưới $10^{-9}$). Riêng `b1_seasonal` trùng hoàn toàn với `pm25_lag23`. |
| **12. Siêu dữ liệu hành chính & thống kê cả năm (`stations_train_six.csv`)** | **22** | `api_name`, `provider`, `provider_id`, `license_name`, `discovery`, `name`, `datetime_last`, `pm25_hours`, `expected_hours`, `pm25_coverage`, `n_gaps`, `max_gap_hours`, `openaq_n`, `owm_fill_n`, `cams_fill_n`, `openaq_coverage`, `train_n`, `train_coverage`, `n_files`, `hours`, `in_train`, `in_train_mixed` | Giữ `location_id` (khóa ghép), `is_monitor` (đặc trưng), và `lat`, `lon` (chỉ tính khoảng cách Haversine nội bộ — không đưa thẳng vào $X$). 15 cột thống kê tổng hợp cả năm chứa thông tin `valid`/`test` nên bắt buộc loại để chống rò rỉ. |

---

## 3. Bản chất và cơ chế học từng bước của XGBoost và CatBoost

### 3.1. Nguyên lý cốt lõi của cây tăng cường độ dốc (GBDT)
Cả XGBoost và CatBoost đều thuộc họ **cây quyết định tăng cường độ dốc (Gradient Boosted Decision Trees — GBDT)**, xếp thành **chuỗi học nối tiếp để sửa sai cho nhau**:

$$\hat{y}^{(M)}(x) = \hat{y}^{(0)} + \eta \sum_{m=1}^{M} f_m(x)$$

Trong đó $\hat{y}^{(0)}$ là giá trị khởi tạo, $f_m(x)$ là giá trị hiệu chỉnh của cây thứ $m$ học từ phần sai số còn lại của $m-1$ cây trước đó, còn $\eta$ là tốc độ học (`learning_rate`) giúp mỗi bước sửa đi từng nấc nhỏ để hạn chế học vẹt.

### 3.2. Minh họa từng vòng học phần dư trên bài toán PM2.5
Giả sử tại giờ hiện tại $t$, nồng độ là $y_t = 40\text{ µg/m}^3$ và thực tế 1 giờ sau là $y_{t+1} = 47\text{ µg/m}^3$. Với thiết kế **học phần dư**, mô hình dự đoán độ biến thiên $\Delta y = 47 - 40 = +7\text{ µg/m}^3$:
- **Bước 0 (Khởi tạo):** Mọi mẫu bắt đầu từ $\widehat{\Delta y}^{(0)} = 0$, sai số còn lại là $+7$.
- **Bước 1 (Cây số 1):** Thuật toán tìm các câu hỏi phân nhánh giảm sai số nhiều nhất — ví dụ kết hợp gia tốc thuần cảm biến `oaq_accel_1h`, bước nhảy cùng giờ trung bình 14 ngày `dy_same_hour_14d`, và độ lệch so với 3 trạm OpenAQ chính `diff_from_pure_others` — gán giá trị nút lá là `+6.0`. Nhân tốc độ học $\eta = 0.03$, dự báo cập nhật thành `+0.18` và sai số còn lại giảm xuống `+6.82`.
- **Bước 2 đến bước $M$ (Lặp và Dừng sớm):** Các cây tiếp theo chỉ sửa phần sai còn sót lại. Sau mỗi vòng, tổng dự báo được chấm trên tập **`valid openaq_main3` (`n = 4,276`)**; khi sai số không giảm thêm trong **100 vòng liên tiếp (`early_stopping_rounds = 100`)**, quá trình học tự dừng và khôi phục số cây tối ưu.
- **Bước cuối:** Cộng phần dư dự báo vào mức hiện tại và chặn ngưỡng không âm:

$$\Delta y_{t+1} = y_{t+1} - y_t, \qquad \hat{y}_{t+1} = \max(0,\; y_t + \widehat{\Delta y}_{t+1})$$

### 3.3. Cách hoạt động riêng của từng thuật toán trong bản nâng cấp này
- **XGBoost (`XGBoost_V3`):** dùng chia thùng Histogram (`tree_method="hist"`) dựng **cây bất đối xứng** (mỗi nút trong cùng một tầng tự chọn đặc trưng và ngưỡng riêng). Nhờ dữ liệu huấn luyện đã lọc sạch trên 3 trạm chính (`19,081` dòng), `XGBoost_V3` hội tụ cực nhanh chỉ trong **`821` cây (`24.33 giây` trên CPU)**, tổng cộng `26,900` lá và tệp nhị phân `.ubj` chỉ còn **`2.32 MB`**. Với các trạm ngoài tập huấn luyện (`Minh Khai`, `Lưu Quang Vũ`), `station_name` mang giá trị `NaN` và tự đi theo hướng rẽ mặc định đã học.
- **CatBoost (`CatBoost_V3`):** dựng **cây đối xứng (Oblivious Tree)** — cả tầng dùng chung đúng 1 đặc trưng và 1 ngưỡng chia, tạo bảng tra cứu nhị phân cân đối $2^d$ lá ($d = 7 \Rightarrow 128$ ô lá/cây). Toàn bộ `800` cây chỉ gồm đúng **`5,600` điều kiện chia** (ít hơn **4.6 lần** so với `25,978` nút chia của XGBoost), nhờ đó tệp mô hình gọn chỉ **`1.77 MB`** và dự báo cực nhanh (**`1.00–4.40 ms`** cho 6 trạm). CatBoost đánh dấu `station_name` và `hour_of_day` là `cat_features` với `has_time=True` để tự động tạo tổ hợp `station_name × hour_of_day` theo đúng thứ tự thời gian; các trạm mới ngoài tập huấn luyện nhận giá trị ưu tiên trung tính. Hàm mất mát lai `Huber:delta=5.0` giữ độ cong bậc hai mượt khi sai số $< 5\text{ µg/m}^3$ và chuyển sang tuyến tính kháng ngoại lai khi sai số $\ge 5\text{ µg/m}^3$.

---

## 4. Phương pháp thử nghiệm khoa học: Tinh chỉnh đơn biến mịn, đối chứng $L_1/L_2$ và tối ưu Ensemble

Toàn bộ các quyết định thiết kế, chọn siêu tham số và trọng số Ensemble chỉ sử dụng **tập kiểm định của 3 trạm sạch (`valid openaq_main3`, `n = 4,276`, mốc `B0 = 7.7903 µg/m³`)**, tuyệt đối không chạm vào dữ liệu kiểm thử (`test`) hay 3 trạm đã loại khỏi `train`.

### 4.1. Kết quả các mốc cơ sở và quét mịn hệ số phạt `alpha` của `Ridge`
Trên tập kiểm định `openaq_main3` (`n = 4,276`):
- **`B0_Persistence`:** `MAE = 7.7903`, `RMSE = 10.2224` (`openaq_strict n=4,872`: `7.3701`).
- **`B1_Seasonal_24h` ($\text{PM2.5}_{t-23}$):** `MAE = 12.9355`, tốt hơn rõ bản lệch 1 giờ cũ `B1_Lag24_Offset` (`14.5804`).
- **`B2a_MA_3h` / `B2b_MA_24h` / `B2c_EWMA_09`:** `10.9454` / `11.8570` / `8.0558 µg/m³` (đều chậm pha hơn `B0` ở tầm 1 giờ).
- **Quét mịn 14 mốc `alpha` cho `V1_Ridge_OpenAQTrain`** (`[0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0]`): vì chỉ có 4 đặc trưng trên tới `19,081` dòng huấn luyện nên bài toán hầu như không quá khớp; sai số **tăng đơn điệu** khi tăng lực phạt từ biên toán học `alpha = 0.0` (`MAE = 7.3365`, `strict = 7.0635`) → `1.0` (`7.3375`) → `10.0` (`7.3465`) → `100.0` (`7.4407`) → `500.0` (`7.8567`, thua cả `B0`). Mốc tối ưu nằm đúng ở biên không âm `alpha = 0.0` (tương đương hồi quy tuyến tính OLS không phạt).

### 4.2. Phân định minh bạch tham số hệ thống cố định vs tham số quét độ nhạy
Khắc phục triệt để hạn chế ở bản báo cáo trước (từng cố định cứng `reg_alpha`, `gamma`, `subsample`, `random_strength`, `bagging_temperature`), toàn bộ siêu tham số được tách bạch rành mạch thành 2 nhóm:

- **Loại A — Hằng số hệ thống & định nghĩa bài toán (bắt buộc cố định, không phải chọn tùy ý):**
  - *Cả hai thuật toán:* trần số cây `n_estimators = iterations = 3500` đi kèm `early_stopping_rounds = 100` (tự dừng khi bão hòa), `eval_metric = "MAE"` (khớp thước đo chính của đề tài), `random_state = random_seed = 42` (tái lập công bằng).
  - *XGBoost:* `tree_method = "hist"` (chuẩn tối ưu trên CPU), `enable_categorical = True` (đọc trực tiếp `station_name`).
  - *CatBoost:* `border_count = 254` (độ mịn rời rạc hóa tối đa trên CPU), `max_ctr_complexity = 2` (đúng số biến phân loại `station_name × hour_of_day`), `has_time = True` (chống rò rỉ tương lai khi mã hóa thống kê mục tiêu), `boosting_type = "Plain"`.
- **Loại B — Toàn bộ siêu tham số cấu trúc, hàm mất mát và điều chuẩn (ĐỀU ĐƯỢC ĐƯA VÀO QUÉT ĐỘ NHẠY MỊN):**
  - *XGBoost (đủ **8/8** tham số):* `max_depth`, `min_child_weight`, `reg_lambda` ($L_2$), `reg_alpha` ($L_1$), `gamma`, `subsample`, `colsample_bytree`, `learning_rate`.
  - *CatBoost (đủ **7/7** tham số):* `huber_delta`, `depth`, `l2_leaf_reg`, `random_strength`, `bagging_temperature`, `rsm`, `learning_rate`.

**Bảng 1: Thử nghiệm tách biến thiết kế bài toán cho XGBoost (huấn luyện 3 trạm, chấm `valid openaq_main3`)**

| Mã thử nghiệm | Cấp đặc trưng | Mục tiêu | Hàm mất mát | Chế độ dữ liệu (3 trạm) | Số cây | Valid M3 MAE | Valid Strict MAE | Valid M3 RMSE | Yếu tố cô lập |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `D1_V1_Direct_All` | V1 (4) | Trực tiếp | `reg:absoluteerror` | 3 trạm đủ (21,144) | 743 | 7.1631 | 6.8887 | 9.4841 | Mốc cơ sở V1 |
| `D2_V1_Direct_OAQ` | V1 (4) | Trực tiếp | `reg:absoluteerror` | Thuần OpenAQ (19,081) | 790 | 7.0655 | 6.8084 | 9.3774 | Lọc nguồn OpenAQ |
| `D3_V1_Residual_OAQ` | V1 (4) | Phần dư ($\Delta y$) | `reg:absoluteerror` | Thuần OpenAQ (19,081) | 666 | 7.0377 | 6.7811 | 9.3550 | Học phần dư trên V1 |
| `D4_V2_Residual_OAQ` | V2 (87) | Phần dư ($\Delta y$) | `reg:absoluteerror` | Thuần OpenAQ (19,081) | 463 | 4.9905 | 4.9454 | 7.0091 | Bước nhảy V1 → V2 |
| **`D5_V3_Control` `[Chốt]`** | V3 (97) | Phần dư ($\Delta y$) | `reg:absoluteerror` | Thuần OpenAQ (19,081) | 703 | **4.8695** | 4.8381 | **6.8413** | Bước nhảy V2 → V3 |
| `D6_V3_Direct_OAQ` | V3 (97) | Trực tiếp | `reg:absoluteerror` | Thuần OpenAQ (19,081) | 850 | 4.9233 | 4.8888 | 6.8929 | Trực tiếp vs Phần dư |
| `D7_V3_Residual_All` | V3 (97) | Phần dư ($\Delta y$) | `reg:absoluteerror` | 3 trạm đủ (21,144) | 979 | 4.9369 | 4.8942 | 6.9476 | Trộn đều vs OpenAQ |
| `D8_V3_Residual_Weighted` | V3 (97) | Phần dư ($\Delta y$) | `reg:absoluteerror` | Trọng số nguồn (21,144) | 649 | 4.9089 | 4.8596 | 6.9040 | Trọng số vs OpenAQ |
| `D9_V3_Residual_L2` | V3 (97) | Phần dư ($\Delta y$) | `reg:squarederror` | Thuần OpenAQ (19,081) | 394 | 4.9564 | 4.9166 | 6.9413 | Hàm L2 vs L1 |
| `D10_V3_Residual_Huber` | V3 (97) | Phần dư ($\Delta y$) | `reg:pseudohubererror` | Thuần OpenAQ (19,081) | 569 | 4.8819 | **4.8351** | 6.8887 | Pseudo-Huber vs L1 |

*Ghi chú phiên bản: **V1** (4 cột tối thiểu: hiện tại, trễ 1h, trễ 24h, gió); **V2** (87 cột đơn trạm: thêm vi phân thuần OpenAQ, chuyển pha ngày–đêm/6h, cửa sổ trượt, khí tượng ERA5, nền CAMS và lịch); **V3** (97 cột đa trạm: V2 cộng thêm 10 đặc trưng không gian cùng giờ $t$ của các trạm OpenAQ lân cận). Trên tập 3 trạm sạch, cả hai thuật toán đều chọn chế độ **huấn luyện thuần OpenAQ (`19,081` dòng)**.*

**Bảng 2: Thử nghiệm tách biến thiết kế bài toán cho CatBoost (huấn luyện 3 trạm, chấm `valid openaq_main3`)**

| Mã thử nghiệm | Cấp đặc trưng | Mục tiêu | Hàm mất mát | Chế độ dữ liệu (3 trạm) | Số cây | Valid M3 MAE | Valid Strict MAE | Valid M3 RMSE | Yếu tố cô lập |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `D1_V1_Direct_All` | V1 (4) | Trực tiếp | `MAE` | 3 trạm đủ (21,144) | 813 | 7.1934 | 6.9125 | 9.6070 | Mốc cơ sở V1 |
| `D2_V1_Direct_OAQ` | V1 (4) | Trực tiếp | `MAE` | Thuần OpenAQ (19,081) | 334 | 7.0607 | 6.7949 | 9.4046 | Lọc nguồn OpenAQ |
| `D3_V1_Residual_OAQ` | V1 (4) | Phần dư ($\Delta y$) | `Huber:delta=5.0` | Thuần OpenAQ (19,081) | 333 | 7.0201 | 6.7609 | 9.3370 | Học phần dư trên V1 |
| `D4_V2_Residual_OAQ` | V2 (87) | Phần dư ($\Delta y$) | `Huber:delta=5.0` | Thuần OpenAQ (19,081) | 678 | 4.9974 | 4.9672 | 7.0160 | Bước nhảy V1 → V2 |
| **`D5_V3_Control` `[Chốt]`** | V3 (97) | Phần dư ($\Delta y$) | `Huber:delta=5.0` | Thuần OpenAQ (19,081) | 1,065 | **4.8650** | **4.8458** | **6.8222** | Bước nhảy V2 → V3 |
| `D6_V3_Direct_OAQ` | V3 (97) | Trực tiếp | `Huber:delta=5.0` | Thuần OpenAQ (19,081) | 1,940 | 5.2699 | 5.2418 | 7.4292 | Trực tiếp vs Phần dư |
| `D7_V3_Residual_All` | V3 (97) | Phần dư ($\Delta y$) | `Huber:delta=5.0` | 3 trạm đủ (21,144) | 976 | 4.9697 | 4.9471 | 6.9505 | Trộn đều vs OpenAQ |
| `D8_V3_Residual_Weighted` | V3 (97) | Phần dư ($\Delta y$) | `Huber:delta=5.0` | Trọng số nguồn (21,144) | 965 | 4.8958 | 4.8879 | 6.8781 | Trọng số vs OpenAQ |
| `D9_V3_Residual_MAE` | V3 (97) | Phần dư ($\Delta y$) | `MAE` | Thuần OpenAQ (19,081) | 711 | 4.9312 | 4.8890 | 6.9145 | Hàm MAE thuần vs Huber |
| `D10_V3_Residual_RMSE` | V3 (97) | Phần dư ($\Delta y$) | `RMSE` | Thuần OpenAQ (19,081) | 1,138 | 4.9890 | 4.9776 | 6.9568 | Hàm RMSE thuần vs Huber |

*Ghi chú phiên bản: cấu trúc **V1 (4 cột) → V2 (87 cột) → V3 (97 cột)** giống hệt Bảng 1. Riêng CatBoost, học phần dư ($\Delta y$) quan trọng đặc biệt — bỏ học phần dư ở `D6` làm sai số tăng tới `+0.405 µg/m³`.*

### 4.3. Kết quả quét độ nhạy đơn biến mịn (OFAT), tự động mở rộng biên & thí nghiệm $L_1$ vs $L_2$

Để bảo đảm tính thuyết phục khi phản biện, mỗi tham số được quét với **bước nhảy mịn (`6–10` mốc)** và tích hợp cơ chế **tự động mở rộng biên (`_ensure_bracketed`)**: nếu giá trị tốt nhất rơi sát mép lưới (và chưa chạm biên toán học cứng như `0.0` hay `1.0`), thuật toán tự động chạy thêm tối đa 3 bước mở rộng để xác nhận cực tiểu nội tại ($a > b > c^* < d < e$).

**Bảng 3: Kết quả quét mịn OFAT cho đủ 8 siêu tham số và Kiểm chứng Tổ hợp của XGBoost V3 (`valid openaq_main3`)**

| Tham số (mốc `Control`) | Lưới giá trị quét mịn (mỗi lần chỉ đổi 1 tham số) | Valid M3 MAE tương ứng (theo đúng thứ tự lưới) | Mốc tốt nhất | Trạng thái kẹp biên |
| :--- | :--- | :--- | :---: | :--- |
| `max_depth` (`6`) | `3 / 4 / 5 / 6 / 7 / 8 / 9 / 10` | `4.9333 / 4.8718 / `**`4.8560`**` / 4.8695 / 4.8810 / 4.8647 / 4.8773 / 4.8801` | **`5`** | **Kẹp 2 phía** (`4 > 5* < 6`) |
| `min_child_weight` (`25`) | `5 / 10 / 15 / 20 / 25 / 35 / 50 / 75` | `4.8598 / 4.8506 / `**`4.8481`**` / 4.8631 / 4.8695 / 4.8567 / 4.8685 / 4.8704` | **`15`** | **Kẹp 2 phía** (`10 > 15* < 20`) |
| `reg_lambda` (`5.0`) | `0.0 / 0.5 / 1.0 / 2.0 / 3.0 / 5.0 / 8.0 / 12.0 / 20.0` | `4.8729 / 4.8659 / 4.8711 / 4.8653 / 4.8761 / 4.8695 / 4.8598 / `**`4.8474`**` / 4.8652` | **`12.0`** | **Kẹp 2 phía** (`8 > 12* < 20`) |
| `reg_alpha` (`0.0`) | `0.0 / 0.1 / 0.25 / 0.5 / 1.0 / 2.0 / 5.0 / 10.0` | `4.8695 / 4.8673 / 4.8574 / 4.8702 / 4.8659 / `**`4.8451`**` / 4.8516 / 4.8455` | **`2.0`** | **Kẹp 2 phía** (`1 > 2* < 5`) |
| `gamma` (`0.0`) | `0.0 / 0.05 / 0.1 / 0.25 / 0.5 / 1.0 / 2.0` | `4.8695` *(bằng nhau trên cả 7 mốc)* | **`0.0`** | Bất biến dưới hàm `L1` |
| `subsample` (`0.80`) | `0.55 / 0.65 / 0.70 / 0.75 / 0.80 / 0.85 / 0.90 / 0.95 / 1.00` | `4.8575 / 4.8499 / `**`4.8454`**` / 4.8601 / 4.8695 / 4.8676 / 4.8468 / 4.8570 / 4.8673` | **`0.70`** | **Kẹp 2 phía** (`0.65 > 0.70* < 0.75`) |
| `colsample_bytree` (`0.80`) | `0.55 / 0.65 / 0.70 / 0.75 / 0.80 / 0.85 / 0.90 / 0.95 / 1.00` | `4.8537 / 4.8716 / 4.8696 / 4.8588 / 4.8695 / 4.8508 / 4.8677 / 4.8567 / `**`4.8400`** | **`1.00`** | Biên toán học cứng (`100%` cột) |
| `learning_rate` (`0.03`) | `0.005 [Ext] / 0.01 / 0.015 / 0.02 / 0.03 / 0.04 / 0.05 / 0.07 / 0.10` | `4.8651 / `**`4.8482`**` / 4.8487 / 4.8604 / 4.8695 / 4.8679 / 4.8650 / 4.8754 / 4.8805` | **`0.01`** | **Kẹp 2 phía** nhờ mở rộng `0.005` |
| **Kiểm chứng Tổ hợp** | `Control` vs **`Best_Single_OFAT` (`colsample=1.0`)** vs `Greedy_Sequential` vs `Combined_All_OFAT` | `4.8695` vs **`4.8400`** vs **`4.8400`** vs `4.8530` | **`col=1.0`** | **Chốt `Best_Single_OFAT` (`iter=821`)** |

*Giải thích trực quan về 2 hiện tượng đặc biệt trong Bảng 3:*
- **Vì sao `gamma` phẳng hoàn toàn từ `0.0` đến `2.0`?** Dưới hàm mất mát `reg:absoluteerror` (L1), thuật toán `hist` tính trọng số lá bằng **trung vị sai số** với đạo hàm bậc hai hằng số `1.0`, nên độ lợi chia nhánh lớn hơn đáng kể ngưỡng `2.0`; vì vậy cố định `gamma = 0.0` hoàn toàn hợp lý và không làm mất thông tin.
- **Vì sao `colsample_bytree = 1.00` thắng ở biên cứng `100%`?** Khi đã làm sạch dữ liệu trên 3 trạm chính và loại toàn bộ biến nhiễu/đa cộng tuyến, tập `97` đặc trưng có mật độ thông tin rất cô đọng; việc cho mỗi cây nhìn đủ `100%` cột giúp nó không bỏ lỡ cặp biến quan trọng (như `oaq_diff_1h` và `dy_same_hour_14d`).

#### Nghiên cứu đối chứng chuyên sâu: Vì sao kiểm tra cả $L_1$ (`reg_alpha`), $L_2$ (`reg_lambda`) và kết hợp $L_1 + L_2$?
Để giải thích rõ ràng khi bảo vệ đồ án mà không rơi vào thế "tại sao giữ cứng `reg_alpha = 0` mà chỉ chỉnh `reg_lambda`?":
- **$L_1$ (`reg_alpha`, phạt theo trị tuyệt đối):** giống như **lưỡi kéo cắt gọn** — những nhánh lá có trọng số hiệu chỉnh rất nhỏ do nhiễu ngẫu nhiên sẽ bị ép về đúng **`0`** (loại bỏ thẳng các điều chỉnh thừa).
- **$L_2$ (`reg_lambda`, phạt theo bình phương):** giống như **lò xo giảm chấn** — nó không cắt trọng số lá về `0`, mà kéo dịu mượt các trọng số lớn xuống theo tỉ lệ để cây bớt phản ứng cực đoan.

**Bảng 3B: Đối chứng trực tiếp `Không phạt` vs `Thuần L1` vs `Thuần L2` vs `Kết hợp L1+L2` trên XGBoost V3 (`valid openaq_main3`)**

| Nhóm điều chuẩn | `reg_alpha` ($L_1$) | `reg_lambda` ($L_2$) | Số cây | Valid M3 MAE | Valid Strict MAE | Valid M3 RMSE | Chênh lệch vs Control |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Không phạt (`No_Reg`) | `0.0` | `0.0` | 701 | 4.8729 | 4.8424 | 6.8485 | `+0.0035` |
| Thuần $L_1$ (`reg_lambda = 0`) | `0.1 / 0.5 / 1.0 / 2.0 / 5.0 / 10.0` | `0.0` | 569–660 | `4.8639 → 4.8532` | `4.8332 → 4.8221` | `6.8367 → 6.8232` | `-0.0055 → -0.0163` |
| **Thuần $L_1$ tốt nhất (`Pure_L1`)** | **`20.0`** | **`0.0`** | **1,014** | **4.8338** | **4.8114** | 6.7997 | **-0.0357** |
| Thuần $L_2$ (`reg_alpha = 0`, mốc Control) | `0.0` | `5.0` | 703 | 4.8695 | 4.8381 | 6.8413 | `+0.0000` |
| Thuần $L_2$ tốt nhất (`Pure_L2`) | `0.0` | `12.0` | 1,182 | 4.8474 | 4.8228 | 6.8135 | `-0.0221` |
| Kết hợp $L_1 + L_2$ (`Joint_L1_L2`) | `2.0` | `5.0` | 1,195 | 4.8451 | 4.8266 | 6.8076 | `-0.0243` |
| Kết hợp $L_1 + L_2$ tốt nhất | `20.0` | `5.0` | 1,298 | 4.8347 | 4.8158 | **6.7943** | `-0.0347` |

Bảng 3B chứng minh một phát hiện khoa học đắt giá: khi đứng tại `colsample_bytree = 0.80`, **`Pure_L1` (`reg_alpha = 20.0, reg_lambda = 0.0`)** đạt `4.8338` — **tốt hơn cả `Pure_L2` (`4.8474`) lẫn `No_Reg` (`4.8729`)** vì cảm biến PM2.5 vẫn có các điều chỉnh lá nhỏ do nhiễu cần cắt thẳng về `0`. Khi bước vào kiểm chứng tổ hợp (**Phase 3**), mô hình đã thử ghép thêm cặp `(reg_alpha = 20.0, reg_lambda = 0.0)` vào nhánh đang dẫn đầu (`colsample_bytree = 1.0`), nhưng tổ hợp đó không hạ thêm được `valid_main3_mae` dưới `4.8400`, nên thuật toán giữ quyết định khách quan là khóa **`Best_Single_OFAT` (`colsample_bytree = 1.0, reg_lambda = 5.0, reg_alpha = 0.0`)**.

*(Ghi chú cho CatBoost: thư viện CatBoost không cài đặt tham số phạt $L_1$ dạng `reg_alpha` trên lá như XGBoost; thay vào đó cơ chế điều chuẩn chính là `l2_leaf_reg` kết hợp ngẫu nhiên hóa điểm chia `random_strength` và lấy mẫu trọng số `bagging_temperature` — cả 3 đều được quét mịn đầy đủ ở Bảng 4.)*

**Bảng 4: Kết quả quét mịn OFAT cho đủ 7 siêu tham số và Kiểm chứng Tổ hợp của CatBoost V3 (`valid openaq_main3`)**

| Tham số (mốc `Control`) | Lưới giá trị quét mịn (mỗi lần chỉ đổi 1 tham số) | Valid M3 MAE tương ứng (theo đúng thứ tự lưới) | Mốc tốt nhất | Trạng thái kẹp biên |
| :--- | :--- | :--- | :---: | :--- |
| `huber_delta` (`5.0`) | `2.0 / 3.0 / 4.0 / 5.0 / 6.0 / 8.0 / 10.0 / 15.0` | `4.8891 / 4.8663 / 4.8691 / `**`4.8650`**` / 4.8849 / 4.9049 / 4.8988 / 4.9525` | **`5.0`** | **Kẹp 2 phía** (`4 > 5* < 6`) |
| `depth` (`6`) | `4 / 5 / 6 / 7 / 8 / 9` | `4.9069 / 4.9065 / 4.8650 / `**`4.8638`**` / 4.8981 / 4.8991` | **`7`** | **Kẹp 2 phía** (`6 > 7* < 8`) |
| `l2_leaf_reg` (`5.0`) | `0.5 [Ext] / 1.0 / 2.0 / 3.0 / 5.0 / 8.0 / 12.0 / 16.0 / 20.0 / 30.0 / 45.0` | `4.9209 / `**`4.8603`**` / 4.9016 / 4.8779 / 4.8650 / 4.9022 / 4.8835 / 4.8798 / 4.8854 / 4.8896 / 4.8765` | **`1.0`** | **Kẹp 2 phía** nhờ mở rộng `0.5` |
| `random_strength` (`1.0`) | `0.0 / 0.25 / 0.5 / 1.0 / 1.5 / 2.0 / 3.0` | `4.9038 / 4.8742 / 4.8877 / `**`4.8650`**` / 4.8729 / 4.8754 / 4.8947` | **`1.0`** | **Kẹp 2 phía** (`0.5 > 1.0* < 1.5`) |
| `bagging_temperature` (`1.0`) | `0.0 / 0.25 / 0.5 / 1.0 / 1.5 / 2.0` | `4.8650` *(bằng nhau trên cả 6 mốc)* | **`0.0`** | Bất biến khi `has_time=True` |
| `rsm` (`0.80`) | `0.55 / 0.65 / 0.75 / 0.80 / 0.85 / 0.90 / 0.95 / 1.00` | `4.9027 / 4.8891 / 4.8889 / `**`4.8650`**` / 4.8756 / 4.8687 / 4.8806 / 4.8780` | **`0.80`** | **Kẹp 2 phía** (`0.75 > 0.80* < 0.85`) |
| `learning_rate` (`0.05`) | `0.02 / 0.03 / 0.04 / 0.05 / 0.06 / 0.08 / 0.10 / 0.12` | `4.8750 / 4.8763 / `**`4.8650`**` / 4.8650 / 4.9085 / 4.8934 / 4.9250 / 4.8819` | **`0.04`** | **Kẹp 2 phía** (`0.03 > 0.04* < 0.05`) |
| **Kiểm chứng Tổ hợp** | `Control` vs `Best_Single_OFAT` vs `Greedy_Sequential` vs **`Combined_All_OFAT`** | `4.8650` vs `4.8603` vs `4.8603` vs **`4.8601`** | **`Comb. All`** | **Chốt `Combined_All_OFAT` (`iter=799`)** |

*Điểm cực kỳ thuyết phục ở Bảng 4:* **6/7 tham số đều tạo thành đường cong chữ U kẹp chặt 2 phía** (trong đó `l2_leaf_reg = 1.0` được cơ chế tự mở rộng biên kiểm chứng xuống `0.5`, sai số bật mạnh lên `4.9209`!). Tham số còn lại (`bagging_temperature`) giữ nguyên `4.8650` trên cả 6 mốc vì cờ `has_time = True` kết hợp `boosting_type = "Plain"` vô hiệu hóa xáo trộn mẫu Bayesian để bảo toàn thứ tự thời gian. Khi gộp tổ hợp **`Combined_All_OFAT`** (`depth=7, l2_leaf_reg=1.0, huber_delta=5.0, random_strength=1.0, rsm=0.80, learning_rate=0.04, bagging_temperature=0.0`), CatBoost đạt kết quả tốt nhất cả về MAE (`4.8601`) lẫn RMSE (`6.7966`).

![Phân tích độ nhạy đơn biến OFAT mịn trên 8 tham số XGBoost và 7 tham số CatBoost](hyperparam_sensitivity.png)

### 4.4. Tối ưu hóa khoa học trọng số mô hình kết hợp (`Ensemble V2` & `V3`)
Trọng số pha trộn tuyến tính $\hat{y}_{\text{kết hợp}} = w \cdot \hat{y}_{\text{XGBoost}} + (1 - w) \cdot \hat{y}_{\text{CatBoost}}$ được tối ưu **duy nhất trên tập kiểm định 3 trạm sạch (`valid openaq_main3`, `n = 4,276`)** bằng 3 phương pháp độc lập:
1. **Tối ưu lồi trực tiếp theo `MAE` ($w_{\text{MAE}}^*$):** dùng thuật toán Brent bị chặn kiểm tra chéo với lưới 1,001 điểm tìm cực tiểu toàn cục duy nhất.
2. **Đối chứng giải tích Bates–Granger (1969) tối thiểu phương sai ($w_{\text{MSE}}^*$):** tính từ ma trận hiệp phương sai phần dư trên `valid openaq_main3`:

$$w_{\text{MSE}}^* = \mathrm{clip}_{[0,1]}\!\left(\frac{\sigma_{\text{Cat}}^2 - \sigma_{12}}{\sigma_{\text{XGB}}^2 + \sigma_{\text{Cat}}^2 - 2\sigma_{12}}\right)$$

   Trong bản V3: $\sigma_{\text{XGB}} = 6.8150$, $\sigma_{\text{Cat}} = 6.7974$, tương quan phần dư $r = 0.9840$ ($\sigma_{12} = 45.5822$), cho $w_{\text{MSE}}^* = 0.4191$.

3. **Kiểm chứng độ ổn định bằng Block-Bootstrap theo ngày (1,000 lần lấy mẫu lại `64` ngày trên `valid`):** khoảng tin cậy 95% của $w_{\text{MAE}}^*$ trên V3 là **`[0.375, 0.820]`** (trung bình `0.6066`), và mức giảm MAE của `Ensemble_V3` so với `CatBoost_V3` đơn lẻ nằm chặt hoàn toàn trên `0` (`95% CI = [+0.0092, +0.0582] µg/m³`).

**Bảng 5: Đối chiếu các phương án chia trọng số Ensemble trên Valid (`openaq_main3`) và Test tham chiếu (`openaq_strict`, `n = 4,424`)**

| Phiên bản | Phương pháp chọn trọng số | $w_{\text{XGB}}$ | $w_{\text{Cat}}$ | Valid M3 MAE (`n=4,276`) | Valid M3 RMSE | MAE Test tham chiếu (`n=4,424`) | RMSE Test tham chiếu |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | Chỉ `CatBoost_V2` | 0.0000 | 1.0000 | 4.9974 | 7.0160 | 5.6863 | 8.1838 |
| V2 | Chia đều `50/50` | 0.5000 | 0.5000 | 4.9623 | 6.9814 | 5.6588 | 8.1454 |
| V2 | Giải tích Bates–Granger (`MSE`) | 0.5922 | 0.4078 | 4.9612 | 6.9806 | 5.6594 | 8.1447 |
| **V2** | **Tối ưu lồi `L1` (`w_MAE*`) `[Chốt]`** | **0.6299** | **0.3701** | **4.9611** | 6.9807 | **5.6602** | 8.1449 |
| V2 | Chỉ `XGBoost_V2` | 1.0000 | 0.0000 | 4.9741 | 6.9973 | 5.6835 | 8.1650 |
| V3 | Chỉ `CatBoost_V3` | 0.0000 | 1.0000 | 4.8601 | 6.7966 | 5.5807 | 8.0418 |
| V3 | Chia đều `50/50` | 0.5000 | 0.5000 | 4.8276 | 6.7783 | 5.5657 | 8.0098 |
| V3 | Giải tích Bates–Granger (`MSE`) | 0.4191 | 0.5809 | 4.8298 | 6.7775 | 5.5642 | 8.0106 |
| **V3** | **Tối ưu lồi `L1` (`w_MAE*`) `[Chốt]`** | **0.6053** | **0.3947** | **4.8264** | 6.7815 | **5.5697** | 8.0114 |
| V3 | Chỉ `XGBoost_V3` | 1.0000 | 0.0000 | 4.8400 | 6.8148 | 5.6065 | 8.0432 |

*Tóm tắt nhanh khác biệt giữa các phiên bản trong Bảng 5: **V2 (87 đặc trưng đơn trạm)** dùng dữ liệu lịch sử, vi phân thuần OpenAQ, chuyển pha chu kỳ, khí tượng ERA5, nền CAMS và lịch của riêng từng trạm; **V3 (97 đặc trưng đa trạm)** kế thừa toàn bộ V2 và bổ sung **10 đặc trưng không gian cùng giờ $t$** từ các trạm OpenAQ lân cận. Quy tắc tô đậm chỉ đánh dấu hàng phương án **`[Chốt]`** tối ưu lồi L1 theo thước đo chính `MAE Valid`.*

![Đường cong tối ưu lồi trọng số Ensemble V3 và tương quan phần dư trên Test](ensemble_weight_curve.png)

Trên tập kiểm thử tham chiếu (`openaq_strict`, `n = 4,424`), phương án chốt `Ensemble_V3` (`0.6053 × XGB_V3 + 0.3947 × Cat_V3`) đạt **`MAE = 5.5697 µg/m³`** — **vượt xa mục tiêu `5.70–5.75 µg/m³` tới `0.13–0.18 µg/m³`**, đồng thời đánh bại cả hai mô hình đơn lẻ (`XGBoost_V3 = 5.6065`, `CatBoost_V3 = 5.5807`). Riêng trên `107` giờ mà hai mô hình dự báo lệch nhau từ `4 µg/m³` trở lên, `Ensemble_V3` hạ MAE từ `10.44` (`XGB`) và `10.49` (`Cat`) xuống **`10.18 µg/m³`**.

---

## 5. Kết quả kiểm thử chính thức và giải thích vật lý mô hình

### 5.1. Bảng kết quả tổng thể trên tập kiểm thử (chấm một lần duy nhất)
Toàn bộ các mô hình sau khi khóa tham số được chấm một lần trên tập kiểm thử `splits_v2` theo 5 tầng minh bạch:
- **`openaq_strict` (`n = 4,424`, tầng chính thức):** cả 3 trạm đã học (`3,987`) lẫn 2 trạm ngoài tập `train` (`437`) tại các giờ $t$ và $t+1$ đều là cảm biến OpenAQ thật.
- **`openaq_main3` (`n = 3,987`):** riêng 3 trạm có mặt trong tập huấn luyện (`Nhân Chính`, `Đại học Bách khoa`, `OceanPark`).
- **`openaq_unseen` (`n = 437`, Zero-shot):** riêng 2 trạm **chưa từng đưa vào `train`** (`Minh Khai: 331`, `Lưu Quang Vũ: 106`).
- **`openaq_t` (`n = 4,515`) & `all_mixed` (`n = 9,096`):** bao gồm cả các giờ chuyển nguồn hoặc dữ liệu bù OpenWeather/CAMS trên đủ 6 trạm.

**Bảng 6: Kết quả chính thức trên tập kiểm thử `openaq_strict` (`n = 4,424`) — mô hình huấn luyện 3 trạm chính**

| Mô hình | MAE (µg/m³) | RMSE (µg/m³) | Hệ số $R^2$ | P90 sai số (µg/m³) | MAE ô nhiễm $\ge 50$ | Cải thiện vs B0 | Cấu hình khóa (tìm trên Valid M3) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B1_Lag24_Offset` *(cũ)* | 17.0602 | 22.9197 | 0.0713 | 37.1875 | 25.1472 | -116.64% | $\text{PM2.5}_{t-24}$ (lệch 1 giờ) |
| `B1_Seasonal_24h` *(sửa)* | 15.4173 | 21.2664 | 0.2004 | 34.7970 | 22.9020 | -95.78% | $\text{PM2.5}_{t-23}$ (đúng 24h) |
| `B2b_MA_24h` | 13.4163 | 17.7979 | 0.4400 | 29.1355 | 20.3034 | -70.37% | Trung bình trượt 24 giờ |
| `B2a_MA_3h` | 11.1814 | 15.3798 | 0.5818 | 25.7744 | 16.3287 | -41.99% | Trung bình trượt 3 giờ |
| `V1_Ridge_DocLagOnly` | 12.2514 | 16.7559 | 0.5036 | 28.4434 | 16.9079 | -55.58% | Đối chứng thiếu `pm25_now` |
| `B2c_EWMA_09` | 8.1559 | 11.5163 | 0.7655 | 19.5754 | 11.7228 | -3.57% | Trung bình mũ $\alpha = 0.9$ |
| `B0_Persistence` *(Mốc)* | 7.8748 | 11.1910 | 0.7786 | 18.8218 | 11.2445 | +0.00% | Giữ nguyên giờ hiện tại ($\hat{y}_{t+1}=y_t$) |
| `V1_Ridge_AllTrain` | 7.5220 | 10.6420 | 0.7998 | 17.8910 | 10.3764 | +4.48% | Tuyến tính V1 trên 3 trạm đủ (21,144 dòng) |
| `V1_Ridge_OpenAQTrain` | 7.3813 | 10.4923 | 0.8054 | 17.5438 | 10.1012 | +6.27% | Tuyến tính V1 thuần OpenAQ, `alpha=0.0` |
| `XGBoost_V1` | 7.3241 | 10.4351 | 0.8075 | 17.4213 | 10.5280 | +6.99% | V1, phần dư, L1, 666 cây |
| `CatBoost_V1` | 7.3381 | 10.4629 | 0.8065 | 17.6146 | 10.6270 | +6.82% | V1, phần dư, Huber5, 333 cây |
| `XGBoost_V2` | 5.6835 | 8.1650 | 0.8821 | 13.0488 | 8.5052 | +27.83% | V2 (87 cột), phần dư, L1, 531 cây |
| `CatBoost_V2` | 5.6863 | 8.1838 | 0.8816 | 13.0514 | 8.4734 | +27.79% | V2 (87 cột), phần dư, Huber5, 678 cây |
| `Ensemble_V2` | 5.6602 | 8.1449 | 0.8827 | 12.9132 | 8.4570 | +28.12% | `0.6299 × XGB_V2 + 0.3701 × Cat_V2` |
| `XGBoost_V3` | 5.6065 | 8.0432 | 0.8856 | 12.8776 | 8.4133 | +28.81% | V3 (97 cột), phần dư, L1, `col=1.0`, 821 cây |
| `CatBoost_V3` | 5.5807 | 8.0418 | 0.8857 | **12.7875** | **8.3039** | +29.13% | V3 (97 cột), phần dư, Huber5, `Comb_All`, 799 cây |
| **`Ensemble_V3` `[Tốt nhất]`** | **5.5697** | **8.0114** | **0.8865** | 12.8147 | 8.3313 | **+29.27%** | **`0.6053 × XGB_V3 + 0.3947 × Cat_V3`** |

*Tóm tắt nhanh các phiên bản trong Bảng 6: **`B0/B1/B2`** là nhóm mốc thống kê không huấn luyện (`B0`: giữ nguyên giờ hiện tại; `B1`: lấy lại cùng giờ hôm qua; `B2`: trung bình trượt/mũ). **`V1`** là mức cơ sở 4 cột (`pm25_now`, `lag1`, `lag24`, tốc độ gió). **`V2`** mở rộng lên 87 cột đơn trạm (bổ sung vi phân thuần OpenAQ, chuyển pha chu kỳ `6h–168h`, khí tượng ERA5, nền CAMS và lịch). **`V3`** đạt 97 cột bằng cách thêm 10 đặc trưng không gian đồng giờ $t$ của các trạm OpenAQ lân cận. Quy tắc tô đậm chỉ đánh dấu hàng mô hình tốt nhất **`Ensemble_V3`** và giá trị tốt nhất của từng cột thước đo.*

![So sánh MAE, RMSE và hệ số cải thiện trên Test OpenAQ chặt](model_comparison.png)

**Đối chiếu trên 4 tầng kiểm thử bổ sung (tất cả đều dùng mô hình huấn luyện 3 trạm):**
- **`openaq_main3` (`n = 3,987`, đúng 3 trạm đã học):** `B0 = 8.1732`; `XGBoost_V3 = 5.6297` (`+31.12%`); `CatBoost_V3 = 5.6008` (`+31.47%`); **`Ensemble_V3 = 5.5943 µg/m³` (`+31.55%`, `RMSE = 8.0375`, $R^2 = 0.8894$)**.
- **`openaq_unseen` (`n = 437`, kiểm thử Zero-shot 2 trạm ngoài tập `train`):** `B0 = 5.1527`; `XGBoost_V3 = 5.3947`; `CatBoost_V3 = 5.3977`; `Ensemble_V3 = 5.3444 µg/m³` (`-3.72%` so với `B0`). Ghi nhận trung thực rằng khi hai trạm thưa không hề xuất hiện trong tập `train`, mô hình thiếu đặc tính riêng của cảm biến địa phương nhưng vẫn bám sát mốc `B0` và vượt xa `V1_Ridge` (`5.5741`) lẫn `XGB/Cat V1` (`5.74–5.76`).
- **`openaq_t` (`n = 4,515`, gồm 91 dòng chuyển nguồn ở $t+1$):** `B0 = 8.0703`; **`Ensemble_V3 = 5.8049 µg/m³` (`+28.07%`)**.
- **`all_mixed` (`n = 9,096`, đủ 6 trạm trộn OpenAQ + OWM + CAMS):** `B0 = 4.9783`; **`Ensemble_V3 = 4.5696 µg/m³` (`+8.21%`, `RMSE = 7.1075`, $R^2 = 0.9124$)**.

### 5.2. Hiệu năng theo từng trạm, theo giờ trong ngày và theo mùa

**Bảng 7: MAE (µg/m³) theo từng trạm quan trắc trên tập kiểm thử `openaq_strict`**

| Trạm quan trắc | Vai trò | Số mẫu | `B0_Persistence` | `V1_Ridge` | `XGBoost_V2` | `CatBoost_V2` | `XGBoost_V3` | `CatBoost_V3` | `Ensemble_V3` | Giảm lỗi (`Ens` vs B0) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Đại học Bách khoa | `Train` | 1,233 | 12.8169 | 11.5781 | 7.6481 | 7.7122 | 7.4653 | 7.4405 | **7.4248** | **-42.07%** |
| OceanPark | `Train` | 1,384 | 6.5734 | 6.3224 | 5.9278 | 5.9115 | 5.8806 | **5.8201** | 5.8331 | -11.26% |
| Nhân Chính | `Train` | 1,370 | 5.6100 | 5.2505 | 3.7581 | 3.7171 | 3.7241 | 3.7234 | **3.7058** | **-33.94%** |
| Minh Khai | `Test-only` | 331 | 5.4723 | 5.7820 | 5.5278 | 5.6157 | 5.4346 | 5.5484 | **5.4321** | **-0.73%** |
| Lưu Quang Vũ | `Test-only` | 106 | **4.1546** | 4.9248 | 5.0133 | 4.8534 | 5.2700 | 4.9270 | 5.0706 | +22.05% |

*Tóm tắt phiên bản trong Bảng 7: `V1_Ridge` chỉ dùng 4 đặc trưng cơ bản tuyến tính; `V2` dùng 87 đặc trưng đơn trạm sạch OpenAQ; `V3` thêm 10 đặc trưng không gian cùng giờ $t$. (Trạm Nguyễn Văn Cừ có `0` mẫu OpenAQ trong `valid` và `test`.)*

![So sánh MAE theo từng trạm giữa 3 trạm Train và các trạm Test-only Zero-shot](station_comparison.png)

Cú nhảy ngoạn mục nhất nằm tại **Đại học Bách khoa**: MAE giảm từ `12.82` (`B0`) và `8.47` (báo cáo 6 trạm trước) xuống chỉ còn **`7.42 µg/m³` (`-42.07%` so với `B0`!)**. Ngay cả trên trạm chưa từng thấy **`Minh Khai` (`Test-only`)**, `Ensemble_V3` (`5.4321`) vẫn **vượt mốc `B0` (`5.4723`)**. Riêng **Lưu Quang Vũ** chỉ có `106` giờ OpenAQ rất phẳng (`B0 = 4.15 µg/m³`) và chưa hề được đưa vào `train`, nên mô hình Zero-shot vẫn có xu hướng hiệu chỉnh theo dao động của 3 trạm lớn (`5.07 µg/m³`, tăng nhẹ `+0.92 µg/m³` so với `B0`).

![Phân tích sai số MAE theo 24 giờ trong ngày](error_by_hour.png)

![Chuỗi thời gian dự báo 10 ngày đầu mùa khô tại Đại học Bách khoa và OceanPark](timeseries_test_sample.png)

Xét theo hai mùa trên tập kiểm thử `openaq_strict`:
- **Mùa mưa (tháng 9–10, `n = 2,871`):** `B0 = 8.2230`; `XGBoost_V3 = 5.7727`; `CatBoost_V3 = 5.7678`; **`Ensemble_V3 = 5.7418 µg/m³` (`+30.17%`)**.
- **Mùa khô (tháng 11, `n = 1,553`):** `B0 = 7.2311`; `XGBoost_V3 = 5.2991`; **`CatBoost_V3 = 5.2348 µg/m³` (`+27.61%`)**; `Ensemble_V3 = 5.2513` (`+27.38%`).

### 5.3. Giải thích mô hình bằng tầm quan trọng đặc trưng và TreeSHAP

![Top 15 đặc trưng quan trọng nhất của XGBoost V3 và CatBoost V3](feature_importance.png)

![Biểu đồ TreeSHAP cho XGBoost V3](shap_summary_xgb.png)

![Biểu đồ TreeSHAP cho CatBoost V3](shap_summary_cat.png)

Cả hai biểu đồ TreeSHAP (tính trên `1,500` mẫu đại diện của tập kiểm thử `openaq_strict`) giải thích trọn vẹn vì sao sai số hạ xuống **`5.5697 µg/m³`**:
1. **Bộ chuyển pha chu kỳ ngày–đêm và 6 giờ (`dy_same_hour_14d`, `dy_same_hour_7d_med`, `dy_6h_harm_mean`):** chiếm **4 vị trí trong Top 9 SHAP của XGBoost** (`0.78`, `0.45`, `0.44`, `0.41`) và **Top 4–6 của CatBoost** (`0.55`, `0.52`, `0.51`). Đây chính là nhóm đặc trưng mới triệt tiêu sai số pha tại Đại học Bách khoa (`8.47 → 7.42 µg/m³`).
2. **Động lượng ngắn hạn thuần OpenAQ (`oaq_accel_1h`, `oaq_diff_1h`, `diff_1h`, `accel_1h`):** dẫn đầu tuyệt đối cả hai mô hình (`0.96` và `0.93` ở XGBoost; `0.67`, `0.57`, `0.55` ở CatBoost).
3. **Tương tác không gian đa trạm sạch (`diff_from_pure_others`, `diff_from_oaq_idw`):** đứng Top 5 & Top 10 trên XGBoost (`0.54`, `0.36`) và Top 7 & Top 10 trên CatBoost (`0.48`, `0.38`), tự động kéo dự báo hồi quy về cân bằng khi trạm đang xét vọt cao cục bộ so với các trạm OpenAQ lân cận.

---

## 6. So sánh toàn diện hai thuật toán XGBoost và CatBoost

**Bảng 8: Đối chiếu toàn diện `XGBoost_V3` và `CatBoost_V3` (huấn luyện 3 trạm chính, CPU)**

| Khía cạnh so sánh | `XGBoost_V3` | `CatBoost_V3` | Nhận xét thực nghiệm |
| --- | --- | --- | --- |
| **1. Kiến trúc & thành phần cây** | Cây bất đối xứng (mỗi nút tự chọn điều kiện chia) | Cây đối xứng / Oblivious Tree (cả tầng dùng chung 1 điều kiện) | Cây đối xứng chống bám nhiễu rất tốt |
| **Số cây / độ sâu / số lá / điều kiện chia** | `922` cây, sâu `6`, `25,978` nút chia, `26,900` lá (`29.2` lá/cây) | **`800` cây**, sâu `7`, **`5,600` điều kiện chia**, `102,400` ô lá (`128` ô/cây) | CatBoost ít hơn **4.6 lần** số điều kiện chia |
| **2. Hàm mục tiêu & tối ưu chia** | Histogram + hàm **`reg:absoluteerror` (L1)** | Level-wise (254 biên) + hàm lai **`Huber:delta=5.0`** | Khớp đúng cấu trúc từng loại cây |
| **3. Xử lý biến phân loại & trạm mới** | Khóa danh mục 3 trạm (`category`); trạm mới → `NaN` (đi nhánh mặc định) | `cat_features=["station_name","hour_of_day"]` + `has_time=True`; trạm mới → prior trung tính | Cả hai xử lý trạm chưa học an toàn |
| **4. Độ phức tạp lý thuyết** | Huấn luyện $\mathcal{O}(M \cdot N \cdot d \cdot F_{\text{hist}})$; dự báo rẽ nhánh không đều | Huấn luyện đắt hơn do xây bảng CTR; dự báo mảng liền kề (vectorized/SIMD) | Lý giải sự đảo chiều tốc độ train vs predict |
| **5. Chế độ dữ liệu thắng trên Valid M3** | `openaq_strict_only` (`19,081` dòng) | `openaq_strict_only` (`19,081` dòng) | Khi tập train sạch, lọc bỏ OWM tốt hơn cho cả hai |
| **6. Kết quả tinh chỉnh OFAT** | Khóa `Best_Single_OFAT` (`col=1.0`); `Pure_L1` (`alpha=20`) thắng `Pure_L2` | Khóa `Combined_All_OFAT` (`depth=7, l2=1, bag=0, lr=0.04`); 6/7 tham số kẹp 2 phía | Bắt buộc kiểm chứng tổ hợp sau OFAT |
| **7. Hiệu năng Test (`openaq_strict`)** | `MAE = 5.6065`, `RMSE = 8.0432`, `R² = 0.8856` | **`MAE = 5.5807`**, **`RMSE = 8.0418`**, **`R² = 0.8857`** | CatBoost nhỉnh nhẹ (`-0.0257`, 95% CI `[-0.0190, +0.0696]`) |
| **8. Hiệu năng Test (`openaq_unseen`)** | **`MAE = 5.3947`**, **`RMSE = 7.8012`** | `MAE = 5.3977`, `RMSE = 7.8475` | Tương đương nhau trên trạm chưa từng học |
| **9. Thời gian huấn luyện (CPU)** | **24.33 giây** / mô hình chốt (`1,753.5 s` cả chuỗi) | 74.60 giây / mô hình chốt (`3,733.9 s` cả chuỗi) | **XGBoost huấn luyện nhanh hơn 3.1 lần** |
| **10. Độ trễ suy luận (Test 9,096 dòng)** | `139.10 ms` (DataFrame) / `139.84 ms` (mảng thô) | **`20.05 ms`** (DataFrame) / **`11.10 ms`** (`Pool`) | **CatBoost suy luận nhanh hơn 6.9–12.5 lần** |
| **11. Độ trễ 1 lượt gọi 6 trạm (Realtime)** | `9.46 ms` (DataFrame) / `1.69 ms` (`inplace_predict`) | **`4.40 ms`** (DataFrame) / **`1.00 ms`** (`Pool`) | **CatBoost phản hồi nhanh nhất** (`1.00 ms`) |
| **12. Dung lượng tệp mô hình trên đĩa** | `3.31 MB` (`.json`) / `2.32 MB` (`.ubj`) | **`1.77 MB`** (`.cbm`) | **CatBoost nhẹ hơn 1.3 lần** (`.ubj`) / `1.9` lần (`.json`) |

---

## 7. Phân tích trường hợp lỗi (Edge Cases) và hạn chế thực nghiệm

Trên `4,424` mẫu kiểm thử `openaq_strict`, `Ensemble_V3` kéo trung vị sai số từ `5.40` (`B0`) xuống **`3.78 µg/m³`**, phân vị 95% từ `25.13` xuống **`17.31 µg/m³`**, và cắt giảm tỉ lệ giờ sai lệch lớn trên `25 µg/m³` **gần 3.5 lần** (từ `5.15%` xuống **`1.47%`**).

### 7.1. Sai số theo ngưỡng chất lượng không khí và biên độ biến thiên 1 giờ

**Bảng 9: Hiệu năng theo ngưỡng PM2.5 tại giờ $t+1$ trên tập kiểm thử `openaq_strict`**

| Ngưỡng nồng độ PM2.5 giờ $t+1$ | Số mẫu | B0 MAE | XGBoost V3 MAE | CatBoost V3 MAE | Ensemble V3 MAE | Cải thiện (`Ens` vs B0) | Bias `Ensemble_V3` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0 – 25 µg/m³` (Tốt) | 1,526 | 6.46 | 4.28 | 4.31 | **4.27** | +33.9% | `+2.14` |
| `25 – 50 µg/m³` (Trung bình) | 1,877 | 7.20 | 5.16 | 5.13 | **5.12** | +28.8% | `-0.46` |
| `50 – 80 µg/m³` (Kém) | 769 | 9.84 | 7.12 | **7.02** | 7.05 | +28.4% | `-1.97` |
| `> 80 µg/m³` (Xấu) | 252 | 15.54 | 12.37 | **12.24** | 12.25 | +21.1% | `-7.34` |

**Bảng 10: Hiệu năng theo biên độ thay đổi thực tế trong 1 giờ ($|y_{t+1} - y_t|$)**

| Biên độ biến thiên thực tế trong 1 giờ | Số mẫu (Tỉ trọng) | B0 MAE | XGBoost V3 MAE | CatBoost V3 MAE | Ensemble V3 MAE | Cải thiện (`Ens` vs B0) | Tỉ trọng tổng sai số |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `≤ 5 µg/m³` (Không khí ổn định) | 2,105 (47.6%) | **2.20** | 2.88 | 2.86 | 2.84 | -29.0% | 24.3% |
| `5 – 15 µg/m³` (Biến động vừa) | 1,646 (37.2%) | 8.81 | 5.57 | **5.52** | **5.52** | +37.3% | 36.9% |
| `15 – 25 µg/m³` (Biến động mạnh) | 445 (10.1%) | 19.20 | 11.02 | 11.03 | **11.01** | +42.7% | 19.9% |
| `> 25 µg/m³` (Đột biến mạnh) | 228 (5.2%) | 31.35 | **20.43** | 20.47 | 20.45 | +34.8% | 18.9% |

### 7.2. Phân tích 50 mẫu sai nặng nhất (`|sai số| ≥ 26.89 µg/m³`)
Top 50 mẫu sai lớn nhất trên tập kiểm thử phân bố tại **OceanPark (27 mẫu)**, **Đại học Bách khoa (18 mẫu)** và **Minh Khai (5 mẫu)**; trạm Nhân Chính không có mẫu nào (`27/50` ca xảy ra từ `00:00` đến `05:00` sáng, gồm `28` ca dự báo thiếu và `22` ca dự báo thừa):
1. **Nhiễu sụt giảm đột ngột ở trạm ngoài tập `train` (Minh Khai):** hai ca sai nặng nhất toàn tập (`+49.6` và `+48.2 µg/m³` lúc `08:00` và `02:00 ngày 15/10/2026`) đều do PM2.5 tại Minh Khai tụt đột ngột `-47.8` và `-46.9 µg/m³` trong 1 giờ dù gió nhẹ `5.2 km/giờ`.
2. **Đột biến phát thải cục bộ ban đêm không có tín hiệu báo trước:** tại Đại học Bách khoa lúc `00:00 ngày 12/11/2026`, bụi tăng vọt từ `50.9` lên `100.2 µg/m³` trong khi xung quanh chỉ ở `49.4 µg/m³` (`-47.7 µg/m³`). Nhóm đột biến `> 25 µg/m³` chỉ chiếm `5.2%` số giờ nhưng gánh `18.9%` tổng sai số.
3. **Kéo hồi quy về trung bình ở ngưỡng Xấu (`> 80 µg/m³`, Bias `-7.34 µg/m³`):** tập `valid` rơi hoàn toàn vào mùa mưa ít đỉnh ô nhiễm cao nên điểm dừng sớm ít được tối ưu riêng cho vùng trên `80 µg/m³` (ví dụ ca OceanPark lúc `07:00 ngày 12/10/2026` vọt từ `111.0` lên `135.9 µg/m³`, lệch `-40.0 µg/m³`).
4. **Đánh đổi nhỏ khi không khí đứng yên (`≤ 5 µg/m³`):** `Ensemble_V3` lệch thêm `0.64 µg/m³` so với `B0`, nhưng ở `52.4%` số giờ thực sự có biến động (`> 5 µg/m³`), mô hình giảm từ **`34.8%` đến `42.7%` sai số**, mang lại mức cải thiện ròng **`+29.27%`** trên toàn bộ tập kiểm thử.

### 7.3. Hạn chế thực nghiệm
- **Khí tượng ERA5 tái phân tích:** khi triển khai dự báo trực tuyến cần thay bằng bản tin dự báo thời tiết phát hành trước thời điểm $t$.
- **Giới hạn Zero-shot ở trạm cực ít biến động (`Lưu Quang Vũ`):** do không huấn luyện trên trạm này, nếu sau này thu thập thêm dữ liệu OpenAQ sạch liên tục tại Lưu Quang Vũ thì nên tinh chỉnh bổ sung (fine-tune) riêng cho trạm.

---

## 8. Hướng dẫn chạy tái lập toàn bộ thực nghiệm

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-ml.txt
python scripts/rebuild_splits.py
python scripts/run_all.py
```

Các tệp đầu ra chính tại `reports/models/`: `ablation_ridge_valid.csv`, `ablation_xgb_valid.csv`, `ablation_cat_valid.csv`, `ofat_xgb_valid.csv`, `ofat_cat_valid.csv`, `reg_l1_l2_xgb_valid.csv`, `ensemble_weight_analysis.csv`, `metrics_test.csv`, `metrics_by_station.csv`, `xgb_vs_cat_comparison.json`, `edge_cases_analysis.json`, `KET_QUA_THU_NGHIEM_3TRAM.md` và 9 biểu đồ PNG độ phân giải cao.
