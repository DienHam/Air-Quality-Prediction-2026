# Trọng số mô hình XGBoost & CatBoost (Dự báo PM2.5 `t+1` tại Hà Nội)

Thư mục này lưu toàn bộ trọng số mô hình đã huấn luyện theo quy trình **3 trạm sạch** (`Nhân Chính`, `Đại học Bách khoa`, `OceanPark` — `19,081` dòng `openaq_strict`) trên bộ chia `splits_v2`, và kiểm thử trên toàn bộ các trạm (bao gồm **kiểm thử zero-shot** trên 3 trạm chưa từng xuất hiện lúc train: `Minh Khai`, `Lưu Quang Vũ`, `Nguyễn Văn Cừ`).

---

## 1. Tóm tắt nhanh — Bản nào tốt nhất?

* **Tốt nhất tổng thể (Khuyến nghị triển khai):** **`Ensemble_V3`** (`0.6053 × XGBoost_V3 + 0.3947 × CatBoost_V3`)
  * Test `openaq_strict` (`n = 4,424`): **MAE = `5.5697` µg/m³**, **RMSE = `8.0114` µg/m³**, **R² = `0.8865`**, **Skill vs B0 = `+29.27%`**.
* **Mô hình đơn lẻ tốt nhất:** **`CatBoost_V3`** ([`cat_v3.cbm`](./cat_v3.cbm))
  * Test `openaq_strict`: **MAE = `5.5807` µg/m³**, RMSE = `8.0418`, R² = `0.8857`, Skill = `+29.13%`.
  * Bám rất sát là **`XGBoost_V3`** ([`xgb_v3.json`](./xgb_v3.json)): **MAE = `5.6065` µg/m³**, RMSE = `8.0432`, R² = `0.8856`, Skill = `+28.81%`.
* **Bản dự phòng khi chỉ có dữ liệu 1 trạm (không có trạm lân cận):** **`Ensemble_V2`** (`0.6299 × XGBoost_V2 + 0.3701 × CatBoost_V2`)
  * Test `openaq_strict`: **MAE = `5.6602` µg/m³**, RMSE = `8.1449`, R² = `0.8827`, Skill = `+28.12%`.

---

## 2. Danh sách các tệp trọng số trong `models/`

| Tệp mô hình | Dung lượng | Số đặc trưng | Hàm mất mát (`loss`) | `best_iteration` | Vai trò |
| :--- | ---: | :---: | :--- | :---: | :--- |
| `xgb_v1.json` | 2.59 MB | 4 (`V1`) | `reg:absoluteerror` | 666 | Baseline cây quyết định tối thiểu (chỉ `pm25_now`, lag 1h/24h, gió) |
| `cat_v1.cbm` | 0.41 MB | 4 (`V1`) | `Huber:delta=5.0` | 333 | Baseline CatBoost tối thiểu trên tập `V1` |
| `xgb_v2.json` | 2.38 MB | 87 (`V2`) | `reg:absoluteerror` | 531 | Đơn trạm đầy đủ (lags, chu kỳ ngày, ERA5, CAMS, thời gian) |
| `cat_v2.cbm` | 0.84 MB | 87 (`V2`) | `Huber:delta=5.0` | 678 | CatBoost đơn trạm đầy đủ (hỗ trợ biến phân loại gốc `station_name`, `hour_of_day`) |
| `xgb_v3.json` | 3.31 MB | 97 (`V3`) | `reg:absoluteerror` | 821 | **Đa trạm tối ưu** (+10 đặc trưng không gian từ các trạm OpenAQ lân cận) |
| `cat_v3.cbm` | 1.77 MB | 97 (`V3`) | `Huber:delta=5.0` | 799 | **Mô hình đơn lẻ tốt nhất** (đa trạm + OFAT tuning đầy đủ) |

> Các trọng số được huấn luyện cố định với `random_seed = 42` và `target_mode = "residual"` (`y_pred = max(0, pm25_now + delta_pred)`). Siêu tham số chi tiết và danh sách đặc trưng nằm trong [`../reports/models/xgb_meta.json`](../reports/models/xgb_meta.json) và [`../reports/models/cat_meta.json`](../reports/models/cat_meta.json).

---

## 3. Bảng so sánh kết quả đầy đủ (Valid & Test)

Đơn vị của `MAE` và `RMSE` là **µg/m³**. `openaq_strict` (`n = 4,424` trên Test) là thước đo chuẩn chính của đồ án vì cả đầu vào `t` lẫn nhãn `t+1` đều là dữ liệu đo thực từ OpenAQ.

| Mô hình | Valid `openaq_main3` MAE (`n=4,276`) | Test `openaq_strict` MAE (`n=4,424`) | Test `openaq_strict` RMSE | Test `openaq_strict` R² | Skill vs B0 (%) | Test `openaq_main3` MAE (`n=3,987`) | Test `openaq_unseen` MAE (`n=437`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_Persistence` | 7.7903 | 7.8748 | 11.1910 | 0.7786 | 0.00% | 8.1732 | 5.1527 |
| `V1_Ridge_OpenAQTrain` | 7.3365 | 7.3813 | 10.4923 | 0.8054 | +6.27% | 7.5794 | 5.5741 |
| `XGBoost_V1` | 7.0377 | 7.3241 | 10.4351 | 0.8075 | +6.99% | 7.4980 | 5.7376 |
| `CatBoost_V1` | 7.0201 | 7.3381 | 10.4629 | 0.8065 | +6.82% | 7.5115 | 5.7561 |
| `XGBoost_V2` | 4.9741 | 5.6835 | 8.1650 | 0.8821 | +27.83% | 5.7143 | 5.4030 |
| `CatBoost_V2` | 4.9974 | 5.6863 | 8.1838 | 0.8816 | +27.79% | 5.7143 | 5.4308 |
| `Ensemble_V2` *(0.6299 XGB + 0.3701 Cat)* | 4.9611 | 5.6602 | 8.1449 | 0.8827 | +28.12% | 5.6918 | 5.3717 |
| `XGBoost_V3` | 4.8400 | 5.6065 | 8.0432 | 0.8856 | +28.81% | 5.6297 | 5.3947 |
| `CatBoost_V3` | 4.8601 | 5.5807 | 8.0418 | 0.8857 | +29.13% | 5.6008 | 5.3977 |
| **`Ensemble_V3` *(0.6053 XGB + 0.3947 Cat)*** | **4.8264** | **5.5697** | **8.0114** | **0.8865** | **+29.27%** | **5.5943** | **5.3444** |

> Trên tập `openaq_unseen` (3 trạm chưa từng có trong lúc train), `B0_Persistence` đạt MAE thấp hơn (`5.1527`) vì nền PM2.5 trung bình ở các trạm này thấp và biến thiên nhỏ hơn; trong khi trên toàn bộ tập chuẩn `openaq_strict` và `openaq_main3`, `Ensemble_V3` vượt trội rõ rệt.

---

## 4. Giải thích ngắn gọn các phiên bản

* **Thiết kế 3 trạm sạch & Zero-shot Test:** Chỉ huấn luyện, early-stopping và chọn siêu tham số OFAT trên 3 trạm có độ phủ OpenAQ cao nhất (`Nhân Chính`, `Đại học Bách khoa`, `OceanPark`, `19,081` dòng `openaq_strict`). Các trạm còn lại (`Minh Khai`, `Lưu Quang Vũ`, `Nguyễn Văn Cừ`) hoàn toàn không đi vào `fit()` hay tuning mà chỉ xuất hiện khi đánh giá Test.
* **Mục tiêu sai phân (`residual`):** Thay vì dự báo thẳng `PM2.5(t+1)`, mô hình học mức thay đổi `Δ = PM2.5(t+1) - PM2.5(t)` rồi cộng ngược lại `pm25_now` và chặn dưới tại `0`: `y_pred = max(0, pm25_now + delta_pred)`.
* **Tiến triển `V1 → V2 → V3 → Ensemble_V3`:**
  * **`V1` (4 đặc trưng):** Chỉ dùng `pm25_now`, `pm25_lag1_clean`, `pm25_lag24_clean`, `wind_speed_10m` — cải thiện nhẹ so với `B0_Persistence` (`7.8748 → ~7.32`).
  * **`V2` (87 đặc trưng):** Bổ sung chuỗi lags chuẩn hóa theo lưới giờ 1h, sai phân ngắn hạn, thống kê trượt/EWM, chu kỳ ngày/tuần, khí tượng ERA5 và nền CAMS — tạo bước nhảy lớn nhất (`~7.32 → ~5.68`).
  * **`V3` (97 đặc trưng):** Thêm 10 đặc trưng không gian thuần OpenAQ từ các trạm lân cận (mean/median/std, IDW, trạm gần nhất và chênh lệch) — tiếp tục giảm sai số xuống `5.5807` (`CatBoost_V3`) / `5.6065` (`XGBoost_V3`).
  * **`Ensemble_V3`:** Kết hợp lồi tối ưu L1 trên tập Valid `openaq_main3` (`0.6053 × XGBoost_V3 + 0.3947 × CatBoost_V3`), đạt kết quả thấp nhất trên mọi chỉ số (`MAE = 5.5697`, `RMSE = 8.0114`, `R² = 0.8865`).

---

## 5. Cách chạy ngay các model đã lưu (không cần train lại)

Cài đặt thư viện cần thiết (nếu chưa có):

```bash
pip install -r requirements-ml.txt
```

Đảm bảo thư mục dữ liệu `data/interim/splits_v2/` đã sẵn sàng trên máy, sau đó dùng script [`../scripts/predict_models.py`](../scripts/predict_models.py):

```bash
# Đánh giá và so sánh tất cả phiên bản V1/V2/V3/Ensemble trên tập test
python scripts/predict_models.py --model all --split test

# Chạy riêng mô hình tốt nhất (Ensemble_V3) và xuất file CSV dự báo
python scripts/predict_models.py --model ensemble_v3 --split test --out-csv preds_v3_test.csv

# Chạy bản dự phòng đơn trạm (Ensemble_V2)
python scripts/predict_models.py --model ensemble_v2 --split test

# Kiểm tra lại trên tập valid
python scripts/predict_models.py --model ensemble_v3 --split valid
```

---

## 6. Cách chạy lại toàn bộ pipeline huấn luyện từ đầu

Chạy trọn gói cả 5 bước bằng master script:

```bash
python scripts/run_all.py
```

Hoặc chạy từng bước riêng lẻ:

```bash
python scripts/common_data.py       # 1. Kiểm tra dữ liệu & căn lưới giờ 1h
python scripts/train_baselines.py   # 2. Chạy baseline B0/B1/B2 & V1 Ridge
python scripts/train_xgboost.py     # 3. Ablation + OFAT tuning + lưu xgb_v*.json
python scripts/train_catboost.py    # 4. Ablation + OFAT tuning + lưu cat_v*.cbm
python scripts/eval_report.py       # 5. Tối ưu trọng số ensemble, SHAP, xuất bảng & 9 biểu đồ
```

---

## 7. Ví dụ Python nạp trực tiếp `xgb_v3.json` và `cat_v3.cbm`

Lưu ý hai chi tiết quan trọng để dự báo khớp 100% với benchmark:
1. Dùng `target_mode = "residual"`: lấy `pm25_now + delta_pred` rồi chặn dưới tại `0`.
2. Với XGBoost, trạm lạ (chưa có trong lúc train) phải được ánh xạ thành `NaN` trước khi ép về `CategoricalDtype` gồm 3 trạm đã train.

```python
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

TRAINED_STATIONS = ["DHBK", "Nhan Chinh", "OceanPark"]
TRAINED_CAT = pd.CategoricalDtype(categories=TRAINED_STATIONS, ordered=False)

with open("reports/models/xgb_meta.json", encoding="utf-8") as f:
    xgb_features = json.load(f)["XGBoost_V3"]["features"]
with open("reports/models/cat_meta.json", encoding="utf-8") as f:
    cat_meta = json.load(f)["CatBoost_V3"]

# df là DataFrame đã qua scripts/common_data.py (đủ 97 đặc trưng V3)
X_xgb = df[xgb_features].copy()
if "station_name" in X_xgb.columns:
    s = X_xgb["station_name"].astype("string")
    X_xgb["station_name"] = s.where(s.isin(TRAINED_STATIONS)).astype(TRAINED_CAT)

xgb_model = xgb.XGBRegressor()
xgb_model.load_model("models/xgb_v3.json")
pred_xgb = np.clip(df["pm25_now"].to_numpy() + xgb_model.predict(X_xgb), 0.0, None)

X_cat = df[cat_meta["features"]].copy()
if "station_name" in X_cat.columns:
    X_cat["station_name"] = X_cat["station_name"].astype(str)
if "hour_of_day" in X_cat.columns:
    X_cat["hour_of_day"] = X_cat["hour_of_day"].astype(int)

cat_model = CatBoostRegressor()
cat_model.load_model("models/cat_v3.cbm")
pred_cat = np.clip(
    df["pm25_now"].to_numpy() + cat_model.predict(Pool(X_cat, cat_features=cat_meta["cat_features"])),
    0.0,
    None,
)

# Ensemble_V3 (tốt nhất)
pred_ens_v3 = 0.6053 * pred_xgb + 0.3947 * pred_cat
```

---

## 8. Tài liệu báo cáo đầy đủ

* Báo cáo chi tiết (Markdown): [`../reports/models/BAO_CAO_XGBOOST_CATBOOST_3TRAM.md`](../reports/models/BAO_CAO_XGBOOST_CATBOOST_3TRAM.md)
* Báo cáo chi tiết (PDF): [`../reports/models/BAO_CAO_XGBOOST_CATBOOST_3TRAM.pdf`](../reports/models/BAO_CAO_XGBOOST_CATBOOST_3TRAM.pdf)
* Tóm tắt số liệu thực nghiệm 3 trạm: [`../reports/models/KET_QUA_THU_NGHIEM_3TRAM.md`](../reports/models/KET_QUA_THU_NGHIEM_3TRAM.md)
