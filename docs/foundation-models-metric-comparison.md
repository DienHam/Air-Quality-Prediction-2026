# So sánh & giải thích Foundation Models theo nhiều metric — PM2.5 Hà Nội

Ngày cập nhật: 2026-12-09  
Protocol: horizon **1h**, context **168h**, split **test** `splits_v2`, mask **OpenAQ→OpenAQ**, **n=4424**  
Nguồn: `reports/foundation-ts/preds_*_test.csv` → `metrics_extended.csv`  
Harness: `python -m scripts.foundation_ts.run_benchmark`

## 1. Định nghĩa metric

| Metric | Ý nghĩa trên bài PM2.5 t+1 | Tốt hơn khi |
| --- | --- | --- |
| **MAE** | Sai số tuyệt đối trung bình (µg/m³) | ↓ |
| **RMSE** | Phạt mạnh giờ đột biến / outlier | ↓ |
| **MedAE** | Trung vị \|e\| — “ngày thường” | ↓ |
| **P90 AE** | Đuôi xấu (90% giờ tốt hơn mức này) | ↓ |
| **MAPE\*** | Sai số tương đối (sàn mẫu số 1 µg/m³) | ↓ |
| **Bias** | Trung bình (ŷ−y); âm = under-predict | ≈ 0 |
| **Corr** | Pearson(y, ŷ) — bắt hình dạng chuỗi | ↑ |
| **Skill MAE/RMSE** | `1 − metric/metric_B0` | ↑ |
| **Beat B0 %** | Tỷ lệ giờ thắng persistence | ↑ |
| **Under %** | Tỷ lệ giờ ŷ &lt; y | tham khảo |

## 2. Bảng tổng hợp (full test)

| Hạng | Model | Loại | MAE | RMSE | MedAE | P90 | MAPE% | Bias | Corr | Skill MAE | Beat B0% |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **TimesFM-3** | Foundation ZS | **5.71** | **8.28** | **3.92** | **12.81** | 25.6 | −0.25 | **0.938** | **+27.5%** | **62.0** |
| 2 | Chronos-2 | Foundation ZS | 5.81 | 8.41 | 3.98 | 13.06 | **25.4** | −0.10 | 0.936 | +26.2% | 60.0 |
| 3 | DLinear† | Train NF | 6.04 | 8.62 | 4.14 | 13.72 | 27.4 | −0.24 | 0.933 | +23.3% | 60.9 |
| 4 | iTransformer† | Train NF | 6.08 | 8.63 | 4.24 | 13.92 | 28.9 | **−0.03** | 0.936 | +22.8% | 58.3 |
| 5 | PatchTST | Train NF | 6.20 | 8.80 | 4.23 | 14.14 | 29.2 | −0.20 | 0.930 | +21.3% | 60.5 |
| 6 | B0 | Baseline | 7.87 | 11.19 | 5.40 | 18.82 | 34.3 | −0.04 | 0.889 | 0 | — |
| 7 | B1 | Baseline | 15.42 | 21.27 | 10.90 | 34.80 | 90.1 | +0.93 | 0.617 | −95.8% | 32.1 |

† Sau tối ưu train (`max_steps=800`, univariate PM, robust scaler, early-stop). DLinear trước tối ưu MAE≈16.95.

---

## 3. Phân tích chi tiết từng thuật toán

### 3.1 B0 Persistence — neo so sánh

**Thuật toán.**  
`ŷ(t+1) = PM2.5(t)`. Giả định nồng độ gần như đứng trong 1 giờ.

**Vì sao dùng.**  
Với chuỗi ô nhiễm đô thị, tự tương quan lag-1 rất mạnh; B0 thường khó đánh bại nếu model không học được phần “đổi hướng”.

**Kết quả & giải thích.**  
MAE 7.87 / RMSE 11.19 / Corr 0.889. Bias gần 0 (−0.04) vì không có xu hướng hệ thống — chỉ copy giá trị hiện tại.  
**Đọc metric:** mọi Skill và Beat B0 đều tính trên cùng 4424 hàng OpenAQ-strict với B0 này. Model “tốt” phải vừa giảm MAE **và** thắng B0 trên đa số giờ.

---

### 3.2 B1 Seasonal (t−23)

**Thuật toán.**  
`ŷ(t+1) = PM2.5(t−23)` ≈ cùng giờ ngày hôm trước của mốc dự báo. Kỳ vọng chu kỳ ngày ổn định.

**Kết quả & giải thích.**  
MAE 15.42 (gần **gấp đôi** B0), skill −96%, MAPE 90%, Corr chỉ 0.62, bias +0.93.  
**Giải thích:** trên test OpenAQ Hà Nội, chu kỳ ngày **không đủ ổn** (thay đổi thời tiết, giao thông, khoảng trống cảm biến). Copy “cùng giờ hôm qua” thường lệch pha với hiện tại → thua cả persistence 1 giờ.  
**Kết luận experiment:** B1 **không** phải baseline cạnh tranh cho horizon 1h trên protocol này; giữ chủ yếu để kiểm chứng seasonal hypothesis.

---

### 3.3 TimesFM-3 (Google) — foundation zero-shot

**Thuật toán.**  
Foundation time-series (HF `google/timesfm-3.0-pytorch`): encode cửa sổ lịch sử 168 giờ, decode 1 bước t+1 **không fine-tune** trên Hà Nội. Chạy rolling trên từng hàng eval.

**Cơ chế liên quan kết quả.**  
Pretrain trên nhiều domain giúp bắt pattern “gần như random-walk + nhiễu + đổi chế độ nhẹ”. Với horizon ngắn, model chủ yếu tinh chỉnh quanh mức hiện tại thay vì bịa chu kỳ ngày sai như B1.

**Kết quả & giải thích.**  

| Điểm mạnh | Số liệu | Ý nghĩa |
| --- | --- | --- |
| Best MAE/RMSE/MedAE/P90 | 5.71 / 8.28 / 3.92 / 12.81 | Tốt cả “ngày thường” và đuôi |
| Best Skill | +27.5% MAE, +26.0% RMSE | Cải thiện đồng đều vs B0 |
| Best Beat B0 | 62.0% | Thắng persistence ~3/5 giờ |
| Best Corr | 0.938 | Bám hình dạng chuỗi tốt nhất |

Bias −0.25 (under-predict nhẹ) và MAPE 25.6% (hơi kém Chronos).  
**Giải thích bias:** zero-shot thường co dự báo về mức “an toàn” khi uncertainty cao → hơi thấp hơn quan trắc lúc spike.  
**Giải thích P90 tốt:** pretrain giúp không phóng đại nhiễu ngắn hạn bằng seasonal sai.  
**Hạn chế:** weight 3.0 non-commercial; inference CPU nặng — phù hợp báo cáo SOTA và `PREDICT_HEAVY`, cân nhắc license khi sản phẩm hóa.

---

### 3.4 Chronos-2 (Amazon) — foundation zero-shot

**Thuật toán.**  
Tokenize chuỗi số thành “ngôn ngữ thời gian”, forecast bằng model kiểu language-model (`amazon/chronos-2`), zero-shot context 168h, batch trên CPU.

**Khác TimesFM trên bài này.**  
Chronos mang inductive bias rời rạc hóa / phân phối predictive; thường cân bằng hơn ở vùng giá trị nhỏ (nhạy MAPE) và bias gần 0 hơn.

**Kết quả & giải thích.**  
Hạng 2 hầu hết metric tuyệt đối; **thắng MAPE (25.4%)** và **|bias| nhỏ nhất trong các model học (−0.10)**. Skill +26.2%, Beat B0 60.0%, Corr 0.936.  
**Giải thích:** khoảng cách với TimesFM chỉ ~0.10 MAE — trong nhiễu đo OpenAQ gần như cùng tier. Chronos “thận trọng” hơn (ít lệch dấu hơn) nên MAPE/bias đẹp, đổi lại đuôi P90 hơi kém TimesFM (13.06 vs 12.81).  
**Khi chọn Chronos thay TimesFM:** ưu tiên license/ecosystem, bias thấp, hoặc MAPE trên nồng độ thấp; chấp nhận MAE/RMSE kém hơn rất nhẹ.

---

### 3.5 DLinear — decomposition + linear (train local)

**Thuật toán.**  
Tách chuỗi thành trend/season bằng moving average (cửa sổ 25), mỗi phần một lớp linear từ `input_size=168` → h=1. Train trên train+valid (NeuralForecast), early-stop, robust scaler, **univariate** (không exog trong run tối ưu).

**Vì sao trước đó kém (MAE≈16.95).**  
`max_steps=100` underfit: linear chưa học đủ residual quanh persistence → đôi khi xấu hơn B0.  
**Tối ưu đã làm:** `max_steps=800`, lr=1e-3, early-stop patience 20, scaler robust, bỏ hist_exog nhiễu khi data thưa.

**Kết quả & giải thích.**  
MAE 6.04, skill +23.3%, Beat B0 60.9% — **neural tốt nhất** sau tối ưu, vượt PatchTST và sát iTransformer.  
**Giải thích:** với horizon 1h, phần lớn tín hiệu là local linear quanh mức hiện tại; DLinear đúng inductive bias đó → hiệu quả cao khi train đủ. Corr 0.933 gần foundation. Bias −0.24 giống TimesFM (under-predict nhẹ).  
**Hạn chế:** vẫn kém FM ~0.3 MAE; không có knowledge pretrain đa domain nên đuôi P90 (13.72) kém TimesFM.  
**Vai trò:** baseline DL nhẹ, dễ phục vụ; chứng minh “train local đủ bước” quan trọng hơn kiến trúc phức tạp.

---

### 3.6 iTransformer — multivariate transformer đảo chiều

**Thuật toán.**  
Attention trên chiều **biến/series** (ở đây 6 trạm), coi thời gian như feature. Cần `n_series=6`; predict phải đủ mọi series. Train `max_steps=800`, hidden 128, 4 heads, 2 encoder layers.

**Lỗi experiment trước.**  
Thiếu `n_series` + predict univariate → preds rỗng. Đã sửa multivariate panel theo giờ.

**Kết quả & giải thích (full n=4424).**  
MAE 6.08, RMSE 8.63, skill +22.8%, Corr 0.936, **bias gần 0 nhất (−0.03)**, nhưng Beat B0 chỉ **58.3%** (thấp nhất trong nhóm học tốt) và MAPE 28.9% kém DLinear.  
**Giải thích:**  
- Corr cao + bias ≈ 0 → bắt đồng biến liên-trạm / hình dạng tốt.  
- Beat B0 thấp hơn → có subset giờ bị “kéo” bởi tín hiệu đa trạm, thua persistence cục bộ dù MAE trung bình vẫn tốt.  
- Multivariate giúp khi các trạm đồng pha; hại khi một trạm spike riêng (OpenAQ thưa không đều).  
**So DLinear:** gần như hòa MAE (6.08 vs 6.04) nhưng DLinear thắng tỉ lệ giờ vs B0 → với horizon 1h, linear local vẫn thực dụng hơn transformer đa trạm trên protocol này.

---

### 3.7 PatchTST — patching + transformer univariate

**Thuật toán.**  
Chia cửa sổ 168h thành patch (patch_len=16, stride=8), Transformer encoder + RevIN; train local NeuralForecast (run gốc `max_steps` thấp hơn nhóm mới tối ưu).

**Kết quả & giải thích.**  
MAE 6.20, skill +21.3%, P90 14.14 (đuôi xấu nhất trong nhóm học), MAPE 29.2%, Beat B0 60.5%.  
**Giải thích:** patching mạnh ở horizon dài / pattern tuần; với **t+1**, phần lớn patch là nhiễu tương đối → capacity cao hơn DLinear nhưng không đổi thành MAE tốt hơn trên n=4424. RevIN giúp ổn định scale (Corr 0.930) nhưng P90 cho thấy vẫn miss một phần sudden change.  
**Kết luận:** không phải lựa chọn ưu tiên so với DLinear† hoặc foundation trên bài 1h này; hữu ích như ablation “transformer univariate”.

---

## 4. Giải thích chéo giữa các metric

1. **MAE ↓ và Skill ↑ đi cùng nhau** ở mọi model học → không có “ảo giác” skill do mẫu B0 lệch.  
2. **Skill MAE ≈ Skill RMSE** (TimesFM 27.5% vs 26.0%) → cải thiện không chỉ trung bình mà cả đuôi vừa.  
3. **Beat B0 ~58–62%** dù skill 21–27%: nhiều giờ sai số gần nhau; thắng/thua mỏng. Model vẫn để lại ~38% giờ cho persistence (đổi chế độ đột ngột).  
4. **MAPE vs MAE:** Chronos thắng MAPE, TimesFM thắng MAE → Chronos tương đối tốt hơn vùng PM thấp; TimesFM tốt hơn trên absolute µg/m³ (liên quan ngưỡng cảnh báo).  
5. **Bias âm phổ biến** ở FM/DLinear/PatchTST: under-predict spike — quan trọng nếu dùng cho cảnh báo vượt ngưỡng (có thể cần calibration). iTransformer gần unbiased hơn nhưng không thắng Beat B0.  
6. **B1 thất bại** xác nhận: tín hiệu seasonal ngày **không** thay thế được persistence/local learning trên horizon 1h OpenAQ-strict.

---

## 5. Ma trận thắng metric

| Metric | Winner | Runner-up | Ghi chú ngắn |
| --- | --- | --- | --- |
| MAE / RMSE / MedAE / P90 | TimesFM-3 | Chronos-2 | SOTA tuyệt đối |
| MAPE | Chronos-2 | TimesFM-3 | Vùng giá trị thấp |
| \|Bias\|→0 | iTransformer | Chronos-2 | iTransformer −0.03 |
| Corr | TimesFM-3 | Chronos-2 / iTransformer | Cùng tier ~0.936–0.938 |
| Skill MAE/RMSE | TimesFM-3 | Chronos-2 | |
| Beat B0 % | TimesFM-3 | DLinear | DLinear thực dụng |

---

## 6. Khuyến nghị

1. **Công bố / leaderboard:** TimesFM-3 primary, Chronos-2 secondary.  
2. **Live heavy predict:** giữ TimesFM-3 + Chronos-2.  
3. **Neural nhẹ local:** DLinear† (đủ train) ưu tiên hơn PatchTST và ngang/hơi hơn iTransformer trên MAE & Beat B0.  
4. **iTransformer:** dùng khi muốn khai thác tương quan đa trạm / bias thấp; không kỳ vọng thắng persistence theo từng giờ nhiều hơn DLinear.  
5. **Đừng dùng B1** làm chuẩn cạnh tranh cho t+1 trên protocol này.

---

## 7. Tái lập

```bash
python -m scripts.foundation_ts.run_benchmark --models b0,b1,timesfm3,chronos2,dlinear,patchtst,itransformer --split test --max-steps 800
python scripts/foundation_ts/compile_results.py
# bảng mở rộng
python -c "import pandas as pd; print(pd.read_csv('reports/foundation-ts/metrics_extended.csv').to_string(index=False))"
```
