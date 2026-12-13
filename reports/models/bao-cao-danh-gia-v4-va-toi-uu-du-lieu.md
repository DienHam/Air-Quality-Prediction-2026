# Báo cáo đánh giá mô hình V4 và các hướng tối ưu

**Cập nhật:** 06/12/2026
**Bài toán:** dự báo PM2.5 sau 1 giờ (`t+1`) tại các trạm ở Hà Nội
**Nguồn dữ liệu:** các split đã chuẩn bị trong `data_test_v2`
**Đơn vị sai số:** µg/m³

## 1. Tóm tắt điều hành

- Các mô hình chuỗi V4 tốt hơn baseline persistence B0 trên cả tập nhãn mixed và phần nhãn OpenAQ trong lần chạy V4 ban đầu. Trên OpenAQ-only, N-BEATS và TFT có MAE xấp xỉ **6,30**, so với **8,06** của B0.
- Trong ablation đã kiểm soát bằng cùng **3.880 target OpenAQ**, `pm_only` có MAE thấp nhất (**5,958**); `all` có RMSE thấp nhất (**8,362**). Hai cấu hình gần nhau, chưa đủ bằng chứng để kết luận một cấu hình thắng ổn định.
- Thêm ERA5 một mình không cải thiện so với `pm_only` trên lần chia này. CAMS và `all` giảm RMSE, nhưng `all` không giảm MAE.
- Lợi ích đi kèm mất độ phủ: từ 4.515 target OpenAQ của phép đánh giá V4 ban đầu xuống 3.880 target trong ablation có chuỗi đầu vào OpenAQ liên tục/được điền khuyết có giới hạn. Phép so sánh ablation cũng không có dữ liệu OpenAQ đủ điều kiện ở Nguyễn Văn Cừ và Lưu Quang Vũ; Minh Khai chỉ có 20 target.
- Thử nghiệm tiếp theo trên cùng split cho thấy N-BEATS với cửa sổ 48 giờ đạt MAE trung bình **5,845 ± 0,059** qua ba seed trên cùng 3.741 target OpenAQ; giảm khoảng 1,7% so với cửa sổ 24 giờ trên matched targets. Đổi lại, cửa sổ dài mất thêm 139 target.
- Kiểm toán coverage cho thấy OpenAQ test rất lệch theo trạm: Nguyễn Văn Cừ **0%**, Lưu Quang Vũ **8,0%**, Minh Khai **23,9%**, ba trạm còn lại **83,7–91,4%**. N-BEATS vẫn underpredict 61,4% target OpenAQ lớn hơn 55 µg/m³.
- Kết luận hiện tại: **seq48 PM-only là ứng viên cho đánh giá tiếp, chưa phải mô hình triển khai đã xác nhận**. Nguyên nhân chính cần giải quyết là coverage, xác thực chất lượng một số quan trắc và thiếu future holdout sau 25/11/2026.

## 2. Phạm vi và cách đánh giá

### 2.1 Dữ liệu và chia tập

`data_test_v2` có 10.104 giờ duy nhất, sáu trạm, khoảng thời gian từ 01/10/2025 đến 25/11/2026. Chia theo thời gian:

| Tập | Giờ duy nhất | Khoảng thời gian |
|---|---:|---|
| Train | 7.072 | 01/10/2025 – 22/07/2026 15:00 |
| Validation | 1.515 | 22/07/2026 16:00 – 23/09/2026 18:00 |
| Test | 1.517 | 23/09/2026 19:00 – 25/11/2026 23:00 |

Split đã xử lý 57 giờ sentinel OpenAQ bị loại, tất cả thuộc Lưu Quang Vũ. Nhãn `pm25_train` được tạo theo thứ tự OpenAQ → OpenWeather → CAMS; vì vậy **nhãn mixed không đồng nghĩa với phép đo tại trạm**. Các báo cáo phân biệt metric trên toàn bộ nhãn mixed với metric chỉ trên nhãn OpenAQ.

Loader ghép các split theo thời gian để tạo lịch sử cửa sổ nhưng gán mẫu theo thời điểm target; scaler chỉ fit trên train. Metadata ghi nhận kiểm tra thứ tự thời gian, bước dự báo một giờ, giá trị hữu hạn/không âm và không dùng cột tương lai.

### 2.2 Tiền xử lý và môi trường

Trong dữ liệu nguồn có 57 giờ sentinel OpenAQ (−9999) ở Lưu Quang Vũ; các giờ này bị loại khi tạo split và không còn sentinel trong `data_test_v2`. Loader cũng đổi PM2.5 âm còn sót thành missing. Nhãn `pm25_train` giữ provenance và ghép theo thứ tự OpenAQ → OpenWeather → CAMS; không nội suy hoặc thay nhãn OpenAQ bằng nguồn mô hình vì như vậy sẽ đổi ground truth. Test gồm 4.515/9.102 target OpenAQ, 4.510 OpenWeather và 77 CAMS.

Độ phủ OpenAQ không đồng đều: test có 0% tại Nguyễn Văn Cừ, 8,0% tại Lưu Quang Vũ, 23,9% tại Minh Khai và 83,7–91,4% tại ba trạm còn lại. Đây là bài toán hồi quy, không phải phân lớp; tuy vậy mục tiêu lệch về mức thấp/trung bình: trong 4.515 target OpenAQ, 791 mẫu >55 và 108 mẫu >100 µg/m³. Vì cực trị ít xuất hiện hơn, cần đọc thêm metric theo dải nồng độ thay vì chỉ dựa vào điểm gộp.

Cấu hình `all` có 19 kênh mỗi giờ: PM2.5, 8 biến ERA5, 5 biến CAMS và 5 biến lịch. `pm_only` dùng giá trị PM2.5 cùng cờ quan sát. `cams_pm10` bị loại do tương quan với `cams_pm25` là 0,9986. Với thí nghiệm source-aware, PM2.5 đầu vào chỉ lấy OpenAQ; forward-fill nhân quả tối đa hai giờ và thêm mask quan sát. Gap dài hơn không được lấp nên các cửa sổ không hợp lệ bị loại; không điền target. Nhãn train vẫn là `pm25_train` mixed nhưng mẫu non-OpenAQ có trọng số 0,25; checkpoint được chọn theo MAE OpenAQ trên validation. Cách này hạn chế nối các nguồn không tương đương, nhưng giảm target OpenAQ test đủ điều kiện từ 4.515 xuống 3.880 ở seq24 và 3.741 ở seq48.

Không clipping giá trị cao trong các lần chạy được báo cáo. Giá trị train 681,85 µg/m³ được giữ để đối chiếu dữ liệu gốc/QC, chưa có căn cứ kết luận là lỗi. Các feature được scale bằng scaler fit riêng trên train. Kiểm tra leakage xác nhận thời gian tăng dần, horizon đúng một giờ, feature hữu hạn và không có cột tương lai.

Metadata ghi nhận PyTorch `2.15.0+cpu`, pandas `3.1.2`, NumPy `2.5.5` và scikit-learn `1.9.1`; đây là lần chạy CPU. Không lưu phiên bản Python, cấu hình CPU/RAM, thời gian train/inference, peak memory hay năng lượng. Vì vậy không thể so sánh định lượng thời gian hoặc tài nguyên giữa các kiến trúc từ các kết quả hiện có.

### 2.3 Metric và tính so sánh

- **MAE** là metric chính; **RMSE** làm rõ mức phạt đối với sai số lớn.
- Skill so với B0 được tính là `1 - MAE(model) / MAE(B0)`; số dương nghĩa là tốt hơn persistence.
- Kết quả V4 ban đầu và ablation **không được so sánh trực tiếp như cùng một thí nghiệm**: chúng khác cấu hình đầu vào và số target được chấm.
- Bảng ablation dùng giao của target OpenAQ giữa baseline và cả bốn cấu hình, cùng 3.880 giờ. Đây là phép so sánh công bằng hơn giữa các feature set, nhưng vẫn chỉ là một lần chia dữ liệu và một seed.
- MAE biểu diễn trực tiếp độ lệch trung bình theo µg/m³ nên là tiêu chí xếp hạng chính cho dự báo nồng độ thông thường. RMSE bình phương sai số nên nhạy hơn với lỗi lớn. Khi mục tiêu là cảnh báo đỉnh, cần thêm recall/false-negative ở ngưỡng cảnh báo đã định trước; các bảng theo dải hiện tại chỉ để chẩn đoán, chưa phải đánh giá recall cảnh báo đã chốt.

## 3. Kết quả V4 ban đầu

Lần chạy V4 ban đầu dùng N-BEATS, LSTM và TFT, cửa sổ 24 giờ, tập feature hỗn hợp và seed 42. Giới hạn là 30 epoch, batch 256, learning rate 0,001, weight decay 0,0001, dropout 0,2 và trọng số 0,25 cho nhãn non-OpenAQ; checkpoint tốt nhất lần lượt ở epoch 10 (LSTM), 17 (N-BEATS) và 11 (TFT). Kiến trúc dùng LSTM 2 lớp, N-BEATS 4 block với hidden 128, TFT d_model 64 và 4 attention heads. Bảng dưới đây lấy từ báo cáo gốc; các baseline và V4 được chấm trên cùng số mẫu trong từng subset.

| Subset | Mô hình | n | MAE | RMSE | Skill MAE so với B0 |
|---|---|---:|---:|---:|---:|
| Mixed | B0 persistence | 9.102 | 4,979 | 8,779 | — |
| Mixed | B1 seasonal persistence | 9.102 | 14,845 | 20,302 | -198,2% |
| Mixed | B2 moving average 3h | 9.102 | 7,269 | 11,739 | -46,0% |
| Mixed | B2 moving average 24h | 9.102 | 11,045 | 15,182 | -121,9% |
| Mixed | V4 LSTM | 9.102 | 4,625 | 7,716 | +7,1% |
| Mixed | V4 N-BEATS | 9.102 | 4,497 | 7,362 | +9,7% |
| Mixed | V4 TFT | 9.102 | **4,429** | 7,432 | **+11,0%** |
| OpenAQ-only | B0 persistence | 4.515 | 8,059 | 11,558 | — |
| OpenAQ-only | B1 seasonal persistence | 4.515 | 15,436 | 21,305 | -91,5% |
| OpenAQ-only | B2 moving average 3h | 4.515 | 11,266 | 15,523 | -39,8% |
| OpenAQ-only | B2 moving average 24h | 4.515 | 13,472 | 17,870 | -67,2% |
| OpenAQ-only | V4 LSTM | 4.515 | 6,603 | 9,695 | +18,1% |
| OpenAQ-only | V4 N-BEATS | 4.515 | 6,299 | **9,094** | +21,8% |
| OpenAQ-only | V4 TFT | 4.515 | **6,297** | 9,277 | **+21,9%** |

**Nhận xét:** V4 cải thiện rõ so với B0 trên nhãn OpenAQ. TFT có MAE thấp nhất nhưng chỉ thấp hơn N-BEATS khoảng 0,002; N-BEATS có RMSE thấp hơn. Khác biệt này quá nhỏ để khẳng định TFT tốt hơn nếu chưa chạy nhiều seed/các kỳ test khác. Các baseline B1/B2 kém B0 đáng kể; không nên dùng chúng làm chuẩn thay thế persistence.

Metric mixed thấp hơn OpenAQ-only, nhưng hai tập nhãn có độ khó và nguồn đo khác nhau; không diễn giải mức chênh này như mô hình dự báo tốt/xấu hơn trên cùng một phân phối.

Chênh MAE TFT–N-BEATS gần như không đáng kể, nhưng RMSE của TFT cao hơn (9,277 so với 9,094 µg/m³), tức mức lỗi trung bình tuyệt đối ngang nhau không đảm bảo mức kiểm soát các lỗi lớn ngang nhau. Trên dữ liệu này, N-BEATS tốt hơn theo RMSE; chưa có benchmark thời gian/bộ nhớ để kết luận kiến trúc nào tiết kiệm tài nguyên hơn.

## 4. Ablation làm sạch PM2.5 đầu vào

### 4.1 Thiết lập

Bốn cấu hình đều dùng N-BEATS, seed 42, seq_len 24, tối đa 30 epoch, patience 7, batch 256, learning rate 0,001 và cùng split. Best epoch của `pm_only`, `pm_era5`, `pm_cams`, `all` lần lượt là 27, 9, 13, 16. PM2.5 lịch sử đầu vào chỉ lấy OpenAQ; forward-fill nhân quả tối đa hai giờ, kèm mask quan sát. Target vẫn là `pm25_train` để giữ thiết lập bài toán huấn luyện, nhưng bảng metric dưới đây chỉ chấm target OpenAQ. Validation chọn epoch theo MAE OpenAQ.

Các cấu hình là `pm_only`, `pm_era5`, `pm_cams`, `all`. Tất cả có 24.778 cửa sổ train, 4.285 validation, 3.947 test; trong số mẫu test, 3.880 target có nhãn OpenAQ và được dùng để tính bảng matched.

### 4.2 So sánh trên cùng 3.880 target OpenAQ

| Cấu hình | Epoch tốt nhất | Validation MAE | Test MAE | Test RMSE | B0 cùng input: MAE | Skill MAE so với B0 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline mixed / all (phép đối chiếu) | 17 | 6,000 | 6,150 | 8,653 | 8,073 | +23,8% |
| OpenAQ `pm_only` | 27 | **5,474** | **5,958** | 8,513 | 8,029 | **+25,8%** |
| OpenAQ `pm_era5` | 9 | 5,769 | 6,270 | 8,633 | 8,029 | +21,9% |
| OpenAQ `pm_cams` | 13 | 5,620 | 6,024 | 8,396 | 8,029 | +25,0% |
| OpenAQ `all` | 16 | 5,782 | 5,990 | **8,362** | 8,029 | +25,4% |

So với baseline mixed trên đúng cùng target:

- `pm_only`: MAE giảm khoảng **3,1%**, RMSE giảm **1,6%**.
- `pm_cams`: MAE giảm khoảng **2,1%**, RMSE giảm **3,0%**.
- `all`: MAE giảm khoảng **2,6%**, RMSE giảm **3,4%**.
- `pm_era5`: MAE tăng khoảng **2,0%**, RMSE gần như không đổi/tăng nhẹ.

Các thay đổi tương đối nhỏ. `pm_only` tốt nhất theo MAE và validation MAE; `all` tốt nhất theo RMSE. Không nên gọi một cấu hình là “tối ưu nhất” chỉ dựa trên lần chạy này.

### 4.3 Kết quả theo trạm

Số mẫu trong bảng là số target OpenAQ có thể đánh giá cho từng trạm trong ablation; hai trạm không xuất hiện không có target đủ điều kiện trong phép so sánh này.

| Trạm | n | `pm_only` MAE / RMSE | `pm_era5` MAE / RMSE | `pm_cams` MAE / RMSE | `all` MAE / RMSE |
|---|---:|---:|---:|---:|---:|
| Minh Khai | 20 | **4,745 / 6,423** | 5,669 / 7,383 | 4,870 / **6,421** | 4,979 / 6,944 |
| Nhân Chính | 1.326 | **4,250** / 5,810 | 4,517 / 5,920 | 4,420 / 5,833 | 4,341 / **5,711** |
| ĐHBK | 1.171 | **7,565** / 9,928 | 8,141 / 10,433 | 7,593 / **9,807** | 7,670 / 9,882 |
| OceanPark | 1.363 | **6,257** / 9,389 | 6,378 / 9,150 | 6,254 / 9,183 | 6,167 / **9,095** |
| Lưu Quang Vũ | 0 | — | — | — | — |
| Nguyễn Văn Cừ | 0 | — | — | — | — |

N lớn nhất là Nhân Chính, ĐHBK và OceanPark. Minh Khai có 20 mẫu nên metric tại trạm này không ổn định và không đại diện. ĐHBK có sai số cao nhất trong các trạm có số lượng đủ lớn. Hiệu quả theo trạm cũng không đồng nhất: `pm_only` tốt về MAE tại Nhân Chính/ĐHBK; `all` tốt hơn RMSE tại Nhân Chính/OceanPark. Cần xem riêng sai số theo các sự kiện ô nhiễm cao trước khi chọn cấu hình.

### 4.4 Theo mùa và giờ

| Cấu hình | Mùa khô MAE / RMSE (n=1.394) | Mùa mưa MAE / RMSE (n=2.486) |
|---|---:|---:|
| `pm_only` | 5,582 / 8,007 | 6,169 / 8,783 |
| `pm_era5` | 5,969 / 8,220 | 6,439 / 8,855 |
| `pm_cams` | **5,570** / 7,830 | 6,278 / 8,697 |
| `all` | 5,481 / **7,744** | 6,276 / **8,689** |

Sai số mùa mưa cao hơn mùa khô ở cả bốn cấu hình. Với `pm_only`, giờ có MAE thấp nhất là 16:00 (3,926; n=156) và cao nhất là 01:00 (9,728; n=163). Đây là tín hiệu cần kiểm tra theo giờ/mùa và các đợt biến động, không phải bằng chứng về nguyên nhân.

## 5. Nhận xét về mô hình

1. **Persistence vẫn là baseline quan trọng.** PM2.5 có tính liên tục mạnh; V4 đem lại cải thiện, nhưng mức lợi ích cần được xác nhận trên các kỳ test khác.
2. **Input source-aware là cải tiến có cơ sở.** Chuỗi mixed trước đây có thể nối OpenAQ với OWM/CAMS trong cùng lịch sử. Chế độ mới không trộn nguồn cho input, chỉ điền khuyết ngắn hạn nhân quả và cung cấp mask quan sát.
3. **PM-only là lựa chọn đơn giản, cạnh tranh.** Nó đạt MAE/validation MAE tốt nhất trong ablation, giảm độ phụ thuộc vào nguồn ngoại sinh. Tuy nhiên, MAE/RMSE phản ánh các khía cạnh khác nhau.
4. **ERA5 chưa chứng minh có ích trong cấu hình hiện tại.** `pm_era5` kém `pm_only` trên cả MAE và RMSE. Cần kiểm tra chất lượng/thời điểm dữ liệu, tương quan và giá trị tăng thêm trước khi giữ nhóm này.
5. **CAMS có thể giúp giảm lỗi lớn, nhưng chưa cải thiện MAE.** `pm_cams` có RMSE thấp hơn `pm_only` và `all` thấp nhất toàn bảng; hiệu quả không đồng nhất theo trạm.
6. **Chưa có cơ sở khẳng định kiến trúc N-BEATS vượt LSTM/TFT trong thí nghiệm sạch.** Ablation chỉ thay feature/input trên N-BEATS; so sánh kiến trúc ban đầu dùng pipeline khác. Cần chạy lại các kiến trúc trên cùng input, target, tập mẫu và nhiều seed.
7. **Rủi ro chính hiện nay là độ phủ và tính đại diện, không chỉ là thuật toán.** Mất 635 target OpenAQ so với phép đánh giá ban đầu và không đánh giá được hai trạm; đây là giới hạn lớn hơn mức chênh nhỏ giữa các feature set.

Ý nghĩa thực tế của baseline cũng thay đổi theo tình huống: khi target chỉ khác persistence tối đa 5 µg/m³, B0 đạt MAE 2,200, tốt hơn các mô hình chuỗi (2,849–3,118). Khi biến động lớn hơn 10 µg/m³, N-BEATS giảm MAE từ 18,766 của B0 xuống 12,284, nhưng sai số vẫn còn lớn. Vì vậy mô hình học được đem lại lợi ích chủ yếu lúc persistence sai nhiều, còn ở các giờ ổn định có thể sửa quá mức.

## 6. Tối ưu chuỗi trên cùng split `data_test_v2`

Sau ablation feature, N-BEATS được chạy lại để so sánh seq24/seq48 và loss MAE/Huber. Cấu hình dùng OpenAQ-only PM input, forward-fill nhân quả tối đa 2 giờ cùng mask quan sát, residual persistence B0; target huấn luyện vẫn là `pm25_train` mixed với trọng số 0,25 cho nhãn non-OpenAQ. Chọn epoch theo validation OpenAQ MAE.

Các lần chạy dùng cùng giới hạn 30 epoch, patience 7, batch 256, learning rate 0,001 và weight decay 0,0001. Checkpoint tốt nhất của seq24 MAE, seq48 theo seed 42/7/123 và seq24 Huber lần lượt ở epoch 27/26/12/18/23. Đây là epoch checkpoint tốt nhất, không nhất thiết là epoch cuối thực chạy; early stopping dừng khi validation không cải thiện.

Các metric dưới đây được tính lại trên **cùng 3.741 target OpenAQ** có mặt trong cả năm ứng viên; đây là matched comparison, không phải toàn bộ test set.

| Cấu hình N-BEATS | Seed | Validation MAE | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|
| Seq24, MAE | 42 | 5,474 | 5,946 | 8,516 |
| Seq48, MAE | 42 | 5,382 | **5,791** | **8,313** |
| Seq48, MAE | 7 | 5,408 | 5,909 | 8,438 |
| Seq48, MAE | 123 | **5,362** | 5,835 | 8,352 |
| Seq24, Huber | 42 | 5,464 | 5,954 | 8,513 |

B0 persistence có MAE 8,018 trên matched set này. Seq48 đạt trung bình **5,845 ± 0,059** (mean ± sample SD qua ba seed), thấp hơn seq24 khoảng **1,7%**. Huber ở seq24 không cải thiện MAE. Paired day-block bootstrap cho hiệu số MAE `seq48 - seq24` lần lượt là -0,155 [-0,243; -0,065], -0,037 [-0,122; +0,050] và -0,111 [-0,189; -0,024] với seed 42, 7 và 123; seed 7 chưa loại trừ khả năng không cải thiện.

Seq24 có 3.880 target OpenAQ hợp lệ trong test, seq48 có 3.741 (giảm 139, tương đương 3,6%) do đòi hỏi lịch sử dài hơn. **Seq48 seed 123 là ứng viên cho vòng đánh giá kế tiếp** vì có validation MAE thấp nhất trong ba seed, không phải vì được chọn theo test. Chưa đổi mặc định triển khai: chỉ có ba seed trên một temporal split, test đã được xem trong quá trình phân tích, và độ phủ giảm.

Ở các đường cong train/validation, loss train tiếp tục giảm trong khi validation chững lại và dao động quanh mức tốt nhất. Đây là dấu hiệu mô hình bắt đầu khớp thêm vào train mà không cải thiện khả năng tổng quát hóa; không xem epoch tốt nhất là bằng chứng tự thân rằng đã overfit, mà dựa trên diễn biến train–validation.

## 7. Kiểm toán coverage, nguồn nhãn và lỗi

### 7.1 Độ phủ OpenAQ theo trạm

| Trạm | Train OpenAQ / giờ | Validation OpenAQ / giờ | Test OpenAQ / giờ | Gap OpenAQ dài nhất trong test |
|---|---:|---:|---:|---:|
| Lưu Quang Vũ | 3.526 / 7.072 (49,9%) | 336 / 1.515 (22,2%) | 122 / 1.517 (8,0%) | 213 giờ |
| Minh Khai | 1.069 / 7.072 (15,1%) | 313 / 1.515 (20,7%) | 363 / 1.517 (23,9%) | 108 giờ |
| Nguyễn Văn Cừ | 5.798 / 7.072 (82,0%) | 0 / 1.515 (0%) | 0 / 1.517 (0%) | 1.517 giờ |
| Nhân Chính | 6.709 / 7.072 (94,9%) | 1.469 / 1.515 (97,0%) | 1.374 / 1.517 (90,6%) | 95 giờ |
| ĐHBK | 6.615 / 7.072 (93,5%) | 1.350 / 1.515 (89,1%) | 1.269 / 1.517 (83,7%) | 160 giờ |
| OceanPark | 5.933 / 7.072 (83,9%) | 1.511 / 1.515 (99,7%) | 1.387 / 1.517 (91,4%) | 95 giờ |

Test có 9.102 target mixed: 4.515 OpenAQ, 4.510 OpenWeather và 77 CAMS. Vì vậy metric mixed là độ khớp với nhiều nguồn nhãn khác nhau, không phải metric đo tại trạm. Nguyễn Văn Cừ không có OpenAQ target trong validation/test; Lưu Quang Vũ và Minh Khai có coverage thấp. Kết quả tổng hợp OpenAQ chủ yếu phản ánh Nhân Chính, ĐHBK và OceanPark.

Trong các parquet hiện có, không có duplicate station-hour và các split không còn giá trị PM sentinel âm. Bảng nguồn thay thế `hourly_hanoi_extended`/`hourly_hanoi_new` không bổ sung giờ PM2.5 hợp lệ mới; có hai giá trị khác nhau tại Nhân Chính và ĐHBK lúc 25/10/2026 00:00. Thiếu metadata phiên bản/aggregation để xác định giá trị nào đúng, nên không tự merge hay ghi đè.

### 7.2 Provenance và lỗi nồng độ cao

Kiểm toán xác nhận `pm25_train` khớp cột nguồn được đánh dấu: OpenAQ 39.144 dòng, OpenWeather 20.781 dòng và CAMS 642 dòng; không có mismatch. `pm25_next_source` cũng khớp nguồn của giờ kế tiếp trên 60.558 dòng được kiểm tra. Provenance được giữ lại trong dữ liệu và metric cần tiếp tục tách theo nguồn.

Trên 4.515 OpenAQ test target, 791 target lớn hơn 55 và 108 target lớn hơn 100 µg/m³. N-BEATS có MAE **9,271** trong nhóm >55, bias **-2,720** và dự báo thấp hơn thực tế ở **61,4%** trường hợp; persistence cùng tập có MAE 12,261. Đây vẫn là hạn chế cần quan tâm nếu hướng tới cảnh báo đỉnh. Không nên xử lý bằng clipping trước khi xác minh dữ liệu và đánh giá riêng.

Giá trị cao nhất trong train là 681,85 µg/m³ tại Minh Khai ngày 16/05/2026 12:00. Chuỗi lân cận và OWM/CAMS không đồng thuận; đây là **ứng viên cần kiểm tra với dữ liệu cảm biến gốc/QC**, chưa đủ bằng chứng để tự kết luận là lỗi và xóa khỏi train.

Trong diagnostic của lần chạy V4 bổ sung, N-BEATS có MAE 9,160, bias −2,824 và dự báo thấp hơn thực tế ở 61,7% trong 791 target >55. Đây là artifact/run khác với số liệu phía trên (MAE 9,271; 61,4%), nên không gộp hai kết quả. Dù N-BEATS tốt hơn LSTM/TFT ở nhóm cao trong diagnostic, vẫn có xu hướng đánh thấp đỉnh; chưa có recall/false-negative theo ngưỡng cảnh báo để kết luận mức sẵn sàng vận hành.

#### Biểu đồ chẩn đoán V4 bổ sung

**MAE theo trạm:** so sánh B0 với LSTM, N-BEATS và TFT. Kết quả không đồng đều giữa các trạm; lợi ích nhỏ ở Lưu Quang Vũ và Minh Khai.

![MAE test theo trạm của B0 và các mô hình V4 trong run data_test_v4](./data_test_v4/mae_by_station.png)

**MAE theo giờ trong ngày:** sai số và mức cải thiện so với B0 thay đổi theo giờ.

![MAE test theo giờ trong ngày của B0 và các mô hình V4 trong run data_test_v4](./data_test_v4/mae_by_hour.png)

**Đường cong train/validation:** train MAE tiếp tục giảm trong khi validation MAE chững lại, dấu hiệu cần theo dõi về overfitting.

![Đường cong train và validation MAE của các mô hình V4 trong run data_test_v4](./data_test_v4/training_curves.png)

**Ví dụ dự báo:** 336 giờ hợp lệ cuối cùng tại OceanPark; biểu đồ minh họa mức độ bám theo quan trắc, không đại diện cho toàn bộ test set.

![Dự báo PM2.5 t+1 tại OceanPark của B0 và các mô hình V4 trong run data_test_v4](./data_test_v4/forecast_sample_timeseries.png)

Theo mức thay đổi so với persistence, mô hình chuỗi có thể kém B0 khi target gần như không đổi nhưng cải thiện khi biến động lớn; phần cải thiện vẫn để lại sai số đáng kể (N-BEATS MAE 12,284 khi thay đổi >10 µg/m³). Lưu Quang Vũ chỉ có 122 target OpenAQ test và lợi ích so với B0 rất nhỏ; Nguyễn Văn Cừ không có nhãn OpenAQ trong validation/test nên không thể kết luận hiệu năng tại đây. Khi gap OpenAQ vượt giới hạn fill, cửa sổ bị loại thay vì điền xa hoặc trộn nguồn.

### 7.3 Future holdout và giới hạn

Tất cả parquet hiện có kết thúc tại **25/11/2026 23:00**. Kỳ test hiện tại đã được dùng cho so sánh, ablation và chẩn đoán nên không còn là future holdout độc lập. Chưa thể xác nhận seq48 trên một giai đoạn tương lai cho đến khi có dữ liệu mới và đóng băng cấu hình trước khi chấm.

Một số rolling-origin/seed checks trước đây được thực hiện trên split `data_test`; chúng là kiểm tra bổ sung, không thay thế backtest rolling-origin được tái lập riêng trên `data_test_v2`.

## 8. Kết luận và công việc tiếp theo

### Đã hoàn thành

- Làm sạch 57 sentinel trước khi tạo `data_test_v2`; kiểm tra dữ liệu hợp lệ, provenance nhãn và ranh giới thời gian.
- Huấn luyện LSTM/N-BEATS/TFT và báo cáo metric mixed tách khỏi OpenAQ-only.
- Ablation source-aware các feature sets `pm_only`, `pm_era5`, `pm_cams`, `all` trên matched OpenAQ target.
- Thử seq48 qua ba seed, thử Huber seq24, ghép cùng target rows và bootstrap theo ngày.
- Kiểm toán coverage/gap theo trạm, metric theo nguồn/dải nồng độ, đối chiếu các bảng raw thay thế.

## 9. Tệp kết quả liên quan

- Benchmark V4 ban đầu: [`metrics_test.csv`](./metrics_test.csv), [`metrics_by_station.csv`](./metrics_by_station.csv), [`metrics_by_season.csv`](./metrics_by_season.csv)
- Độ ổn định seed và lỗi chi tiết: [`seed_summary.csv`](./data_test_v4/seed_summary.csv), [`paired_block_bootstrap.csv`](./data_test_v4/paired_block_bootstrap.csv), [`post_training_diagnostics.md`](./data_test_v4/post_training_diagnostics.md)
- Ablation feature matched OpenAQ: [`pm25_source_feature_ablation.csv`](./pm25_source_feature_ablation.csv), artifacts tại [`ablation_pm25_signal/`](./ablation_pm25_signal/)
- Tối ưu seq24/seq48 và loss: [`optimization_report.md`](./sequence_optimization/data_test_v2/optimization_report.md), [`matched_test_comparison.csv`](./sequence_optimization/data_test_v2/matched_test_comparison.csv)
- Kiểm toán nguồn/coverage/gap: [`data_quality_audit.md`](./data_quality_audit/data_quality_audit.md), [`station_source_coverage.csv`](./data_quality_audit/station_source_coverage.csv), [`openaq_gap_streaks.csv`](./data_quality_audit/openaq_gap_streaks.csv)
- Sai số test theo nguồn và nồng độ: [`test_errors_by_source_and_band.csv`](./data_quality_audit/test_errors_by_source_and_band.csv)
- Split metadata: [`split_summary.json`](../../data_test_v2/split_summary.json)
