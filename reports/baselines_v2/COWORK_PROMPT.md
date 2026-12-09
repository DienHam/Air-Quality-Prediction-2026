# Prompt cho Claude Cowork: viết phần báo cáo Baseline

> Cách dùng: mở Claude Cowork, cho phép truy cập thư mục `reports/baselines_v2` (thư mục chứa file này), rồi dán toàn bộ phần dưới đường kẻ vào ô chat.

---

Bạn viết giúp mình **phần "Baseline" trong báo cáo đồ án** (tiếng Việt). Đồ án: dự báo nồng độ bụi mịn PM2.5 ở **giờ tiếp theo (t+1)** tại các trạm quan trắc ở Hà Nội. Phần của mình là 3 baseline B0, B1, B2. Đây là mốc mà các mô hình của nhóm (V1 hồi quy tuyến tính, V2 LightGBM, XGBoost/CatBoost, V4 LSTM/TFT/N-BEATS) phải vượt qua thì mới có ý nghĩa.

## Nguồn dữ liệu bạn được dùng

Tất cả nằm trong thư mục mình đã cho bạn truy cập:

- `REPORT_PACK.md`: **nguồn chính**. Chứa định nghĩa bài toán, đặc điểm dữ liệu, các bước làm sạch, toàn bộ bảng kết quả, phân tích lỗi, và mục 6 "Các quan sát đã kiểm chứng bằng số".
- Các file `.csv`: số liệu chi tiết của từng bảng (`sweep_valid.csv`, `sweep_test_check.csv`, `metrics_final.csv`, `test_by_*.csv`, `test_worst_cases.csv`, `test_spikes_ge40.csv`, `timing.csv`).
- `facts.json`: cùng số liệu ở dạng máy đọc.
- `figures/`: 5 hình đã vẽ sẵn:
  - `data_profile.png`: phân bố, chu kỳ ngày, tự tương quan, theo tháng.
  - `valid_sweep.png`: MAE theo tham số.
  - `test_error_breakdown.png`: sai số theo độ biến động và theo giờ.
  - `test_timeseries_nhanchinh.png`, `test_timeseries_dhbk.png`: chuỗi 10 ngày test.

## Quy tắc bắt buộc về số liệu

1. **Chỉ dùng con số có trong `REPORT_PACK.md` hoặc các file CSV.** Không tự tính thêm, không làm tròn khác đi, không bịa số. Nếu cần một con số mà không có, ghi `[CẦN SỐ: ...]` để mình bổ sung.
2. **Baseline không huấn luyện.** Không có epoch, learning rate, batch size, optimizer, seed. Tuyệt đối không bịa những thứ này. "Tham số" của baseline chỉ là cách nhìn lại quá khứ: độ trễ của B1, cửa sổ k của trung bình trượt, hệ số alpha của EWMA. Phần thử nghiệm tham số phải trình bày đúng những thứ đó (mục 3 của REPORT_PACK).
3. Kết quả chính là **tập TEST, 3 trạm OpenAQ** (mục 4.1). Kết quả 6 trạm và chuỗi bù (ablation) chỉ là phụ, phải nói rõ là phụ.
4. Tham số được chọn trên **VALID**. Kết quả test chỉ để báo cáo. Bảng 3.2 (kiểm tra trên test) là để xem lựa chọn có đứng vững hay không, **không phải** để chọn tham số.
5. Khi so sánh các mô hình, nói rõ là so trên cùng tập hàng. Mục 4 và mục 5 có số hàng khác nhau (3.430 và 3.614), giải thích ngắn vì sao (đã ghi trong REPORT_PACK).

## Yêu cầu của nhóm (làm đúng 5 điểm này)

1. **Văn phong:** viết thẳng, súc tích, tập trung vào logic thuật toán. Không dài dòng, không dùng từ sáo rỗng. Không mở bài kiểu "Trong bối cảnh…", "Có thể thấy rằng…", "Nhìn chung…", "đóng vai trò quan trọng", "không chỉ… mà còn…". Mỗi câu phải chứa một ý hoặc một con số. Ưu tiên câu ngắn, chủ ngữ rõ.
2. **Dữ liệu và môi trường chạy (Setup), làm kỹ, đừng bỏ qua tiền xử lý:**
   - Dữ liệu đầu vào có đặc điểm gì. Dùng mục 2.2 của REPORT_PACK:
     - Lệch phải: skew 1.86, đỉnh ô nhiễm hiếm.
     - Thiếu dữ liệu không đều giữa các trạm: độ phủ từ 0.17 đến 0.94.
     - Có mã lỗi −9999 và các giờ đọc bằng 0.
     - Tự tương quan rất cao ở độ trễ 1 giờ, có chu kỳ ngày và chu kỳ mùa.
     - Nhãn bị trộn nguồn nếu dùng chuỗi bù.
   - Đã làm sạch và biến đổi gì (mục 2.3), **và tại sao chọn cách đó**:
     - Vì sao bỏ hẳn 57 giờ −9999 thay vì bù.
     - Vì sao không nội suy nhãn.
     - Vì sao tra lag theo mốc thời gian.
     - Vì sao chỉ chấm trên giờ OpenAQ thật.
     - Vì sao chia theo thời gian, không chia ngẫu nhiên.
     - Vì sao cửa sổ trung bình phải đủ k giờ.
   - Môi trường: CPU laptop, không GPU, phiên bản thư viện, lệnh chạy, mã hash dữ liệu (mục 7).
3. **Quá trình thử tham số, không chỉ đưa cấu hình cuối:**
   - Đã thử những gì: B1 có 4 biến thể độ trễ; MA thử k = 2, 3, 4, 6, 12, 24; EWMA thử alpha = 0.3, 0.5, 0.7, 0.9.
   - Khi đổi tham số thì MAE thay đổi ra sao. Dùng bảng 3 và hình `valid_sweep.png`.
   - Vì sao chốt cấu hình cuối, và nói thẳng trường hợp lựa chọn trên valid **không đứng vững** trên test: B1 trung bình 7 ngày tốt nhất trên valid nhưng tụt hạng trên test. Từ đó giải thích vì sao giữ B1 = PM2.5(t−23) theo đúng định nghĩa.
4. **Ý nghĩa của số liệu (phần quan trọng nhất).** Không chỉ chép bảng. Trả lời được:
   - Vì sao B0 mạnh. Liên hệ tự tương quan 0.959 ở độ trễ 1 giờ, và việc MAE của B0 chính bằng mức thay đổi trung bình giờ-sang-giờ.
   - Vì sao làm mượt (MA, EWMA) lại tệ hơn ở chân trời 1 giờ. MAE giảm đều khi alpha tiến về 1, tức là càng giống B0 càng tốt.
   - B1 thua xa về tổng thể nhưng thắng B0 khi PM2.5 nhảy > 20 µg/m³. Điều đó nói gì: chu kỳ ngày mang thông tin mà B0 không có, và gợi ý gì cho V1/V2 (đặc trưng lag23/lag24).
   - Đánh đổi giữa các baseline: độ chính xác lúc ổn định so với lúc biến động, và bias khi PM tăng hay giảm (trễ pha).
   - **Chỉ số nào quyết định trong bài toán này:**
     - MAE cho đánh giá chung.
     - RMSE và MAE ở giờ ≥ 50 µg/m³, vì cảnh báo ô nhiễm quan trọng nhất ở đỉnh.
     - Thời gian chạy gần như bằng 0 nên không phải tiêu chí phân biệt.
   - Vì sao điểm trên chuỗi bù "đẹp giả" (4.98 so với 7.52), và vì sao nhóm phải chấm trên số đo thật.
   - Kết luận cho nhóm: mô hình nào muốn có ý nghĩa phải có skill > 0 so với B0 trên **cùng** tập test 3 trạm OpenAQ.
5. **Phân tích trường hợp lỗi (edge cases):**
   - Lỗi tập trung ở giờ PM2.5 đổi đột ngột. Dùng bảng 5.1, 5.2, 5.7.
   - Các lỗi lớn nhất rơi vào ban đêm hoặc sáng sớm, lớp biên thấp, không mưa. Nêu số trung vị lớp biên 212 m so với 415 m.
   - Trạm DHBK sai gần gấp đôi Nhân Chính vì chuỗi "giật" hơn và độ phủ test thấp hơn.
   - Sai số tăng theo mức ô nhiễm.
   - Có các bước nhảy ≥ 40 µg/m³ trong 1 giờ và các giờ đọc bằng 0, có thể do lỗi cảm biến. Chỉ nói "có thể", vì chưa kiểm chứng nguyên nhân.
   - Với mỗi nhóm lỗi, giải thích nguyên nhân dựa trên cơ chế của thuật toán (B0 luôn trễ một nhịp, MA trễ nhiều hơn), không phỏng đoán ngoài dữ liệu.

## Cấu trúc đầu ra

Viết thành các mục:

1. Mục tiêu và định nghĩa baseline: công thức B0, B1, B2, biến thể EWMA, vai trò làm mốc.
2. Dữ liệu và tiền xử lý: đặc điểm, làm sạch, lý do, cách chia dữ liệu, quy tắc chấm điểm.
3. Thiết lập thực nghiệm và môi trường chạy.
4. Thử nghiệm tham số và lựa chọn cấu hình.
5. Kết quả và phân tích ý nghĩa.
6. Phân tích lỗi.
7. Kết luận và hàm ý cho các mô hình sau. Ngắn: 3–5 gạch đầu dòng.

Yêu cầu trình bày:

- Dùng **bảng** cho số liệu. Tối đa khoảng 6 bảng, chọn bảng có ý nghĩa nhất, không chép hết. Chèn **hình** từ `figures/` ở đúng chỗ, mỗi hình có chú thích 1 câu nói hình cho thấy điều gì.
- Độ dài khoảng 4–6 trang A4. Ngắn mà đủ ý thì tốt hơn dài.
- Đơn vị luôn là µg/m³. Tên trạm viết có dấu: Nhân Chính, Đại học Bách khoa (ĐHBK), Ocean Park, Lưu Quang Vũ, Minh Khai, Nguyễn Văn Cừ.
- Xuất 2 file vào thư mục này:
  - `bao_cao_baseline.docx`: có bảng và hình.
  - `bao_cao_baseline.md`: cùng nội dung, để mình sửa nhanh.

## Trước khi trả file, tự kiểm tra

- Mỗi con số trong báo cáo đều tìm được trong REPORT_PACK.md hoặc CSV.
- Không có từ nào về epoch, learning rate, batch size.
- Mỗi đoạn trong phần 5 và 6 trả lời được câu "con số này nói lên điều gì".
- Đọc lại và cắt mọi câu không mang thông tin.

Cuối cùng, liệt kê cho mình các chỗ bạn còn phân vân hoặc đã đánh dấu `[CẦN SỐ: ...]`.
