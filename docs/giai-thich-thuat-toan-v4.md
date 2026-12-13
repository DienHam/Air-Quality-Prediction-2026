# Các thuật toán dự báo trong V4

Pipeline hiện hỗ trợ hai mô hình hồi tiếp để dự báo PM2.5 một giờ tiếp theo:

- LSTM
- GRU

Các phần mô tả N-BEATS/TFT phía dưới là tài liệu lịch sử của các thử nghiệm trước đây; pipeline hiện không train hoặc xuất checkpoint cho hai kiến trúc này.

Mã triển khai nằm trong [`scripts/seq_models.py`](../scripts/seq_models.py), quy trình huấn luyện nằm trong [`scripts/train_sequence.py`](../scripts/train_sequence.py), và mã tạo dữ liệu chuỗi nằm trong [`scripts/seq_data.py`](../scripts/seq_data.py).

## 1. Mục tiêu dự báo

Với mỗi trạm quan trắc, mô hình nhận một cửa sổ chuỗi có độ dài \(L\):

\[
X_t = [x_{t-L+1}, x_{t-L+2}, ..., x_t]
\]

Khi không có tùy chọn khác, độ dài cửa sổ mặc định là \(L=24\) giờ. Cửa sổ có thể chứa:

- PM2.5
- Weather và feature từ ERA5
- Feature suy diễn từ CAMS
- Feature thời gian
- Các feature khác đã được cấu hình bởi `--feature-set`

Mục tiêu là dự báo:

\[
\hat y_{t+1} = \widehat{\text{PM2.5}}_{t+1}
\]

Theo mặc định, cả hai mô hình dự đoán theo residual:

\[
\hat y_{t+1} = y_t + \Delta_t
\]

Trong đó \(y_t\) là giá trị PM2.5 tại thời điểm hiện tại. Đây là baseline persistence:

\[
B_0 = y_t
\]

Mô hình học \(\Delta_t\), tức sự thay đổi dự kiến so với giờ hiện tại, thay vì học trực tiếp giá trị PM2.5 tuyệt đối.

Tất cả dự đoán đều được chặn:

\[
\hat y_{t+1}^{\text{final}} = \max(0,\hat y_{t+1})
\]

## 2. LSTMForecaster

LSTM sử dụng bộ nhớ dài-ngắn để học các phụ thuộc theo thời gian.

### 2.1. Cấu trúc

Với mỗi bước thời gian \(i\), mã sau ghép feature quan trắc với station embedding:

\[
z_i = [x_i; e_s]
\]

Trong đó:

- \(x_i\): vector feature tại giờ \(i\)
- \(e_s\): station embedding của trạm \(s\)

Hai lớp LSTM xử lý cửa sổ chuỗi:

\[
h_t = \operatorname{LSTM}(z_{t-L+1}, ..., z_t)
\]

Chỉ trạng thái cuối cùng của chuỗi được truyền qua prediction head:

\[
q = h_t
\]

\[
q' = \operatorname{LayerNorm}(q)
\]

\[
\Delta_t = W_2(\operatorname{GELU}(W_1(\operatorname{Dropout}(q'))))
\]

Kết quả cuối:

\[
\hat y_{t+1} = y_t + \Delta_t
\]

### 2.2. Cấu hình mặc định

- Hidden dimension: 64
- Số lớp LSTM: 2
- Station embedding: 8 chiều
- Dropout: 0.2
- Hai lớp linear trong prediction head:
  - \(64 \rightarrow 32\)
  - \(32 \rightarrow 1\)
- Dùng residual từ baseline \(B_0\)

### 2.3. Khi nào phù hợp

LSTM phù hợp khi dữ liệu có chuỗi liên tục và quan hệ thời gian chủ yếu mang tính tuần tự. Ưu điểm của mô hình là cấu trúc đơn giản, dễ huấn luyện và ít tham số hơn TFT.

Hạn chế là LSTM có thể khó ghi nhớ phụ thuộc rất dài trong cửa sổ 24–48 giờ.

### 2.4. GRUForecaster

GRU xử lý chuỗi hồi tiếp tương tự LSTM nhưng gộp trạng thái cell vào hidden state, dùng cổng cập nhật và reset thay vì cấu trúc cell riêng. Trong pipeline, GRU giữ cùng station embedding, prediction head, residual từ B0 và các tham số hidden dimension/số lớp/dropout để so sánh trên cùng dữ liệu.

Chọn kiến trúc qua `--models gru`; có thể train đồng thời với LSTM bằng `--models lstm gru`. Kết quả nên được so sánh trên cùng split, seed và metric; GRU ít cổng hơn nhưng không mặc định đảm bảo dự báo chính xác hơn hoặc train nhanh hơn trên mọi cấu hình.

## 3. N-BEATSForecaster

N-BEATS là mô hình feed-forward học từ toàn bộ cửa sổ đã flatten thay vì duyệt từng bước bằng LSTM.

### 3.1. Flatten cửa sổ

Chuỗi đầu vào được biến đổi thành vector:

\[
r_0 = \operatorname{Concat}
\left(
\operatorname{Flatten}(X_t),
e_s
\right)
\]

Vector này chứa toàn bộ:

- Giá trị feature trong cửa sổ
- Feature theo từng giờ
- Thông tin trạm

### 3.2. Doubly residual stack

Mô hình gồm nhiều block N-BEATS. Với block thứ \(i\):

\[
b_i, f_i = \operatorname{Block}(r_i)
\]

Trong đó:

- \(b_i\): backcast, phần chuỗi residual mà block muốn loại bỏ
- \(f_i\): forecast, phần dự báo do block đóng góp

Residual được cập nhật:

\[
r_{i+1}=r_i-b_i
\]

Dự báo residual của toàn stack là tổng các forecast:

\[
F=\sum_{i=1}^{N}f_i
\]

Công thức dự báo cuối:

\[
\hat y_{t+1}=y_t+F
\]

Mỗi block gồm các lớp linear kết hợp:

- GELU
- Dropout
- Hai đầu ra theta:
  - theta backcast
  - theta forecast

### 3.3. Cấu hình mặc định

- Số block: 4
- Hidden dimension: 128
- Theta dimension: 32
- Station embedding: 8 chiều
- Dropout: 0.15
- Dùng residual từ baseline \(B_0\)

### 3.4. Khi nào phù hợp

N-BEATS phù hợp với dữ liệu dạng chuỗi đã biết độ dài cố định. Việc flatten toàn bộ cửa sổ giúp mô hình nhìn đồng thời mọi giờ và mọi feature trong cửa sổ.

Hạn chế là flatten làm chiều đầu vào tăng theo:

\[
L \times F
\]

Trong đó:

- \(L\): độ dài cửa sổ
- \(F\): số feature

Khi \(L\) hoặc \(F\) lớn, số tham số và chi phí tính toán có thể tăng nhanh.

## 4. TFTForecaster rút gọn

TFT kết hợp:

- Variable Selection Network
- GRN
- LSTM
- Causal self-attention
- Station embedding

Phiên bản V4 là phiên bản compact.

### 4.1. Gated Residual Network

GRN dùng skip connection và gating để điều chỉnh lượng thông tin truyền qua:

\[
r = W_sx
\]

\[
h = \operatorname{ELU}(W_1x+c)
\]

\[
h' = \operatorname{Dropout}(W_2h)
\]

\[
g = \sigma(W_g h')
\]

\[
\operatorname{GRN}(x)=\operatorname{LayerNorm}(r+g\odot h')
\]

- `skip` cho phép giữ thông tin gốc.
- gate \(\sigma(W_g h')\) quyết định thông tin nào được truyền tiếp.
- \(\odot\) là nhân từng phần tử.

Nếu có context của trạm, thông tin context được cộng vào \(h\).

### 4.2. Variable Selection Network

Với mỗi feature \(f\), TFT tạo biểu diễn riêng:

\[
z_{t,f}=\operatorname{GRN}(W_fx_{t,f}+b_f)
\]

Sau đó, mạng trọng số tính trọng số chọn feature:

\[
\alpha_t=
\operatorname{Softmax}
\left(
\operatorname{GRN}
\left(
\operatorname{Flatten}(z_t),
e_s
\right)
\right)
\]

Biểu diễn cuối của mỗi thời điểm là:

\[
z_t'=\sum_{f=1}^{F}\alpha_{t,f}z_{t,f}
\]

Như vậy, TFT có thể học:

- Feature nào quan trọng tại mỗi thời điểm
- Feature nào ít đóng góp hơn
- Sự thay đổi vai trò của feature theo trạm

### 4.3. LSTM temporal encoder

Biểu diễn đã chọn biến được đưa qua một lớp LSTM:

\[
H=\operatorname{LSTM}(z_1',...,z_L')
\]

Hidden và cell state ban đầu được tạo từ station embedding.

Kết quả LSTM được kết hợp theo gating:

\[
T=\operatorname{LayerNorm}
\left(
z'+
\sigma(W_gH)\odot H
\right)
\]

Bước này vừa giữ LSTM path vừa giữ thông tin trực tiếp từ VSN.

### 4.4. Causal self-attention

Sau LSTM, TFT dùng multi-head self-attention:

\[
\operatorname{Attention}(Q,K,V)
=
\operatorname{Softmax}
\left(
\frac{QK^\top}{\sqrt d}
\right)V
\]

Attention là **causal**:

- Giờ \(\tau\) chỉ nhìn \(\tau\) và các giờ trước đó
- Giờ \(\tau\) không nhìn các giờ tương lai
- Mask phía trên đường chéo chính được loại khỏi attention

Phiên bản V4 dùng:

- 4 attention heads
- Embedding dimension 64
- Dropout 0.15

Attention được kết hợp với residual và gate:

\[
T' =
\operatorname{LayerNorm}
\left(
T+
\sigma(W_aA)\odot A
\right)
\]

Trong đó \(A\) là kết quả causal attention.

### 4.5. Prediction head

Mô hình lấy biểu diễn tại giờ cuối cùng:

\[
r_t=T'_t
\]

Sau đó kết hợp \(r_t\) với station context bằng GRN:

\[
u=\operatorname{GRN}(r_t,e_s)
\]

Cuối cùng:

\[
\Delta_t=W_o u
\]

\[
\hat y_{t+1}=y_t+\Delta_t
\]

### 4.6. Khi nào phù hợp

TFT phù hợp khi:

- Có nhiều feature đầu vào
- Quan hệ feature thay đổi theo thời gian
- Cần mô hình có cơ chế chọn feature
- Cần vừa học temporal pattern bằng LSTM vừa học tương quan toàn chuỗi bằng attention

TFT phức tạp nhất trong ba mô hình và thường cần nhiều dữ liệu hơn để huấn luyện ổn định.

## 5. Tham số huấn luyện chung

Tất cả mô hình trong V4 dùng quy trình huấn luyện tương tự.

### 5.1. Optimizer

- Optimizer: AdamW
- Learning rate mặc định: \(10^{-3}\)
- Weight decay: \(10^{-4}\)

### 5.2. Loss

Loss mặc định là MAE:

\[
L_{\text{MAE}}
=
\frac1N\sum_i
\left|
y_i-\hat y_i
\right|
\]

Có thể đổi sang Huber loss:

\[
L_\delta(e)
=
\begin{cases}
\frac12e^2, & |e|\leq\delta\\
\delta\left(|e|-\frac12\delta\right), & |e|>\delta
\end{cases}
\]

V4 dùng \(\delta=5.0\).

### 5.3. Batch và epoch

- Batch size mặc định: 256
- Số epoch tối đa: 40
- Early stopping patience: 8 epoch
- Gradient clipping: norm tối đa 1.0 mặc định; có thể chỉnh bằng `--grad-clip-norm`
- Learning-rate scheduler:
  - ReduceLROnPlateau
  - Factor: 0.5
  - Patience: 3

### 5.4. Early stopping

Mô hình lưu state tại epoch có validation MAE tốt nhất.

Với mixed dataset:

- Validation MAE được tính trên subset OpenAQ nếu subset tồn tại
- Sample weight trên train:
  - OpenAQ: 1.0
  - non-OpenAQ: 0.25 mặc định

Mặc định:

\[
w_i=
\begin{cases}
1.0,& \text{target thuộc OpenAQ}\\
0.25,& \text{target không thuộc OpenAQ}
\end{cases}
\]

### 5.5. Tham số ảnh hưởng đến kết quả như thế nào?

Các hướng dưới đây là xu hướng thường gặp, không phải bảo đảm MAE sẽ tăng hoặc giảm. Tác động phụ thuộc dữ liệu, split thời gian, trạm và seed. Nên so sánh trên cùng split, giữ nguyên các tham số khác và chọn bằng validation; chỉ dùng test để đánh giá cuối cùng.

| Tham số | Ảnh hưởng thường gặp | Rủi ro khi đặt quá thấp / quá cao |
|---|---|---|
| `--seq-len` | Cửa sổ dài hơn cung cấp thêm lịch sử, có thể giúp nhận ra chu kỳ và xu hướng chậm. | Quá ngắn có thể bỏ mất ngữ cảnh; quá dài tăng chi phí/tính phức tạp, làm giảm số cửa sổ hợp lệ khi dữ liệu thiếu và có thể đưa thêm thông tin cũ không hữu ích. Với N-BEATS, kích thước đầu vào tăng trực tiếp theo `seq_len × số feature`. |
| `--feature-set` | Thêm weather/CAMS/lịch có thể giúp dự báo khi các feature có tín hiệu bổ sung và sẵn có tại thời điểm dự báo. | Thêm feature nhiễu hoặc thiếu ổn định có thể làm tăng overfit và giảm độ phủ do cửa sổ không hợp lệ. Không chỉ so sánh MAE: kiểm tra số mẫu, nguồn dữ liệu, tính sẵn có tại thời điểm dự báo và leakage. |
| `--hidden-dim` | Tăng năng lực biểu diễn của LSTM. | Quá nhỏ dễ underfit; quá lớn tăng thời gian, bộ nhớ và nguy cơ overfit. Nên tăng dần và xem khoảng cách train–validation MAE. |
| `--num-layers` | Tăng độ sâu recurrence để học phụ thuộc dài hơn. | Có thể hội tụ chậm và overfit nhiều hơn; dropout trong LSTM được dùng chủ yếu khi số lớp lớn hơn 1. |
| `--station-emb-dim` | Tăng năng lực phân biệt trạm trong mô hình chung. | Embedding quá lớn có thể ghi nhớ đặc trưng trạm trong train và giảm tổng quát hóa. |
| `--dropout` | Dropout cao hơn regularize mạnh hơn, thường hữu ích khi train tốt nhưng validation kém. | Quá thấp có thể overfit; quá cao có thể khiến mô hình không học đủ và làm train lẫn validation kém. |
| `--lr` | Quyết định độ lớn bước cập nhật trọng số và tốc độ hội tụ. | Quá cao có thể làm loss dao động hoặc không hội tụ; quá thấp có thể học chậm, chưa đạt nghiệm tốt trong số epoch cho phép. Scheduler tự giảm learning rate khi validation MAE chững lại. |
| `--weight-decay` | AdamW dùng tham số này để regularize trọng số; tăng nhẹ có thể cải thiện tổng quát hóa. | Quá thấp có thể để mô hình overfit; quá cao có thể làm trọng số bị ép nhỏ và gây underfit. |
| `--batch-size` | Batch lớn thường làm gradient ổn định hơn và giảm số bước cập nhật mỗi epoch; batch nhỏ cập nhật thường xuyên hơn. | Batch quá lớn có thể cần thêm bộ nhớ và đôi khi tổng quát hóa kém; batch quá nhỏ làm gradient nhiễu, thời gian huấn luyện khó đoán hơn. Thay đổi batch size cũng làm thay đổi số lần optimizer cập nhật trong mỗi epoch. |
| `--loss` | `mae` tối ưu trực tiếp sai số tuyệt đối; `huber` dùng bình phương sai số nhỏ và tuyến tính với sai số lớn. | Hai loss có thể chọn checkpoint khác nhau. Huber trơn quanh 0 nhưng không tối ưu trực tiếp MAE; với sai số lớn, ảnh hưởng còn phụ thuộc `delta` và đơn vị target. Chọn theo metric mục tiêu và kiểm tra trên validation. |
| `--epochs`, `--patience` | Epoch là giới hạn train; patience quyết định số epoch không cải thiện validation MAE trước khi dừng. | Giới hạn/patience quá thấp có thể dừng trước khi hội tụ; quá cao tăng thời gian huấn luyện. Checkpoint được lưu theo validation MAE tốt nhất, không nhất thiết là epoch cuối; chọn checkpoint trên tập validation quá nhiều lần cũng có thể khiến quyết định tuning khớp với validation. |
| `--owm-weight` | Trên `mixed_six`, đặt trọng số tương đối của target không phải OpenAQ; mặc định 0.25 ưu tiên OpenAQ hơn. | Tăng trọng số có thể tận dụng thêm dữ liệu nhưng khiến mô hình chịu ảnh hưởng nhiều hơn từ nhãn nguồn khác; giảm về 0 làm các mẫu đó không đóng góp loss. Validation vẫn ưu tiên OpenAQ nếu có. |
| `--no-residual-b0` | Tắt residual khiến mô hình dự đoán PM2.5 trực tiếp thay vì dự đoán phần thay đổi so với PM2.5 hiện tại. | Bật residual giúp khai thác baseline persistence; nếu baseline hiện tại không đáng tin hoặc bị lệch nguồn, residual có thể hạn chế. Nên so sánh cả hai bằng cùng validation và kiểm tra từng trạm. |
| `--seed` | Khởi tạo trọng số và thứ tự batch khác nhau; kết quả phản ánh độ nhạy với ngẫu nhiên. | Một seed đơn lẻ có thể cho kết quả may rủi. Dùng nhiều seed để báo cáo trung bình và độ phân tán trước khi kết luận có cải thiện. |

#### Tham số kiến trúc riêng

Một số giá trị là hằng số trong mã hiện tại, **không có cờ CLI để chỉnh trực tiếp**. Chỉnh chúng cần thay đổi `build_sequence_model` hoặc class tương ứng trong `scripts/seq_models.py`.

| Mô hình | Tham số hiện tại | Ảnh hưởng nếu thay đổi |
|---|---|---|
| LSTM | 2 lớp; hidden size lấy từ `--hidden-dim` | Thêm lớp/hidden unit tăng khả năng học chuỗi nhưng tăng chi phí và nguy cơ overfit. |
| LSTM | 2 lớp; station embedding 8 chiều mặc định | Tăng `--num-layers` hoặc `--station-emb-dim` tăng năng lực mô hình nhưng cũng tăng chi phí và nguy cơ overfit. |

#### Cách đọc dấu hiệu khi tuning

- **Train MAE và validation MAE đều cao:** có thể mô hình chưa đủ năng lực, feature chưa có tín hiệu, cửa sổ chưa phù hợp hoặc chưa train đủ.
- **Train MAE thấp nhưng validation MAE cao:** có dấu hiệu overfit; thử giảm `hidden-dim`, tăng dropout/weight decay, hoặc đơn giản hóa feature.
- **Validation MAE dao động mạnh giữa seed:** dữ liệu có thể ít hoặc không đồng nhất; cần chạy nhiều seed và báo cáo độ phân tán.
- **MAE tổng giảm nhưng một số trạm/mùa tăng mạnh:** kiểm tra metric theo trạm và mùa; cải thiện trung bình có thể che khuất suy giảm ở nhóm cụ thể.
- **Mô hình chỉ nhỉnh hơn B0 rất ít:** so sánh mức chênh với độ biến thiên qua seed và độ phủ test; chưa nên kết luận mô hình tốt hơn chỉ từ một lần chạy.

### 5.6. Vì sao chọn các giá trị mặc định?

Các mặc định là **cấu hình khởi điểm cân bằng giữa khả năng học, chi phí và độ tin cậy của dữ liệu**, không phải tất cả đều đã được chứng minh là tối ưu qua tìm kiếm siêu tham số. Cần phân biệt lý do thiết kế với bằng chứng thực nghiệm:

| Mặc định | Lý do chọn | Mức độ xác nhận |
|---|---|---|
| Cửa sổ 24 giờ (`--seq-len 24`) | Bao phủ trọn một chu kỳ ngày, phù hợp dự báo ngắn hạn một giờ và thường giữ được nhiều cửa sổ hợp lệ hơn so với lịch sử dài. Đây là lựa chọn bảo thủ để làm mốc so sánh. | Có thử nghiệm so N-BEATS seq24 và seq48. Seq48 giảm MAE trung bình khoảng 1,7% trên 3 seed ở 3.741 target ghép, nhưng giảm độ phủ test 139 target; một seed có khoảng bootstrap bao gồm không cải thiện. Chưa đủ cơ sở để đổi mặc định. |
| Residual từ persistence B0 | Với horizon chỉ một giờ, PM2.5 hiện tại là mốc tự nhiên; mô hình chỉ cần học phần thay đổi \(\Delta\). Điều này giúp đặt bài toán dự báo học máy cạnh baseline persistence rõ ràng. | B0 được báo cáo làm baseline; chưa có ablation đầy đủ chứng minh residual luôn tốt hơn dự đoán trực tiếp cho cả ba kiến trúc. Có thể tắt bằng `--no-residual-b0` để kiểm nghiệm. |
| MAE (`--loss mae`) | MAE là metric chính được dùng để so sánh và chọn checkpoint, nên huấn luyện bằng MAE giúp objective gần với metric cần tối ưu. | Trong thử nghiệm N-BEATS seq24 hiện có, Huber không cải thiện MAE so với MAE. Đây là bằng chứng cho trường hợp thử đó, không chứng minh Huber không hữu ích ở mọi dữ liệu/mô hình. |
| OpenAQ được ưu tiên trong validation | Chất lượng nhãn OpenAQ là mục tiêu đánh giá chính; chọn checkpoint theo MAE OpenAQ giúp giảm lệch giữa tiêu chí chọn mô hình và metric báo cáo. | Được áp dụng trực tiếp trong pipeline khi validation có target OpenAQ. |
| non-OpenAQ weight = 0.25 (`--owm-weight`) | Giữ lại dữ liệu bổ sung trong mixed training nhưng cho ảnh hưởng thấp hơn nhãn OpenAQ, nhằm tránh xem nhãn nguồn khác có độ tin cậy tương đương. | Là lựa chọn trọng số thực dụng; chưa có sweep đầy đủ các giá trị để khẳng định 0.25 là tối ưu. |
| Hidden dimension 64; 2 lớp LSTM; station embedding 8 chiều | Giữ LSTM đủ năng lực với chi phí vừa phải để tuning trên cùng một split. | Là điểm khởi đầu kiến trúc trong mã; chưa có ablation chứng minh các số này tối ưu. |
| Dropout 0.2; weight decay \(10^{-4}\) | Dùng regularization ở mức vừa phải để hạn chế overfit khi dữ liệu theo trạm và cửa sổ hợp lệ có giới hạn. | Giá trị mặc định theo kinh nghiệm thiết lập mô hình; cần kiểm tra train–validation gap và chạy tuning nếu muốn tối ưu. |
| AdamW, learning rate \(10^{-3}\) | Cấu hình khởi đầu phổ biến, đơn giản; scheduler giảm learning rate khi validation MAE không còn cải thiện. Gradient clipping norm 1.0 giúp giới hạn bước gradient lớn, nhất là khi huấn luyện mạng hồi quy. | Không phải kết quả của một cuộc tìm kiếm learning rate/optimizer có hệ thống trong các thử nghiệm được ghi nhận. |
| Batch size 256; tối đa 40 epoch; patience 8 | Batch 256 là thỏa hiệp về số bước cập nhật và hiệu quả tính toán. Giới hạn epoch cùng early stopping tránh train không cần thiết; checkpoint tốt nhất được giữ lại. | Là giới hạn vận hành mặc định. Các lệnh thí nghiệm có thể dùng 30 epoch và patience 7; điều đó không thay đổi ý nghĩa của mặc định trong parser. |

Trong thí nghiệm tối ưu chuỗi đã ghi nhận, N-BEATS seq24 MAE đạt 5,946 trên tập OpenAQ ghép, so với persistence B0 là 8,018; đây là kết quả của một cấu hình/split cụ thể, không bảo đảm cùng mức cải thiện cho mọi seed, trạm hay giai đoạn tương lai. Báo cáo đầy đủ về seq24/seq48 và giới hạn độ phủ nằm tại [`optimization_report.md`](../reports/models/sequence_optimization/data_test_v2/optimization_report.md).

Vì vậy nên hiểu bộ mặc định là **baseline có chủ đích để chạy lại và so sánh công bằng**. Muốn tuyên bố một cấu hình tốt hơn, cần thử trên cùng split, giữ nguyên pipeline, chạy nhiều seed, so MAE trên cùng các target, kiểm tra độ phủ và chỉ dùng một future holdout chưa tham gia tuning để xác nhận cuối.

## 6. Cấu trúc dữ liệu chuỗi

Khi tạo mẫu huấn luyện, mã lấy cửa sổ:

\[
X_t =
x_{t-L+1:t}
\]

và target:

\[
y_t = x_{t+1,\text{PM2.5}}
\]

Mã yêu cầu:

- Target \(t+1\) hợp lệ
- PM2.5 đầu vào tại \(t\) hợp lệ
- Toàn bộ cửa sổ không có giá trị thiếu
- Khoảng cách \(t+1-t\) đúng bằng 1 giờ
- Feature không chứa:
  - NaN
  - Sentinel âm quá thấp
  - Giá trị vô hạn

Mỗi mẫu còn lưu:

- `station_idx`: chỉ số trạm
- `b0`: baseline persistence PM2.5 tại \(t\)
- `b1`: baseline seasonal theo lag 24 giờ
- `b2_3h`: rolling mean 3 giờ
- `b2_24h`: rolling mean 24 giờ
- `y_true`: PM2.5 thật tại \(t+1\)

## 7. Mô hình chuỗi được triển khai

| Mô hình | Cách xử lý chuỗi | Ưu điểm | Hạn chế |
|---|---|---|---|
| LSTM | Duyệt tuần tự từng giờ | Dễ hiểu, đơn giản, phù hợp chuỗi ngắn | Có thể khó học phụ thuộc dài |
| N-BEATS | Không train trong pipeline hiện tại | — | Loại khỏi luồng huấn luyện mới |
| TFT rút gọn | Không train trong pipeline hiện tại | — | Loại khỏi luồng huấn luyện mới |

## 8. Các baseline liên quan

V4 không thay thế các baseline mà được so sánh với:

### Persistence B0

\[
\hat y_{t+1}^{B_0}=y_t
\]

### Seasonal persistence B1

\[
\hat y_{t+1}^{B_1}=y_{t-23}
\]

Đây là giá trị PM2.5 cùng giờ một chu kỳ 24 giờ trước.

### Moving average

MA 3 giờ:

\[
\hat y_{t+1}^{MA3}
=
\frac1{3}\sum_{k=t-2}^{t}y_k
\]

MA 24 giờ:

\[
\hat y_{t+1}^{MA24}
=
\frac1{24}\sum_{k=t-23}^{t}y_k
\]

## 9. Lệnh huấn luyện ví dụ

Huấn luyện LSTM và GRU trên cùng split `data_test`:

```powershell
python scripts\train_sequence.py `
  --dataset mixed_six `
  --split-dir data_test `
  --models lstm gru `
  --feature-set all `
  --pm25-input-source mixed `
  --window-mode strict `
  --epochs 30 `
  --patience 7 `
  --batch-size 256 `
  --owm-weight 0.25 `
  --seed 42 `
  --models-dir models\data_test_v4 `
  --out-dir reports\models\data_test_v4
```

Huấn luyện chỉ PM2.5:

```powershell
python scripts\train_sequence.py `
  --dataset openaq `
  --models lstm `
  --feature-set pm_only `
  --seq-len 24 `
  --window-mode strict
```

## 10. Kết luận

Hai mô hình hồi tiếp đang hoạt động có cùng objective và baseline residual:

- LSTM dùng cổng input, forget và output để cập nhật hidden state và cell state.
- GRU dùng cổng update và reset, với kiến trúc trạng thái gọn hơn LSTM.
- N-BEATS và TFT không còn được train, benchmark hay xuất checkpoint trong pipeline mới.

So sánh kiến trúc trên validation MAE OpenAQ, sau đó mới đánh giá trên test. Cần xem MAE theo trạm, theo mùa, độ phủ test và độ ổn định qua nhiều seed.
