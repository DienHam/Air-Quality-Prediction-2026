# Train 6 trạm + probe OpenWeather Hà Nội

## File train

- `data/interim/hourly_train_six.parquet`
- Nhãn: `pm25_train` = OpenAQ nếu có, không thì OpenWeather, còn lại CAMS
- Cột nguồn: `pm25_source`

| Trạm | OpenAQ | Train (sau bù) | Số giờ OWM | ≥60% |
| --- | ---: | ---: | ---: | --- |
| Minh Khai | 17.3% | 100.0% | 8133 | yes |
| Luu Quang Vu | 40.0% | 100.0% | 5866 | yes |
| Nguyen Van Cu | 57.4% | 100.0% | 4145 | yes |
| Nhan Chinh | 94.5% | 100.0% | 537 | yes |
| DHBK | 91.4% | 100.0% | 831 | yes |
| OceanPark | 87.4% | 100.0% | 1269 | yes |

- Tổng dòng: **60624** · model_v1_ok: **60474**
- Nguồn: `{'openaq': 39201, 'openweather': 20781, 'cams_openmeteo': 642}`

## OpenWeather còn trạm nào khác?

- API **không có danh sách trạm** — chỉ trả AQ theo `lat/lon` (lưới mô hình).
- Đã probe **20** điểm Hà Nội (6 OpenAQ + 14 điểm thêm).
- Số giá trị PM2.5 **khác nhau** cùng lúc: **5** (nếu trùng hết với điểm gần → cùng ô lưới).

| Điểm thêm | PM2.5 | Gần nhất trong 6 trạm | Khoảng cách | Δ PM2.5 | Trùng ô? |
| --- | ---: | --- | ---: | ---: | --- |
| Hoan Kiem | 37.7 | DHBK | 2.893 km | 0.0 | yes |
| Ba Dinh | 37.7 | Luu Quang Vu | 2.546 km | 3.6 | no |
| Cau Giay | 34.1 | Luu Quang Vu | 2.527 km | 0.0 | yes |
| Ha Dong | 35.68 | Nhan Chinh | 3.966 km | 1.58 | no |
| Long Bien | 37.7 | Nguyen Van Cu | 0.55 km | 0.0 | yes |
| Pham Van Dong | 34.1 | Minh Khai | 4.34 km | 0.0 | yes |
| Tay Mo | 34.1 | Minh Khai | 4.216 km | 0.0 | yes |
| My Dinh | 34.1 | Nhan Chinh | 3.358 km | 0.0 | yes |
| Hang Dau | 37.7 | DHBK | 3.636 km | 0.0 | yes |
| Kim Lien | 37.7 | DHBK | 0.582 km | 0.0 | yes |
| Thanh Cong | 37.7 | Luu Quang Vu | 1.616 km | 3.6 | no |
| Hoang Mai | 38.49 | DHBK | 2.32 km | 0.79 | no |
| Soc Son | 36.92 | Nguyen Van Cu | 25.932 km | -0.78 | no |
| Gia Lam | 37.7 | Nguyen Van Cu | 0.325 km | 0.0 | yes |

Kết luận: không có “trạm OpenWeather” mới ngoài việc **gọi thêm tọa độ**. Muốn điểm khác (Hoàn Kiếm, Mỹ Đình, …) chỉ cần query lat/lon — vẫn là model, không phải cảm biến mới.
