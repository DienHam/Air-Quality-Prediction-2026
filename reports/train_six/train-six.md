# Train 6 trạm + probe OpenWeather Hà Nội

## File train

- `data/interim/hourly_train_six.parquet`
- Nhãn: `pm25_train` = OpenAQ nếu có, không thì OpenWeather, còn lại CAMS
- Cột nguồn: `pm25_source`

| Trạm | OpenAQ | Train (sau bù) | Số giờ OWM | ≥60% |
| --- | ---: | ---: | ---: | --- |
| Minh Khai | 21.3% | 100.0% | 8176 | yes |
| Luu Quang Vu | 42.3% | 100.0% | 5908 | yes |
| Nguyen Van Cu | 53.8% | 100.0% | 4279 | yes |
| Nhan Chinh | 95.7% | 100.0% | 450 | yes |
| DHBK | 86.6% | 100.0% | 875 | yes |
| OceanPark | 87.7% | 100.0% | 1273 | yes |

- Tổng dòng: **64800** · model_v1_ok: **64650**
- Nguồn: `{'openaq': 41841, 'openweather': 20961, 'cams_openmeteo': 1998}`

## OpenWeather còn trạm nào khác?

- API **không có danh sách trạm** — chỉ trả AQ theo `lat/lon` (lưới mô hình).
- Đã probe **20** điểm Hà Nội (6 OpenAQ + 14 điểm thêm).
- Số giá trị PM2.5 **khác nhau** cùng lúc: **5** (nếu trùng hết với điểm gần → cùng ô lưới).

| Điểm thêm | PM2.5 | Gần nhất trong 6 trạm | Khoảng cách | Δ PM2.5 | Trùng ô? |
| --- | ---: | --- | ---: | ---: | --- |
| Hoan Kiem | 91.44 | DHBK | 2.893 km | 0.0 | yes |
| Ba Dinh | 91.44 | Luu Quang Vu | 2.546 km | 5.13 | no |
| Cau Giay | 86.31 | Luu Quang Vu | 2.527 km | 0.0 | yes |
| Ha Dong | 92.53 | Nhan Chinh | 3.966 km | 6.22 | no |
| Long Bien | 91.44 | Nguyen Van Cu | 0.55 km | 0.0 | yes |
| Pham Van Dong | 86.31 | Minh Khai | 4.34 km | 0.0 | yes |
| Tay Mo | 86.31 | Minh Khai | 4.216 km | 0.0 | yes |
| My Dinh | 86.31 | Nhan Chinh | 3.358 km | 0.0 | yes |
| Hang Dau | 91.44 | DHBK | 3.636 km | 0.0 | yes |
| Kim Lien | 91.44 | DHBK | 0.582 km | 0.0 | yes |
| Thanh Cong | 91.44 | Luu Quang Vu | 1.616 km | 5.13 | no |
| Hoang Mai | 96.83 | DHBK | 2.32 km | 5.39 | no |
| Soc Son | 86.05 | Nguyen Van Cu | 25.932 km | -5.39 | no |
| Gia Lam | 91.44 | Nguyen Van Cu | 0.325 km | 0.0 | yes |

Kết luận: không có “trạm OpenWeather” mới ngoài việc **gọi thêm tọa độ**. Muốn điểm khác (Hoàn Kiếm, Mỹ Đình, …) chỉ cần query lat/lon — vẫn là model, không phải cảm biến mới.
