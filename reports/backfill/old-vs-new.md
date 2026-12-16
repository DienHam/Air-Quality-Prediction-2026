# Backfill 3 trạm ngoài train + thống kê cũ / mới

- Cũ: đến `2026-10-24` (parquet gốc, 8.760 giờ/trạm)
- Mới: `2026-10-25` → `2026-11-25` (S3 OpenAQ, 768 giờ; archive trễ ~2–3 ngày nên số thực đến ~22/11)
- Đã tải **108** file S3 (3 ngoài train: Minh Khai 21, Lưu Quang Vũ 5, Nguyễn Văn Cừ **0**)
- Bảng giờ mở rộng: `data/interim/hourly_hanoi_extended.parquet` (9.528 giờ × 6 = 57.168 dòng)

## Ba trạm ngoài train

| Trạm | Đoạn | Coverage | PM2.5 hours | Mean | Max gap | ≥60%? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Minh Khai** | Cũ | 17.6% | 1.537 / 8.760 | 41.5 | 2.232 h | no |
| | Mới | **27.1%** | 208 / 768 | 24.9 | 106 h | no |
| | Combined | 18.3% | 1.745 / 9.528 | 39.5 | 2.232 h | **no** |
| **Lưu Quang Vũ** | Cũ | 38.7% | 3.394 / 8.760 | 28.3 | 859 h | no |
| | Mới | **5.0%** | 38 / 768 | 18.0 | 213 h | no |
| | Combined | 36.0% | 3.432 / 9.528 | 28.2 | 859 h | **no** |
| **Nguyễn Văn Cừ** | Cũ | 59.9% | 5.248 / 8.760 | 52.2 | 2.430 h | no |
| | Mới | **0%** | 0 / 768 | — | 768 h | no |
| | Combined | 55.1% | 5.248 / 9.528 | 52.2 | 3.198 h | **no** |

## Ba trạm train (đối chiếu, cũng được nối đoạn mới)

| Trạm | Cũ | Mới | Combined | ≥60% combined |
| --- | ---: | ---: | ---: | --- |
| Nhân Chính | 95.0% | 87.4% | 94.4% | yes |
| ĐHBK | 92.7% | 71.5% | 91.0% | yes |
| OceanPark | 93.5% | 82.9% | 92.7% | yes |

## Kết luận

- Crawl bù **không** đủ để đưa thêm trạm vào tập train.
- Minh Khai cải thiện nhẹ ở đoạn mới (27%) nhưng cả cửa sổ vẫn ~18%.
- Lưu Quang Vũ đoạn mới rất thưa (5%) → combined còn thấp hơn cũ.
- Nguyễn Văn Cừ vẫn offline hoàn toàn sau 15/07/2026.
- Vẫn **3 trạm train**: Nhân Chính, ĐHBK, OceanPark.
