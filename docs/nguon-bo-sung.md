# Nguồn AQ Hà Nội bổ sung — probe

Chạy lúc probe bằng `python scripts/probe_aq_sources.py`. Raw JSON: `data/raw/source_probe/`.

## Kết quả crawl thử

| Nguồn | Key? | Kết quả | Ghi chú ngắn |
| --- | --- | --- | --- |
| **Open-Meteo Air Quality (CAMS Global)** | Không | OK | 216 giờ (7 ngày quá khứ + forecast). Tại 3 trạm train (~17:00 25/11/2026): Nhân Chính 18.0, ĐHBK 18.9, OceanPark 25.1 µg/m³. **Đặc trưng nền**, không thay nhãn trạm |
| **Open-Meteo Archive (ERA5)** | Không | OK | Thời tiết theo giờ tại tọa độ — đã dùng trong crawl năm |
| **AirGradient public** | Không | OK | Trong bbox HN có **1** cảm biến public: `locationId=175167` Dragon/OceanPark, PM2.5 ~24.7 live. Trùng trạm OpenAQ 6123215 |
| **OpenAQ API v3** | Có (đã có) | OK | Discovery trạm / license; lịch sử dài lấy S3 không cần key |
| **WAQI / aqicn** | **Cần token** | Chưa crawl được | Token `demo` trả **Shanghai**, map bounds = `Invalid key`. Cần `WAQI_TOKEN` thật |
| **OpenWeather Air Pollution** | **Cần key** | Bỏ qua | Chưa có `OPENWEATHER_API_KEY` |
| **Google Air Quality** | **Cần key + billing** | Bỏ qua | Chưa có `GOOGLE_MAPS_API_KEY` |
| **IQAir AirVisual** | **Cần key** | Bỏ qua | Chưa có `IQAIR_API_KEY` |
| **US StateAir Hanoi** | Không | Fail | Endpoint cũ `stateair.net` không còn trả JSON |

## API cần bạn thêm vào `.env`

```env
# Live AQI / map trạm (demo dashboard). Không dùng làm archive train (ToS cấm redistribue cache).
# https://aqicn.org/data-platform/token/
WAQI_TOKEN=

# So sánh model điểm lat/lon vs trạm. History từ 2020-11-27, forecast ~4 ngày.
# https://openweathermap.org/api/air-pollution
OPENWEATHER_API_KEY=

# Heatmap / chỉ số địa phương vnm_vea. Cần bật Air Quality API + billing. History ~30 ngày.
# https://developers.google.com/maps/documentation/air-quality/overview
GOOGLE_MAPS_API_KEY=

# Live city/station IQAir (AirVisual).
# https://www.iqair.com/air-pollution-data-api
IQAIR_API_KEY=

# (Đã có) Discovery OpenAQ — giữ để refresh metadata trạm.
# https://explore.openaq.org/
OPENAQ_API_KEY=
```

Sau khi điền, chạy lại:

```bash
python scripts/probe_aq_sources.py
```

## Vai trò đề xuất (không trộn khi chấm MAE)

| Lớp | Nguồn |
| --- | --- |
| **Nhãn / train** | OpenAQ S3 theo `location_id` (đã crawl) |
| **Đặc trưng** | Open-Meteo ERA5 + CAMS (không key) |
| **Demo live / map** | WAQI, IQAir, AirGradient current, Google AQ |
| **So sánh phụ** | OpenWeather Air Pollution tại tọa độ trạm |

## Ưu tiên khi có key

1. **`WAQI_TOKEN`** — map bounds Hà Nội, feed từng trạm (`@1583`, `@13685`, …) cho lớp live dashboard.
2. **`OPENWEATHER_API_KEY`** — so sánh history điểm với bảng `hourly_hanoi.parquet` (script sẵn trên nhánh `review/datasets-apis`: `compare_openweather.py`).
3. **`GOOGLE_MAPS_API_KEY`** — khi làm heatmap/`vnm_vea`.
4. **`IQAIR_API_KEY`** — tùy chọn, trùng use-case live với WAQI.

## File đã ghi từ probe

- `data/raw/source_probe/openmeteo_air_quality.json`
- `data/raw/source_probe/openmeteo_archive_weather.json`
- `data/raw/source_probe/openmeteo_train_stations.json`
- `data/raw/source_probe/airgradient_dragon.json`
- `data/raw/source_probe/waqi_*.json` (demo — không dùng được cho HN)
- `data/raw/source_probe/summary.json`
