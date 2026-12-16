"""Probe alternative Hanoi air-quality sources. Writes raw JSON + a summary."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "source_probe"
REPORT = ROOT / "docs" / "nguon-bo-sung.md"
CENTER = (21.0285, 105.8542)  # Hoan Kiem-ish
BBOX = (105.28, 20.56, 106.05, 21.40)


def load_env() -> dict[str, str]:
    env: dict[str, str] = {}
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    for k in (
        "OPENAQ_API_KEY",
        "WAQI_TOKEN",
        "OPENWEATHER_API_KEY",
        "GOOGLE_MAPS_API_KEY",
        "IQAir_API_KEY",
        "IQAIR_API_KEY",
    ):
        if not env.get(k):
            env[k] = os.environ.get(k, "")
    return env


def save(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def try_get(url: str, params=None, headers=None, timeout=45):
    started = time.time()
    try:
        r = requests.get(url, params=params, headers=headers, timeout=timeout)
        elapsed = round(time.time() - started, 2)
        try:
            body = r.json()
        except Exception:
            body = {"_text": r.text[:800]}
        return {
            "ok": r.ok,
            "status": r.status_code,
            "elapsed_s": elapsed,
            "url": r.url,
            "body": body,
        }
    except requests.RequestException as exc:
        return {
            "ok": False,
            "status": None,
            "elapsed_s": round(time.time() - started, 2),
            "url": url,
            "error": str(exc),
        }


def summarize_openmeteo(body: dict) -> dict:
    hourly = body.get("hourly") or {}
    times = hourly.get("time") or []
    pm25 = hourly.get("pm2_5") or []
    last = None
    for t, v in zip(reversed(times), reversed(pm25)):
        if v is not None:
            last = {"time": t, "pm2_5": v}
            break
    return {
        "hours": len(times),
        "pm25_non_null": sum(1 for v in pm25 if v is not None),
        "last": last,
        "timezone": body.get("timezone"),
    }


def main() -> None:
    env = load_env()
    results = []

    # 1) Open-Meteo Air Quality — no key
    om = try_get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": CENTER[0],
            "longitude": CENTER[1],
            "hourly": "pm2_5,pm10,nitrogen_dioxide,ozone,sulphur_dioxide,carbon_monoxide,dust,aerosol_optical_depth",
            "past_days": 7,
            "forecast_days": 2,
            "domains": "cams_global",
            "timezone": "Asia/Ho_Chi_Minh",
        },
    )
    save("openmeteo_air_quality", om)
    results.append(
        {
            "source": "Open-Meteo Air Quality (CAMS Global)",
            "needs_key": False,
            "role": "feature / city background, not station label",
            "probe": "ok" if om.get("ok") else "fail",
            "detail": summarize_openmeteo(om.get("body") or {}) if om.get("ok") else om,
            "signup": "https://open-meteo.com/en/docs/air-quality-api",
        }
    )

    # 2) Open-Meteo Archive weather — no key
    wx = try_get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": CENTER[0],
            "longitude": CENTER[1],
            "start_date": "2026-10-01",
            "end_date": "2026-10-24",
            "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation",
            "timezone": "Asia/Ho_Chi_Minh",
        },
    )
    save("openmeteo_archive_weather", wx)
    results.append(
        {
            "source": "Open-Meteo Archive (ERA5 weather)",
            "needs_key": False,
            "role": "weather features for models",
            "probe": "ok" if wx.get("ok") else "fail",
            "detail": {
                "hours": len(((wx.get("body") or {}).get("hourly") or {}).get("time") or [])
            }
            if wx.get("ok")
            else wx,
            "signup": "https://open-meteo.com/en/docs/historical-weather-api",
        }
    )

    # 3) WAQI — token required (try demo + env)
    waqi_token = env.get("WAQI_TOKEN") or "demo"
    waqi_city = try_get(
        "https://api.waqi.info/feed/hanoi/",
        params={"token": waqi_token},
    )
    save("waqi_feed_hanoi", waqi_city)
    waqi_geo = try_get(
        "https://api.waqi.info/feed/geo:{0};{1}/".format(CENTER[0], CENTER[1]),
        params={"token": waqi_token},
    )
    save("waqi_feed_geo", waqi_geo)
    waqi_map = try_get(
        "https://api.waqi.info/map/bounds/",
        params={
            "token": waqi_token,
            "latlng": f"{BBOX[1]},{BBOX[0]},{BBOX[3]},{BBOX[2]}",
        },
    )
    save("waqi_map_bounds", waqi_map)
    waqi_data = (waqi_city.get("body") or {}).get("data")
    waqi_city_name = (waqi_data.get("city") or {}).get("name") if isinstance(waqi_data, dict) else None
    waqi_real = bool(env.get("WAQI_TOKEN")) and (waqi_city.get("body") or {}).get("status") == "ok"
    # demo token often returns Shanghai for any feed — treat as need_token unless env key works.
    results.append(
        {
            "source": "WAQI / aqicn.org",
            "needs_key": True,
            "env": "WAQI_TOKEN",
            "role": "demo / live AQI map — NOT train archive (ToS)",
            "probe": "ok" if waqi_real else "need_token",
            "detail": {
                "token_used": "env" if env.get("WAQI_TOKEN") else "demo",
                "city_status": (waqi_city.get("body") or {}).get("status"),
                "city_name": waqi_city_name,
                "city_aqi": waqi_data.get("aqi") if isinstance(waqi_data, dict) else None,
                "map_status": (waqi_map.get("body") or {}).get("status"),
                "map_n": len((waqi_map.get("body") or {}).get("data") or [])
                if isinstance((waqi_map.get("body") or {}).get("data"), list)
                else (waqi_map.get("body") or {}).get("data"),
                "note": "demo token is not usable for Hanoi feeds",
            },
            "signup": "https://aqicn.org/data-platform/token/",
        }
    )

    # 4) OpenWeather Air Pollution — key required
    owm = env.get("OPENWEATHER_API_KEY")
    if owm:
        ow = try_get(
            "https://api.openweathermap.org/data/2.5/air_pollution",
            params={"lat": CENTER[0], "lon": CENTER[1], "appid": owm},
        )
        save("openweather_current", ow)
        results.append(
            {
                "source": "OpenWeather Air Pollution",
                "needs_key": True,
                "env": "OPENWEATHER_API_KEY",
                "role": "point model values; compare with stations, not train labels",
                "probe": "ok" if ow.get("ok") else "fail",
                "detail": ow.get("body") if ow.get("ok") else ow,
                "signup": "https://openweathermap.org/api/air-pollution",
            }
        )
    else:
        results.append(
            {
                "source": "OpenWeather Air Pollution",
                "needs_key": True,
                "env": "OPENWEATHER_API_KEY",
                "role": "point model values; history since 2020-11-27",
                "probe": "skipped_no_key",
                "signup": "https://openweathermap.org/api/air-pollution",
            }
        )

    # 5) Google Air Quality — key + billing
    gkey = env.get("GOOGLE_MAPS_API_KEY")
    if gkey:
        try:
            r = requests.post(
                "https://airquality.googleapis.com/v1/currentConditions:lookup",
                params={"key": gkey},
                json={"location": {"latitude": CENTER[0], "longitude": CENTER[1]}},
                timeout=45,
            )
            gbody = r.json() if r.content else {}
            g = {"ok": r.ok, "status": r.status_code, "body": gbody}
        except requests.RequestException as exc:
            g = {"ok": False, "error": str(exc)}
        save("google_air_quality", g)
        results.append(
            {
                "source": "Google Air Quality API",
                "needs_key": True,
                "env": "GOOGLE_MAPS_API_KEY",
                "role": "heatmap / vnm_vea index; history max ~30 days",
                "probe": "ok" if g.get("ok") else "fail",
                "detail": g,
                "signup": "https://developers.google.com/maps/documentation/air-quality/overview",
            }
        )
    else:
        results.append(
            {
                "source": "Google Air Quality API",
                "needs_key": True,
                "env": "GOOGLE_MAPS_API_KEY",
                "role": "heatmap / local AQI (vnm_vea); billing required",
                "probe": "skipped_no_key",
                "signup": "https://developers.google.com/maps/documentation/air-quality/overview",
            }
        )

    # 6) IQAir / AirVisual — key required
    iq = env.get("IQAIR_API_KEY") or env.get("IQAir_API_KEY")
    if iq:
        airvisual = try_get(
            "https://api.airvisual.com/v2/city",
            params={"city": "Hanoi", "state": "Hanoi", "country": "Vietnam", "key": iq},
        )
        save("iqair_hanoi", airvisual)
        results.append(
            {
                "source": "IQAir AirVisual",
                "needs_key": True,
                "env": "IQAIR_API_KEY",
                "role": "live city/station demo",
                "probe": "ok" if airvisual.get("ok") else "fail",
                "detail": airvisual.get("body") if airvisual.get("ok") else airvisual,
                "signup": "https://www.iqair.com/air-pollution-data-api",
            }
        )
    else:
        results.append(
            {
                "source": "IQAir AirVisual",
                "needs_key": True,
                "env": "IQAIR_API_KEY",
                "role": "live city/station demo",
                "probe": "skipped_no_key",
                "signup": "https://www.iqair.com/air-pollution-data-api",
            }
        )

    # 7) AirGradient public community (OceanPark-style low-cost)
    ag = try_get("https://api.airgradient.com/public/api/v1/world/locations/measures/current", params={"latitude": CENTER[0], "longitude": CENTER[1], "range": 50})
    # fallback docs-style endpoints
    if not ag.get("ok"):
        ag = try_get(
            "https://api.airgradient.com/public/api/v1/locations/measures/current",
            timeout=30,
        )
    save("airgradient_probe", ag)
    results.append(
        {
            "source": "AirGradient public API",
            "needs_key": False,
            "role": "low-cost sensors (e.g. OceanPark); verify ToS before archive",
            "probe": "ok" if ag.get("ok") else "fail_or_changed",
            "detail": {
                "status": ag.get("status"),
                "n": len(ag.get("body") or []) if isinstance(ag.get("body"), list) else type(ag.get("body")).__name__,
                "error": ag.get("error") or (ag.get("body") if not ag.get("ok") else None),
            },
            "signup": "https://api.airgradient.com/public/api/docs/",
        }
    )

    # 8) OpenAQ v3 locations (already used) — key preferred
    oa_key = env.get("OPENAQ_API_KEY")
    headers = {"X-API-Key": oa_key} if oa_key else {}
    oa = try_get(
        "https://api.openaq.org/v3/locations",
        params={
            "bbox": f"{BBOX[0]},{BBOX[1]},{BBOX[2]},{BBOX[3]}",
            "limit": 100,
        },
        headers=headers or None,
    )
    save("openaq_locations_bbox", oa)
    n_loc = len(((oa.get("body") or {}).get("results") or []))
    results.append(
        {
            "source": "OpenAQ API v3",
            "needs_key": True,
            "env": "OPENAQ_API_KEY",
            "role": "station discovery + licenses (history via S3, no key)",
            "probe": "ok" if oa.get("ok") else "fail",
            "detail": {"locations_in_bbox_page": n_loc, "has_key": bool(oa_key)},
            "signup": "https://explore.openaq.org/",
        }
    )

    # 9) US Embassy / StateAir — often mirrored into WAQI/OpenAQ; probe page
    stateair = try_get("https://www.stateair.net/dosair2tojson.php?city=Hanoi", timeout=30)
    save("stateair_hanoi", stateair)
    results.append(
        {
            "source": "US StateAir Hanoi (DOS)",
            "needs_key": False,
            "role": "historical embassy PM2.5 JSON (coverage may be sparse/ended)",
            "probe": "ok" if stateair.get("ok") else "fail",
            "detail": {
                "status": stateair.get("status"),
                "keys": list((stateair.get("body") or {}).keys())[:12]
                if isinstance(stateair.get("body"), dict)
                else type(stateair.get("body")).__name__,
            },
            "signup": "https://www.stateair.net/",
        }
    )

    summary = {
        "probed_at": datetime.now(timezone.utc).isoformat(),
        "center": {"lat": CENTER[0], "lon": CENTER[1]},
        "results": results,
    }
    save("summary", summary)

    # Markdown note for the user
    lines = [
        "# Nguồn AQ Hà Nội bổ sung — probe",
        "",
        f"Chạy lúc `{summary['probed_at']}` bằng `python scripts/probe_aq_sources.py`.",
        "Raw JSON: `data/raw/source_probe/`.",
        "",
        "## Đã crawl thử (không cần key hoặc đã có key)",
        "",
        "| Nguồn | Key? | Kết quả probe | Vai trò đề xuất |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        if r["probe"] in {"ok", "fail", "fail_or_changed"} and not (
            r.get("needs_key") and r["probe"] == "skipped_no_key"
        ):
            lines.append(
                f"| {r['source']} | {'có' if r.get('needs_key') else 'không'} | `{r['probe']}` | {r['role']} |"
            )
    lines += [
        "",
        "## API cần bạn thêm key vào `.env`",
        "",
        "Sao chép từ `.env.example` (nếu chưa có) rồi điền:",
        "",
        "```env",
    ]
    needed = [
        ("WAQI_TOKEN", "https://aqicn.org/data-platform/token/", "Live AQI / map bounds; không dùng làm archive train (ToS)"),
        ("OPENWEATHER_API_KEY", "https://openweathermap.org/api/air-pollution", "Air Pollution current/history/forecast theo lat/lon"),
        ("GOOGLE_MAPS_API_KEY", "https://developers.google.com/maps/documentation/air-quality/overview", "Air Quality API + billing; heatmap, vnm_vea; history ~30 ngày"),
        ("IQAIR_API_KEY", "https://www.iqair.com/air-pollution-data-api", "AirVisual city/station live"),
        ("OPENAQ_API_KEY", "https://explore.openaq.org/", "Đã dùng cho discovery; giữ để refresh metadata"),
    ]
    for var, url, note in needed:
        have = "SET" if env.get(var) else "EMPTY"
        lines.append(f"{var}=   # [{have}] {note} — {url}")
    lines += [
        "```",
        "",
        "## Chi tiết probe",
        "",
    ]
    for r in results:
        lines.append(f"### {r['source']}")
        lines.append("")
        lines.append(f"- Cần key: **{'có — `' + r.get('env','') + '`' if r.get('needs_key') else 'không'}**")
        lines.append(f"- Probe: `{r['probe']}`")
        lines.append(f"- Vai trò: {r['role']}")
        if r.get("signup"):
            lines.append(f"- Đăng ký / docs: {r['signup']}")
        lines.append(f"- Detail: `{json.dumps(r.get('detail'), ensure_ascii=False)[:500]}`")
        lines.append("")

    lines += [
        "## Gợi ý ưu tiên",
        "",
        "1. Giữ **OpenAQ S3** làm nhãn trạm (đã crawl).",
        "2. Dùng **Open-Meteo CAMS + ERA5** làm đặc trưng nền (đã OK, không key).",
        "3. Thêm **WAQI_TOKEN** chỉ cho lớp demo live trên dashboard (không train).",
        "4. **OPENWEATHER_API_KEY** nếu muốn so sánh model điểm với trạm.",
        "5. **GOOGLE_MAPS_API_KEY** khi làm heatmap/`vnm_vea` (có billing).",
        "6. StateAir / AirGradient: kiểm tra lại giấy phép trước khi lưu archive dài.",
        "",
    ]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"out": str(OUT), "report": str(REPORT), "n": len(results)}, ensure_ascii=False))
    for r in results:
        print(f"- {r['source']}: {r['probe']} key={r.get('needs_key')}")


if __name__ == "__main__":
    main()
