"""Check fresh Hanoi AQ readings from APIs that already have keys in .env."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "fresh_check"
BBOX = (105.28, 20.56, 106.05, 21.40)
CENTER = (21.0285, 105.8542)
KNOWN = {
    4946812: "Nhan Chinh",
    4946813: "DHBK",
    6123215: "OceanPark",
    4946811: "Nguyen Van Cu",
    2161292: "Luu Quang Vu",
    2161306: "Minh Khai",
}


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
    for k in list(env):
        if not env[k]:
            env[k] = os.environ.get(k, "")
    return env


def save(name: str, payload) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def main() -> None:
    env = load_env()
    report: dict = {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "crawl_as_of_local": "2026-10-24T22:00:00+07:00",
        "sources": {},
    }

    # --- OpenAQ: latest for known + any locations with recent datetime ---
    oa_key = env.get("OPENAQ_API_KEY", "")
    oa_headers = {"X-API-Key": oa_key} if oa_key else {}
    oa_rows = []
    if oa_key:
        page = 1
        found = []
        while page <= 5:
            r = requests.get(
                "https://api.openaq.org/v3/locations",
                params={
                    "bbox": ",".join(str(x) for x in BBOX),
                    "limit": 100,
                    "page": page,
                },
                headers=oa_headers,
                timeout=60,
            )
            r.raise_for_status()
            batch = r.json().get("results") or []
            found.extend(batch)
            if len(batch) < 100:
                break
            page += 1
        save("openaq_locations", {"n": len(found), "results": found})

        for loc in found:
            lid = loc.get("id")
            sensors = loc.get("sensors") or []
            pm_sensors = [
                s
                for s in sensors
                if ((s.get("parameter") or {}).get("name") or "").lower() == "pm25"
            ]
            if not pm_sensors:
                continue
            # latest measurement for first pm25 sensor
            sensor_id = pm_sensors[0].get("id")
            latest = None
            if sensor_id:
                lr = requests.get(
                    f"https://api.openaq.org/v3/sensors/{sensor_id}/hours/latest",
                    headers=oa_headers,
                    timeout=45,
                )
                if lr.ok:
                    latest = lr.json()
            coords = loc.get("coordinates") or {}
            oa_rows.append(
                {
                    "location_id": lid,
                    "name": loc.get("name"),
                    "known": KNOWN.get(lid),
                    "lat": coords.get("latitude"),
                    "lon": coords.get("longitude"),
                    "provider": (loc.get("provider") or {}).get("name"),
                    "datetime_first": loc.get("datetimeFirst"),
                    "datetime_last": loc.get("datetimeLast"),
                    "sensor_id": sensor_id,
                    "latest": latest,
                }
            )
        # sort by datetimeLast
        def last_key(row):
            dl = row.get("datetime_last") or {}
            if isinstance(dl, dict):
                return dl.get("utc") or dl.get("local") or ""
            return str(dl)

        oa_rows.sort(key=last_key, reverse=True)
        save("openaq_latest_rows", oa_rows)
        report["sources"]["openaq"] = {
            "status": "ok",
            "locations_with_pm25": len(oa_rows),
            "top": [
                {
                    "id": r["location_id"],
                    "name": r.get("known") or r.get("name"),
                    "datetime_last": r.get("datetime_last"),
                    "latest_summary": _openaq_latest_summary(r.get("latest")),
                }
                for r in oa_rows[:12]
            ],
            "known_stations": [
                {
                    "id": r["location_id"],
                    "name": r.get("known"),
                    "datetime_last": r.get("datetime_last"),
                    "latest_summary": _openaq_latest_summary(r.get("latest")),
                }
                for r in oa_rows
                if r["location_id"] in KNOWN
            ],
        }
    else:
        report["sources"]["openaq"] = {"status": "no_key"}

    # --- WAQI ---
    waqi = env.get("WAQI_TOKEN", "")
    if waqi:
        city = requests.get(
            "https://api.waqi.info/feed/hanoi/",
            params={"token": waqi},
            timeout=45,
        ).json()
        geo = requests.get(
            f"https://api.waqi.info/feed/geo:{CENTER[0]};{CENTER[1]}/",
            params={"token": waqi},
            timeout=45,
        ).json()
        bounds = requests.get(
            "https://api.waqi.info/map/bounds/",
            params={
                "token": waqi,
                "latlng": f"{BBOX[1]},{BBOX[0]},{BBOX[3]},{BBOX[2]}",
            },
            timeout=45,
        ).json()
        save("waqi_city", city)
        save("waqi_geo", geo)
        save("waqi_bounds", bounds)
        stations = bounds.get("data") if isinstance(bounds.get("data"), list) else []
        report["sources"]["waqi"] = {
            "status": city.get("status"),
            "city": _waqi_summary(city),
            "geo": _waqi_summary(geo),
            "map_stations": len(stations),
            "stations": [
                {
                    "uid": s.get("uid"),
                    "aqi": s.get("aqi"),
                    "name": (s.get("station") or {}).get("name"),
                    "geo": (s.get("station") or {}).get("geo"),
                }
                for s in stations[:25]
            ],
        }
    else:
        report["sources"]["waqi"] = {"status": "no_key"}

    # --- OpenWeather ---
    owm = env.get("OPENWEATHER_API_KEY", "")
    if owm:
        cur = requests.get(
            "https://api.openweathermap.org/data/2.5/air_pollution",
            params={"lat": CENTER[0], "lon": CENTER[1], "appid": owm},
            timeout=45,
        )
        fc = requests.get(
            "https://api.openweathermap.org/data/2.5/air_pollution/forecast",
            params={"lat": CENTER[0], "lon": CENTER[1], "appid": owm},
            timeout=45,
        )
        save("openweather_current", {"status": cur.status_code, "body": cur.json() if cur.content else {}})
        save("openweather_forecast", {"status": fc.status_code, "body": fc.json() if fc.content else {}})
        report["sources"]["openweather"] = {
            "status": "ok" if cur.ok else f"http_{cur.status_code}",
            "current": _owm_summary(cur.json() if cur.ok else {}),
            "forecast_hours": len((fc.json() or {}).get("list") or []) if fc.ok else 0,
            "http_forecast": fc.status_code,
        }
        # also at OceanPark / Nhan Chinh
        points = {
            "Nhan Chinh": (21.0031, 105.7947),
            "DHBK": (21.0052, 105.8418),
            "OceanPark": (20.9933, 105.9441),
        }
        point_rows = {}
        for name, (lat, lon) in points.items():
            pr = requests.get(
                "https://api.openweathermap.org/data/2.5/air_pollution",
                params={"lat": lat, "lon": lon, "appid": owm},
                timeout=45,
            )
            point_rows[name] = _owm_summary(pr.json() if pr.ok else {"error": pr.status_code})
        report["sources"]["openweather"]["at_train_stations"] = point_rows
        save("openweather_train_points", point_rows)
    else:
        report["sources"]["openweather"] = {"status": "no_key"}

    # --- Open-Meteo + AirGradient (no key, for comparison) ---
    om = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": CENTER[0],
            "longitude": CENTER[1],
            "current": "pm2_5,pm10,european_aqi",
            "timezone": "Asia/Ho_Chi_Minh",
            "domains": "cams_global",
        },
        timeout=45,
    ).json()
    save("openmeteo_current", om)
    report["sources"]["openmeteo"] = {
        "status": "ok",
        "current": om.get("current"),
    }

    ag = requests.get(
        "https://api.airgradient.com/public/api/v1/world/locations/175167/measures/current",
        timeout=45,
    )
    ag_body = ag.json() if ag.ok else {"error": ag.status_code, "text": ag.text[:200]}
    save("airgradient_dragon", ag_body)
    report["sources"]["airgradient_dragon"] = {
        "status": "ok" if ag.ok else "fail",
        "pm02": ag_body.get("pm02") if isinstance(ag_body, dict) else None,
        "timestamp": ag_body.get("timestamp") if isinstance(ag_body, dict) else None,
        "offline": ag_body.get("offline") if isinstance(ag_body, dict) else None,
    }

    # --- CDS: light auth check only ---
    cds = env.get("CDSAPI_KEY", "")
    if cds:
        # Don't download GRIB; just note key present. Optional ping of ADS API root.
        try:
            ping = requests.get(
                env.get("CDSAPI_URL", "https://ads.atmosphere.copernicus.eu/api"),
                timeout=30,
            )
            report["sources"]["cds"] = {
                "status": "key_present",
                "api_http": ping.status_code,
                "note": "Key set; full EAC4 download not run in this check (heavy).",
            }
        except requests.RequestException as exc:
            report["sources"]["cds"] = {"status": "key_present", "ping_error": str(exc)}
    else:
        report["sources"]["cds"] = {"status": "no_key"}

    save("report", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, default=str))


def _openaq_latest_summary(latest):
    if not latest:
        return None
    results = latest.get("results") if isinstance(latest, dict) else None
    if not results:
        return {"raw_keys": list(latest.keys())[:8] if isinstance(latest, dict) else type(latest).__name__}
    row = results[0]
    return {
        "value": row.get("value"),
        "parameter": (row.get("parameter") or {}).get("name") or row.get("parameter"),
        "period": row.get("period"),
        "datetime": row.get("datetime") or row.get("date"),
    }


def _waqi_summary(payload: dict) -> dict:
    if payload.get("status") != "ok":
        return {"status": payload.get("status"), "data": payload.get("data")}
    data = payload.get("data") or {}
    iaqi = data.get("iaqi") or {}
    return {
        "aqi": data.get("aqi"),
        "city": (data.get("city") or {}).get("name"),
        "time": (data.get("time") or {}).get("iso") or (data.get("time") or {}).get("s"),
        "pm25": (iaqi.get("pm25") or {}).get("v"),
        "pm10": (iaqi.get("pm10") or {}).get("v"),
        "dominentpol": data.get("dominentpol"),
    }


def _owm_summary(payload: dict) -> dict:
    if not payload or "list" not in payload:
        return payload
    item = (payload.get("list") or [{}])[0]
    components = item.get("components") or {}
    return {
        "dt": item.get("dt"),
        "dt_iso": datetime.fromtimestamp(item["dt"], tz=timezone.utc).isoformat()
        if item.get("dt")
        else None,
        "aqi": (item.get("main") or {}).get("aqi"),
        "pm2_5": components.get("pm2_5"),
        "pm10": components.get("pm10"),
        "no2": components.get("no2"),
        "o3": components.get("o3"),
    }


if __name__ == "__main__":
    main()
