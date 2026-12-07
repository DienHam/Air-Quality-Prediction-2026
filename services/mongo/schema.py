"""Collection names, document shapes, and index specs."""

from __future__ import annotations

from typing import Any

STATIONS = "stations"
OBSERVATIONS = "observations_hourly"
CRAWL_RUNS = "crawl_runs"
MODEL_REGISTRY = "model_registry"
PREDICTIONS = "predictions_hourly"
VIZ_SNAPSHOTS = "viz_snapshots"

INDEXES: dict[str, list[list[tuple[str, int] | dict[str, Any]]]] = {
    STATIONS: [
        ([("location_id", 1)], {"unique": True, "name": "uid_location"}),
        ([("active", 1), ("in_train", 1)], {"name": "active_train"}),
    ],
    OBSERVATIONS: [
        ([("location_id", 1), ("hour", 1)], {"unique": True, "name": "uid_station_hour"}),
        ([("hour", 1)], {"name": "by_hour"}),
        ([("pm25_source", 1), ("hour", 1)], {"name": "by_source_hour"}),
        ([("location_id", 1), ("hour", -1)], {"name": "station_recent"}),
    ],
    CRAWL_RUNS: [
        ([("started_at", -1)], {"name": "recent_runs"}),
        ([("status", 1), ("started_at", -1)], {"name": "status_time"}),
    ],
    MODEL_REGISTRY: [
        ([("model_id", 1)], {"unique": True, "name": "uid_model"}),
        ([("family", 1), ("created_at", -1)], {"name": "family_time"}),
        ([("is_active", 1), ("family", 1)], {"name": "active_family"}),
    ],
    PREDICTIONS: [
        (
            [("model_id", 1), ("location_id", 1), ("target_hour", 1)],
            {"unique": True, "name": "uid_pred"},
        ),
        ([("target_hour", 1), ("model_id", 1)], {"name": "viz_by_target"}),
        ([("location_id", 1), ("target_hour", -1)], {"name": "station_forecasts"}),
        ([("model_id", 1), ("location_id", 1), ("hour", 1)], {"name": "by_issue_hour"}),
    ],
    VIZ_SNAPSHOTS: [
        ([("kind", 1), ("key", 1)], {"unique": True, "name": "uid_snapshot"}),
        ([("generated_at", -1)], {"name": "recent_snapshots"}),
    ],
}


# --- Example documents (documentation only) ---

EXAMPLE_STATION = {
    "location_id": 4946812,
    "name": "Nhan Chinh",
    "lat": 21.0031,
    "lon": 105.7947,
    "provider": "Hanoi Air Quality Monitoring Network",
    "is_monitor": True,
    "license_name": None,
    "in_train": True,
    "in_train_mixed": True,
    "active": True,
}

EXAMPLE_OBSERVATION = {
    "location_id": 4946812,
    "hour": "2026-11-25T10:00:00+07:00",
    "pollutants": {"pm25": 42.1, "pm10": None, "no2": None, "o3": None, "so2": None, "co": None},
    "weather": {"temperature_2m": 24.0, "wind_speed_10m": 2.1},
    "cams": {"pm25": 38.0, "no2": 20.0},
    "pm25_train": 42.1,
    "pm25_source": "openaq",
    "quality": {"openaq_sentinel": False},
    "crawl_run_id": None,
}

EXAMPLE_MODEL = {
    "model_id": "timesfm3",
    "display_name": "TimesFM-3",
    "family": "foundation",  # baseline | tree | foundation
    "is_active": True,
    "created_at": "2026-12-07T00:00:00+00:00",
    "metrics": {
        "test_openaq_strict": {"mae": 5.71, "rmse": 8.28, "skill_vs_b0": 0.275, "n": 4424},
        "mae": 5.71,
        "rmse": 8.28,
        "skill_vs_b0": 0.275,
    },
}

EXAMPLE_PREDICTION = {
    "model_id": "timesfm3",
    "location_id": 4946812,
    "hour": "2026-11-25T10:00:00+07:00",
    "target_hour": "2026-11-25T11:00:00+07:00",
    "horizon_h": 1,
    "y_hat": 40.2,
    "y_true": 41.0,
    "metrics_context": {"horizon": 1},
}

EXAMPLE_VIZ_SNAPSHOT = {
    "kind": "model_compare",  # city_latest | station_timeseries | model_compare
    "key": "2026-12-07",
    "payload": {"metrics": []},
    "generated_at": "2026-12-07T00:00:00+00:00",
}
