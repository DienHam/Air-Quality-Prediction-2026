const API_BASE = import.meta.env.VITE_API_BASE || "";

async function getJson(path) {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `HTTP ${response.status}`);
  }
  return response.json();
}

export function fetchHealth() {
  return getJson("/api/health");
}

export function fetchCatchupStatus() {
  return getJson("/api/catchup");
}

export async function triggerCatchup({ force = false, background = true } = {}) {
  const response = await fetch(
    `${API_BASE}/api/catchup?force=${force ? "true" : "false"}&background=${background ? "true" : "false"}`,
    { method: "POST" }
  );
  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `HTTP ${response.status}`);
  }
  return response.json();
}

export function fetchStations() {
  return getJson("/api/stations");
}

export function fetchModels() {
  return getJson("/api/models");
}

export function fetchLatest(modelId = "timesfm3") {
  return getJson(`/api/dashboard/latest?model_id=${encodeURIComponent(modelId)}`);
}

export function fetchCompare() {
  return getJson("/api/dashboard/compare");
}

export function fetchTimeseries(locationId, modelId = "timesfm3", hours = 168) {
  return getJson(
    `/api/dashboard/timeseries?location_id=${locationId}&model_id=${encodeURIComponent(modelId)}&hours=${hours}`
  );
}

export function openMeteoFallback(stations) {
  const latitudes = stations.map((s) => s.lat).join(",");
  const longitudes = stations.map((s) => s.lng ?? s.lon).join(",");
  const url =
    "https://air-quality-api.open-meteo.com/v1/air-quality" +
    `?latitude=${latitudes}` +
    `&longitude=${longitudes}` +
    "&hourly=pm2_5,pm10" +
    "&past_hours=48&forecast_hours=2" +
    "&timezone=Asia%2FBangkok";
  return fetch(url).then((r) => {
    if (!r.ok) throw new Error(`Open-Meteo HTTP ${r.status}`);
    return r.json();
  });
}
