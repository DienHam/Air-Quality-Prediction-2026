import { getDb, iso, json } from "../_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const url = new URL(req.url, "http://localhost");
    const modelId = url.searchParams.get("model_id") || "lightgbm_v1";
    const db = await getDb();
    const stations = await db.collection("stations").find({ active: { $ne: false } }).sort({ location_id: 1 }).toArray();
    const items = [];
    for (const station of stations) {
      const lid = Number(station.location_id);
      const obs = await db.collection("observations_hourly").find({ location_id: lid }).sort({ hour: -1 }).limit(1).next();
      let pred = null;
      if (obs?.hour) {
        pred = await db.collection("predictions_hourly").find({ model_id: modelId, location_id: lid, hour: obs.hour }).limit(1).next();
      }
      if (!pred) {
        pred = await db.collection("predictions_hourly").find({ model_id: modelId, location_id: lid }).sort({ target_hour: -1 }).limit(1).next();
      }
      const pollutants = obs?.pollutants || {};
      const pm25 = obs?.pm25_train ?? pollutants.pm25 ?? null;
      items.push({
        id: lid,
        location_id: lid,
        name: station.name || String(lid),
        lat: station.lat,
        lng: station.lon ?? station.lng,
        lon: station.lon,
        hour: iso(obs?.hour),
        pm25,
        pm10: pollutants.pm10 ?? null,
        pm25_source: obs?.pm25_source ?? null,
        nextHourPM25: pred?.y_hat ?? null,
        prediction_target_hour: iso(pred?.target_hour),
        in_train: Boolean(station.in_train)
      });
    }
    const live = items.filter((x) => x.pm25 != null);
    const nextVals = items.map((x) => x.nextHourPM25).filter((v) => v != null);
    return json(res, 200, {
      model_id: modelId,
      generated_at: new Date().toISOString(),
      city: {
        avg25: live.length ? live.reduce((s, x) => s + Number(x.pm25), 0) / live.length : null,
        avgNext: nextVals.length ? nextVals.reduce((s, v) => s + Number(v), 0) / nextVals.length : null,
        n_stations: live.length
      },
      stations: items
    });
  } catch (err) {
    return json(res, 503, { detail: String(err?.message || err) });
  }
}
