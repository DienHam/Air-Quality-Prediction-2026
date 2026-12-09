import { getDb, iso, json } from "../_lib/mongo.js";

function asDate(value) {
  if (!value) return null;
  return value instanceof Date ? value : new Date(value);
}

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const url = new URL(req.url, "http://localhost");
    const locationId = Number(url.searchParams.get("location_id"));
    const modelId = url.searchParams.get("model_id") || "lightgbm_v1";
    const hours = Math.min(24 * 60, Math.max(24, Number(url.searchParams.get("hours") || 168)));
    if (!Number.isFinite(locationId)) return json(res, 400, { detail: "location_id required" });

    const db = await getDb();
    const last = await db.collection("observations_hourly").find({ location_id: locationId }).sort({ hour: -1 }).limit(1).next();
    let end = asDate(last?.hour) || new Date();
    let start = new Date(end.getTime() - hours * 3600_000);

    async function loadWindow(winStart, winEnd) {
      const obs = await db
        .collection("observations_hourly")
        .find({ location_id: locationId, hour: { $gte: winStart, $lte: winEnd } })
        .sort({ hour: 1 })
        .toArray();
      const preds = await db
        .collection("predictions_hourly")
        .find({
          model_id: modelId,
          location_id: locationId,
          target_hour: { $gte: winStart, $lte: new Date(winEnd.getTime() + 3600_000) }
        })
        .sort({ target_hour: 1 })
        .toArray();
      return { obs, preds };
    }

    let { obs, preds } = await loadWindow(start, end);
    if (obs.length && !preds.length) {
      const lastPred = await db
        .collection("predictions_hourly")
        .find({ model_id: modelId, location_id: locationId })
        .sort({ target_hour: -1 })
        .limit(1)
        .next();
      if (lastPred?.target_hour) {
        end = asDate(lastPred.target_hour);
        start = new Date(end.getTime() - hours * 3600_000);
        ({ obs, preds } = await loadWindow(start, end));
      }
    }

    const byIssue = new Map(preds.map((p) => [iso(p.hour), p]));
    const byTarget = new Map(preds.map((p) => [iso(p.target_hour), p]));
    const points = obs.map((row) => {
      const hourIso = iso(row.hour);
      const pollutants = row.pollutants || {};
      const pred = byIssue.get(hourIso) || byTarget.get(hourIso);
      return {
        hour: hourIso,
        observed: row.pm25_train ?? pollutants.pm25 ?? null,
        pm10: pollutants.pm10 ?? null,
        source: row.pm25_source ?? null,
        predicted: pred?.y_hat ?? null,
        predicted_for: pred ? iso(pred.target_hour) : null
      };
    });

    if (preds.length) {
      const lastPred = preds[preds.length - 1];
      const targetIso = iso(lastPred.target_hour);
      if (targetIso && (!points.length || points[points.length - 1].hour !== targetIso)) {
        points.push({
          hour: targetIso,
          observed: null,
          pm10: null,
          source: null,
          predicted: lastPred.y_hat,
          predicted_for: targetIso,
          isForecast: true
        });
      }
    }

    const station = await db.collection("stations").findOne({ location_id: locationId }, { projection: { _id: 0 } });
    return json(res, 200, {
      station: station || { location_id: locationId },
      model_id: modelId,
      hours,
      points,
      n_predictions: preds.length
    });
  } catch (err) {
    return json(res, 503, { detail: String(err?.message || err) });
  }
}
