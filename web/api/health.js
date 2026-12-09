import { getDb, json } from "./_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const db = await getDb();
    const [stations, observations, predictions, models] = await Promise.all([
      db.collection("stations").countDocuments({}),
      db.collection("observations_hourly").countDocuments({}),
      db.collection("predictions_hourly").countDocuments({}),
      db.collection("model_registry").countDocuments({})
    ]);
    return json(res, 200, {
      ok: true,
      stations,
      observations,
      predictions,
      models,
      runtime: "vercel"
    });
  } catch (err) {
    return json(res, 503, { ok: false, detail: String(err?.message || err) });
  }
}
