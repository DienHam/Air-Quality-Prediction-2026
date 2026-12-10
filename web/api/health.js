import { getDb, json } from "./_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const db = await getDb();
    await db.command({ ping: 1 });
    const [stations, observations, predictions, models] = await Promise.all([
      db.collection("stations").estimatedDocumentCount(),
      db.collection("observations_hourly").estimatedDocumentCount(),
      db.collection("predictions_hourly").estimatedDocumentCount(),
      db.collection("model_registry").estimatedDocumentCount()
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
