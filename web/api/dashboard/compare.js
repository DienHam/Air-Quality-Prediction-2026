import { getDb, json } from "../_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const db = await getDb();
    const snap = await db.collection("viz_snapshots").find({ kind: "model_compare" }).sort({ generated_at: -1 }).limit(1).next();
    if (snap) {
      const { _id, ...rest } = snap;
      return json(res, 200, rest);
    }
    const models = await db.collection("model_registry").find({}).toArray();
    const metrics = models.map((model) => {
      const m = model.metrics || {};
      const strict = m.test_openaq_strict || m;
      return {
        model_id: model.model_id,
        display_name: model.display_name || model.model_id,
        family: model.family,
        mae: strict.mae,
        rmse: strict.rmse,
        skill_vs_b0: strict.skill_vs_b0,
        n: strict.n
      };
    });
    return json(res, 200, {
      kind: "model_compare",
      key: "registry",
      payload: { metrics },
      generated_at: new Date().toISOString()
    });
  } catch (err) {
    return json(res, 503, { detail: String(err?.message || err) });
  }
}
