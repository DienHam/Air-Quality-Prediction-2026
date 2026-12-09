import { getDb, json } from "./_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const db = await getDb();
    const rows = await db.collection("model_registry").find({}).sort({ family: 1, model_id: 1 }).toArray();
    return json(
      res,
      200,
      rows.map(({ _id, ...rest }) => rest)
    );
  } catch (err) {
    return json(res, 503, { detail: String(err?.message || err) });
  }
}
