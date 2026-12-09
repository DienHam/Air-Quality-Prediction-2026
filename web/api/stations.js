import { getDb, json } from "./_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const db = await getDb();
    const rows = await db.collection("stations").find({ active: { $ne: false } }).sort({ location_id: 1 }).toArray();
    return json(
      res,
      200,
      rows.map((s) => {
        const { _id, ...rest } = s;
        if (rest.lng == null && rest.lon != null) rest.lng = rest.lon;
        return rest;
      })
    );
  } catch (err) {
    return json(res, 503, { detail: String(err?.message || err) });
  }
}
