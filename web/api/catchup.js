import { getDb, iso, json } from "./_lib/mongo.js";

export default async function handler(req, res) {
  if (req.method === "OPTIONS") return json(res, 204, {});
  try {
    const db = await getDb();
    const latestObs = await db.collection("observations_hourly").find({}).sort({ hour: -1 }).limit(1).toArray();
    const payload = {
      needed: false,
      runtime: "vercel",
      latest_observation: latestObs[0] ? iso(latestObs[0].hour) : null,
      max_hours: Number(process.env.CATCHUP_MAX_HOURS || 48),
      message:
        req.method === "POST"
          ? "Catch-up crawl/predict chạy trên worker local/server (pipeline_scheduler), không chạy trong Vercel serverless."
          : "Read-only status on Vercel"
    };
    if (req.method === "POST") {
      return json(res, 200, { status: "skipped", reason: "vercel_readonly", ...payload });
    }
    return json(res, 200, payload);
  } catch (err) {
    return json(res, 503, { detail: String(err?.message || err) });
  }
}
