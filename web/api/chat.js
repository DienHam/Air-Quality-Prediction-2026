// Vercel function: POST /api/chat. Keeps GEMINI_API_KEY on the server; logic lives in server/chatCore.js.

import { DEFAULT_MODEL, handleChat } from "../server/chatCore.js";

// Best-effort limit per IP. Serverless instances do not share memory, so this only slows abuse down;
// the free-tier quota on the Google side is the real ceiling.
const WINDOW_MS = 60_000;
const MAX_PER_WINDOW = 30;
const hits = new Map();

function limited(ip) {
  const now = Date.now();
  const recent = (hits.get(ip) ?? []).filter((t) => now - t < WINDOW_MS);
  recent.push(now);
  hits.set(ip, recent);
  return recent.length > MAX_PER_WINDOW;
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "method_not_allowed" });
  }

  const ip = String(req.headers["x-forwarded-for"] ?? "").split(",")[0].trim() || "unknown";
  if (limited(ip)) return res.status(429).json({ error: "rate_limited" });

  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch {
      return res.status(400).json({ error: "bad_request", message: "JSON không hợp lệ" });
    }
  }

  const { status, json } = await handleChat(body, {
    apiKey: process.env.GEMINI_API_KEY,
    model: process.env.GEMINI_MODEL || DEFAULT_MODEL
  });
  return res.status(status).json(json);
}
