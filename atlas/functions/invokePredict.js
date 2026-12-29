/**
 * Atlas App Services Function — called by predict_hourly scheduled trigger.
 * Values/Secrets required: JOBS_BASE_URL, JOBS_SHARED_SECRET
 */
exports = async function () {
  const base = context.values.get("JOBS_BASE_URL");
  const secret = context.values.get("JOBS_SHARED_SECRET");
  if (!base || !secret) {
    throw new Error("JOBS_BASE_URL and JOBS_SHARED_SECRET Values must be set");
  }
  const url = String(base).replace(/\/$/, "") + "/jobs/predict";
  const response = await context.http.post({
    url,
    headers: {
      Authorization: ["Bearer " + secret],
      "Content-Type": ["application/json"],
    },
    body: {},
    encodeBodyAsJSON: true,
  });
  const status = response.statusCode;
  const body = response.body.text();
  if (status < 200 || status >= 300) {
    throw new Error("predict job failed HTTP " + status + ": " + body);
  }
  return body ? JSON.parse(body) : {};
};
