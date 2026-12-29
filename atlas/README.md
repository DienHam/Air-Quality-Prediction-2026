# Atlas App Services stubs

Scheduled Triggers call the Python job worker over HTTPS. See [docs/atlas-schedulers.md](../docs/atlas-schedulers.md).

| Path | Role |
| --- | --- |
| `functions/invokeCrawl.js` | POST `{JOBS_BASE_URL}/jobs/crawl` |
| `functions/invokePredict.js` | POST `{JOBS_BASE_URL}/jobs/predict` |
| `triggers/crawl_hourly.json` | Cron `0 * * * *` (UTC) |
| `triggers/predict_hourly.json` | Cron `10 * * * *` (UTC) |
