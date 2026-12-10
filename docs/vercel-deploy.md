# Deploy dashboard lên Vercel

API endpoints: [`docs/api.md`](api.md).

## Catch-up

`CATCHUP_MAX_HOURS=48` — khi API/worker bật lại chỉ bù tối đa 48 giờ quan sát + predict.

## Kiến trúc trên Vercel

- Frontend Vite (`web/`) + Gemini chat function (`web/api/chat.js`)
- Read API serverless (`web/api/*.js`) đọc MongoDB qua `MONGO_URI`
- Crawl / predict / catch-up **không** chạy trong Vercel — giữ trên máy/server:

```bash
python -m services.mongo.pipeline_scheduler --interval-minutes 60 --lookback-hours 24 --heavy
```

## Biến môi trường Vercel

| Key | Ý nghĩa |
| --- | --- |
| `MONGO_URI` | MongoDB Atlas (hoặc URI public). `localhost` không dùng được từ Vercel |
| `MONGO_DB` | mặc định `hanoi_aq` |
| `GEMINI_API_KEY` | chatbot |
| `CATCHUP_MAX_HOURS` | `48` |

## Deploy

```bash
cd web
npm install
npx vercel login
npx vercel --prod
```

Root directory trên Vercel dashboard: `web`.
