# Deploy dashboard lên Vercel

API chatbot: `POST /api/chat` (`api/chat.js` + `server/chatCore.js`).

Dashboard production đọc JSON tĩnh trong `public/data/` (`air.json`, `stations.json`, `models.json`). Crawl và dự báo live chạy ngoài Vercel.

## Biến môi trường Vercel

| Key | Ý nghĩa |
| --- | --- |
| `GEMINI_API_KEY` | chatbot Gemini |
| `GEMINI_MODEL` | tùy chọn, mặc định `gemini-3.5-flash-lite` |

## Deploy

Root directory trên Vercel: thư mục gốc repo (không phải `web/`).

```bash
npm install
npx vercel login
npx vercel --prod
```

Local:

```bash
copy .env.example .env.local
# điền GEMINI_API_KEY
npm run dev
```
