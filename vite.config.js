import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// Serves POST /api/chat during `npm run dev` with the same code the Vercel function uses,
// so the chatbot works locally with only a GEMINI_API_KEY in .env.local.
function devChatApi(env) {
  return {
    name: 'dev-chat-api',
    configureServer(server) {
      server.middlewares.use('/api/chat', async (req, res) => {
        const send = (status, json) => {
          res.statusCode = status
          res.setHeader('Content-Type', 'application/json; charset=utf-8')
          res.end(JSON.stringify(json))
        }
        if (req.method !== 'POST') return send(405, { error: 'method_not_allowed' })

        let raw = ''
        for await (const chunk of req) raw += chunk
        let body
        try {
          body = JSON.parse(raw)
        } catch {
          return send(400, { error: 'bad_request', message: 'JSON không hợp lệ' })
        }

        const { handleChat, DEFAULT_MODEL } = await server.ssrLoadModule('/server/chatCore.js')
        const { status, json } = await handleChat(body, {
          apiKey: env.GEMINI_API_KEY?.trim(),
          model: env.GEMINI_MODEL || DEFAULT_MODEL,
        })
        send(status, json)
      })
    },
  }
}

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  // Third argument '' loads every variable, not only VITE_*; they stay on the dev server, never in the bundle.
  const env = loadEnv(mode, process.cwd(), '')
  return {
    plugins: [react(), devChatApi(env)],
  }
})
