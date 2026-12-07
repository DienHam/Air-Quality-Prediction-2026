// Browser side of the agent loop: ask the server for the model's next turn, run any tool calls it
// contains against the dashboard data, send the results back, and repeat until the model answers.

const MAX_STEPS = 5;
const KEEP_USER_TURNS = 6;

export class AgentError extends Error {
  constructor(code, message) {
    super(message ?? code);
    this.code = code;
  }
}

async function postChat(payload, signal) {
  let res;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal
    });
  } catch (err) {
    if (err.name === "AbortError") throw err;
    throw new AgentError("network");
  }
  const json = await res.json().catch(() => ({}));
  if (!res.ok) throw new AgentError(json.error ?? `http_${res.status}`, json.message);
  return json;
}

/** Keep the last few questions. Cuts only before a user text turn, so a tool exchange is never split. */
function trimHistory(contents) {
  const starts = contents
    .map((c, i) => (c.role === "user" && c.parts.some((p) => typeof p.text === "string") ? i : -1))
    .filter((i) => i >= 0);
  if (starts.length <= KEEP_USER_TURNS) return contents;
  return contents.slice(starts[starts.length - KEEP_USER_TURNS]);
}

const textOf = (content) =>
  content.parts
    .filter((p) => typeof p.text === "string" && !p.thought)
    .map((p) => p.text)
    .join("")
    .replace(/\*\*(.+?)\*\*/g, "$1")
    .replace(/^\s*[*-]\s+/gm, "• ")
    .trim();

/**
 * Ask one question. `history` is the Gemini conversation so far (contents array).
 * Returns { history, text, tools } on success; throws AgentError on failure (history untouched).
 */
export async function askAgent({ history, question, context, runTool, onStep, signal, transport = postChat }) {
  const contents = trimHistory([...history, { role: "user", parts: [{ text: question }] }]);
  const tools = [];

  for (let step = 0; step < MAX_STEPS; step += 1) {
    const { content } = await transport({ contents, context: context() }, signal);
    contents.push(content); // unchanged, so thought signatures survive

    const calls = content.parts.filter((p) => p.functionCall).map((p) => p.functionCall);
    if (!calls.length) return { history: contents, text: textOf(content) || "Mình chưa có câu trả lời.", tools };

    // All responses for this step go in one user turn, in the same order as the calls.
    const responses = calls.map((call) => {
      onStep?.(call.name);
      tools.push(call.name);
      const result = runTool(call.name, call.args);
      return {
        functionResponse: {
          ...(call.id ? { id: call.id } : {}),
          name: call.name,
          response: result?.error ? { error: result.error } : { output: result }
        }
      };
    });
    contents.push({ role: "user", parts: responses });
  }
  throw new AgentError("too_many_steps");
}
