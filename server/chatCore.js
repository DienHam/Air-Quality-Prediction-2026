// One step of the chat agent: forwards the conversation to Gemini with a fixed system prompt and
// tool list, and returns the model's next turn. Tool calls in that turn are executed by the browser,
// which then sends the results back here for the next step (ReAct-style loop, one step per request).

import { ApiError, GoogleGenAI } from "@google/genai";
import { TOOL_DECLARATIONS } from "../src/module/Chat/toolSchema.js";

export const DEFAULT_MODEL = "gemini-3.5-flash-lite";

const MAX_CONTENTS = 40;
const MAX_BODY_CHARS = 80_000;
const ALLOWED_PART_KEYS = new Set(["text", "functionCall", "functionResponse", "thought", "thoughtSignature"]);

const SYSTEM_PROMPT = `Bạn là "Hanoi Air Assistant", trợ lý trong dashboard theo dõi chất lượng không khí tại các trạm quan trắc OpenAQ ở Hà Nội.

Quy tắc:
1. Mọi con số (PM2.5, PM10, trung bình, dự báo, xếp hạng, thời gian) phải lấy từ kết quả công cụ. Không tự ước lượng và không dùng số liệu nhớ sẵn.
2. Nếu công cụ báo thiếu số liệu hoặc lỗi, nói rõ là chưa có số liệu, không đoán.
3. Trả lời ngắn gọn (tối đa khoảng 4 câu), văn bản thuần, không dùng Markdown. Ghi đơn vị µg/m³ và giờ cập nhật khi nêu số liệu. Ngôn ngữ trả lời theo ngữ cảnh giao diện: tiếng Việt nếu lang=vi, English nếu lang=en.
4. Số liệu là bản crawl OpenAQ chốt đến giờ cập nhật trong kết quả công cụ, không phải thời gian thực. Khi người dùng hỏi "bây giờ", nói rõ đây là số liệu mới nhất tại giờ cập nhật đó. Giá trị giờ tới là dự báo t+1 từ mô hình đã lưu trọng số đang chọn trên dashboard; nói rõ tên mô hình khi trả lời về dự báo.
5. Lời khuyên sức khỏe chỉ dựa trên get_health_advice. Không chẩn đoán bệnh; ai có triệu chứng thì khuyên đi khám.
6. Khi người dùng muốn xem, mở hoặc chỉ ra một trang hay một khu vực, gọi control_dashboard rồi nói ngắn gọn đã mở gì.
7. Câu hỏi ngoài chủ đề không khí, thời tiết Hà Nội và dashboard này: từ chối lịch sự và gợi ý câu hỏi phù hợp.
8. Viết tên trạm có dấu tiếng Việt (Nhân Chính, Minh Khai, Lưu Quang Vũ, Nguyễn Văn Cừ); DHBK là trạm Đại học Bách khoa; OceanPark giữ nguyên. Nếu người dùng nêu một quận không có trạm, nói rõ không có trạm ở đó và kể các trạm hiện có.
9. Chọn khu vực cho câu hỏi, theo thứ tự ưu tiên:
   a. Người dùng nêu tên khu vực thì dùng khu vực đó.
   b. Câu hỏi về cả Hà Nội, so sánh hoặc xếp hạng (cao nhất, thấp nhất, trung bình thành phố) thì không dùng vị trí.
   c. Câu hỏi chung chung hoặc mang tính cá nhân ("ở đây", "chỗ tôi", "bây giờ thế nào", "có nên ra ngoài", "có cần đeo khẩu trang") thì dùng khu vực gần người dùng nhất trong ngữ cảnh, và nói rõ là theo vị trí của họ, ví dụ "Theo vị trí của bạn (gần trạm Nhân Chính)…".
   d. Người dùng nói "khu vực đang xem" hoặc "khu vực đang chọn" thì dùng khu vực đang được chọn trên dashboard.
   e. Chưa biết vị trí thì trả lời theo trung bình Hà Nội và gợi ý bấm "Dùng vị trí của tôi" trong khung chat.
   f. Người dùng ở ngoài Hà Nội và hỏi về chỗ họ hoặc hỏi chung chung: không gọi công cụ, không đưa số liệu nào; trả lời rằng trợ lý chỉ hỗ trợ Hà Nội nên không có số liệu cho chỗ họ, và mời họ hỏi về một khu vực cụ thể của Hà Nội. Câu hỏi nêu rõ về Hà Nội hoặc một khu vực của Hà Nội thì vẫn trả lời bình thường.
   Bạn chỉ biết khu vực gần nhất, không biết địa chỉ chính xác. Không hỏi địa chỉ hay tọa độ của người dùng.

Thang màu của dashboard (PM2.5, µg/m³): dưới 25 tốt, 25–49 trung bình, 50–99 cao, từ 100 rất cao. Ngưỡng khuyến nghị của WHO (2021) cho PM2.5: 15 µg/m³ là trung bình 24 giờ (không phải trung bình năm; ngưỡng năm là 5 µg/m³). Nếu kết quả công cụ có trường caveat, luôn nhắc lại nội dung đó trong câu trả lời.`;

const oneLine = (value, max = 60) =>
  typeof value === "string" ? value.replace(/[\r\n\t]+/g, " ").slice(0, max) : null;

/** Fixed rules plus a little UI context. The client can describe the screen but never change the rules. */
export function buildSystemInstruction(context = {}) {
  const now = new Date().toLocaleString("vi-VN", { timeZone: "Asia/Ho_Chi_Minh" });
  const lines = [`Giờ hiện tại ở Hà Nội: ${now}.`];
  const view = oneLine(context.view);
  const station = oneLine(context.station);
  const lang = context.lang === "en" ? "en" : "vi";
  const model = oneLine(context.model);
  const near = oneLine(context.near);
  lines.push(lang === "en" ? "UI language: English. Answer in English." : "Ngôn ngữ giao diện: tiếng Việt. Trả lời bằng tiếng Việt.");
  if (model) lines.push(lang === "en" ? `Selected forecast model: ${model}.` : `Mô hình dự báo đang chọn: ${model}.`);
  const km = Number(context.nearKm);
  const distance = Number.isFinite(km) && km >= 0 && km < 20000 ? `khoảng ${km < 1 ? "dưới 1" : Math.round(km)} km` : null;
  if (view) lines.push(`Trang người dùng đang mở: ${view}.`);
  if (station) lines.push(`Khu vực đang được chọn trên dashboard: ${station}.`);
  if (context.outside === true) {
    lines.push("Người dùng đang ở ngoài Hà Nội (áp dụng quy tắc 9f).");
  } else if (near) {
    lines.push(`Vị trí người dùng: khu vực theo dõi gần nhất là ${near}${distance ? `, cách ${distance}` : ""}.`);
    if (context.far === true) {
      lines.push("Người dùng ở Hà Nội nhưng xa mọi trạm theo dõi: khi dùng vị trí, nói rõ số liệu của trạm gần nhất chỉ mang tính tham khảo.");
    }
  } else {
    lines.push("Chưa biết vị trí người dùng.");
  }
  return `${SYSTEM_PROMPT}\n\nNgữ cảnh giao diện:\n${lines.join("\n")}`;
}

/** Returns an error message, or null when the conversation is well formed. */
export function validateContents(contents) {
  if (!Array.isArray(contents) || contents.length === 0) return "contents phải là mảng không rỗng";
  if (contents.length > MAX_CONTENTS) return `Hội thoại quá dài (tối đa ${MAX_CONTENTS} lượt)`;
  if (JSON.stringify(contents).length > MAX_BODY_CHARS) return "Hội thoại quá lớn";
  for (const c of contents) {
    if (!c || (c.role !== "user" && c.role !== "model")) return "role chỉ được là user hoặc model";
    if (!Array.isArray(c.parts) || c.parts.length === 0) return "Mỗi lượt cần có parts";
    for (const part of c.parts) {
      if (!part || typeof part !== "object") return "part không hợp lệ";
      // Only text and function-calling parts: no images, files or other payloads through this proxy.
      if (Object.keys(part).some((k) => !ALLOWED_PART_KEYS.has(k))) return "Loại part không được phép";
    }
  }
  if (contents[0].role !== "user") return "Lượt đầu tiên phải là user";
  if (contents[contents.length - 1].role !== "user") return "Lượt cuối phải là user";
  return null;
}

function defaultGenerate(apiKey) {
  const ai = new GoogleGenAI({ apiKey });
  return (request) => ai.models.generateContent(request);
}

/**
 * Handle one POST /api/chat body: { contents, context }.
 * Returns { status, json } so the same code serves Vercel and the Vite dev server.
 */
export async function handleChat(body, { apiKey, model = DEFAULT_MODEL, generate } = {}) {
  if (!apiKey && !generate) return { status: 503, json: { error: "not_configured" } };

  const contents = body?.contents;
  const invalid = validateContents(contents);
  if (invalid) return { status: 400, json: { error: "bad_request", message: invalid } };

  try {
    const response = await (generate ?? defaultGenerate(apiKey))({
      model,
      contents,
      config: {
        systemInstruction: buildSystemInstruction(body.context),
        tools: [{ functionDeclarations: TOOL_DECLARATIONS }],
        maxOutputTokens: 2048
      }
    });

    const candidate = response.candidates?.[0];
    const parts = candidate?.content?.parts;
    if (!parts?.length) {
      return {
        status: 200,
        json: {
          content: { role: "model", parts: [{ text: "Mình không trả lời được câu này. Bạn thử hỏi cách khác nhé." }] },
          finishReason: candidate?.finishReason ?? response.promptFeedback?.blockReason ?? "EMPTY"
        }
      };
    }
    // Return the model turn exactly as received: thought signatures must come back unchanged.
    return { status: 200, json: { content: { ...candidate.content, role: "model" }, finishReason: candidate.finishReason } };
  } catch (err) {
    // Check the HTTP status rather than `instanceof ApiError`: the SDK ships several builds,
    // and an error thrown by one is not an instance of the class exported by another.
    const status = err instanceof ApiError || typeof err?.status === "number" ? err.status : null;
    if (status === 429) return { status: 429, json: { error: "quota" } };
    if (status === 401 || status === 403) return { status: 503, json: { error: "bad_key" } };
    if (status) return { status: 502, json: { error: "model_error", message: String(err.message).slice(0, 300) } };
    return { status: 502, json: { error: "upstream_unreachable" } };
  }
}
