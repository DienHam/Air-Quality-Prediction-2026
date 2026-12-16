import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { IconClose, IconSend, IconSpark, IconStations } from "../Icons";
import { ADVICE, statusFor } from "../aqi";
import { AgentError, askAgent } from "./agent";
import { TOOL_LABELS, runTool } from "./tools";
import "./Chat.css";

const SUGGESTIONS = [
  "Trạm nào đang cao nhất?",
  "PM2.5 trung bình Hà Nội?",
  "Dự báo giờ tới",
  "Có nên ra ngoài không?"
];

const normalize = (text) =>
  text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/đ/g, "d");

const fmt = (value) => (value == null || !Number.isFinite(Number(value)) ? null : Number(value).toFixed(1));

const hasAny = (text, words) => words.some((word) => text.includes(word));

const FALLBACK_REASON = {
  not_configured: "chưa cấu hình GEMINI_API_KEY",
  bad_key: "API key không hợp lệ",
  quota: "đã hết lượt miễn phí của Gemini, thử lại sau",
  rate_limited: "hỏi quá nhanh, chờ một chút",
  network: "không kết nối được máy chủ"
};

// Rule-based answers from the data on screen. Used when the Gemini assistant is unavailable.
const PERSONAL = ["o day", "cho toi", "gan toi", "bay gio", "hien tai", "the nao", "ra ngoai", "khau trang", "chay bo", "tap the duc"];

function reply(question, { stations, selected, nearest, outside }) {
  const q = normalize(question);
  const withData = stations.filter((s) => fmt(s.pm25) != null);
  const named = stations.find((s) => q.includes(normalize(s.name)));

  if (outside && !named && !q.includes("ha noi") && hasAny(q, PERSONAL)) {
    return "Mình chỉ hỗ trợ Hà Nội, và bạn đang ở ngoài Hà Nội nên mình không có số liệu cho chỗ bạn. Bạn có thể hỏi về một khu vực cụ thể của Hà Nội, ví dụ “Nhân Chính thế nào?”.";
  }
  const target = named ?? nearest ?? selected;
  const where = (s) => (s === nearest && !named ? `${s.name} (khu vực gần bạn nhất)` : s.name);

  const wantsForecast = hasAny(q, ["du bao", "gio toi", "gio sau", "tiep theo", "sap toi", "forecast"]);
  const needsData = named || wantsForecast || hasAny(q, ["cao nhat", "te nhat", "sach nhat", "thap nhat", "trung binh", "ra ngoai", "khau trang", "suc khoe", "tap the duc", "hien tai", "bay gio", "bao nhieu"]);

  if (needsData && !withData.length) {
    return "Mình chưa nhận được dữ liệu trực tiếp. Bạn thử tải lại trang hoặc kiểm tra kết nối mạng nhé.";
  }

  if (wantsForecast) {
    const now = fmt(target?.pm25);
    const next = fmt(target?.nextHourPM25);
    if (now == null || next == null) return `Chưa có số liệu dự báo cho ${target?.name ?? "khu vực này"}.`;
    const diff = Number(next) - Number(now);
    const trend = Math.abs(diff) < 0.5 ? "gần như không đổi" : diff > 0 ? `tăng ${diff.toFixed(1)}` : `giảm ${Math.abs(diff).toFixed(1)}`;
    return `Giờ tới tại ${where(target)}, PM2.5 dự kiến khoảng ${next} µg/m³ (${trend} so với hiện tại ${now}).\nSố liệu t+1 lấy từ nhãn crawl (pm25_next).`;
  }

  if (hasAny(q, ["cao nhat", "te nhat", "o nhiem nhat", "nhieu bui nhat", "highest"])) {
    const top = [...withData].sort((a, b) => b.pm25 - a.pm25)[0];
    return `${top.name} đang cao nhất với PM2.5 ${fmt(top.pm25)} µg/m³ (${statusFor(top.pm25).label}).`;
  }

  if (hasAny(q, ["sach nhat", "tot nhat", "thap nhat", "it bui nhat", "lowest"])) {
    const low = [...withData].sort((a, b) => a.pm25 - b.pm25)[0];
    return `${low.name} đang thấp nhất với PM2.5 ${fmt(low.pm25)} µg/m³ (${statusFor(low.pm25).label}).`;
  }

  if (hasAny(q, ["trung binh", "average", "ca ha noi", "toan thanh pho"])) {
    const avg = withData.reduce((sum, s) => sum + Number(s.pm25), 0) / withData.length;
    return `PM2.5 trung bình của ${withData.length} khu vực là ${avg.toFixed(1)} µg/m³ (${statusFor(avg).label}).`;
  }

  if (hasAny(q, ["ra ngoai", "khau trang", "suc khoe", "tap the duc", "chay bo", "nen "])) {
    const value = fmt(target?.pm25);
    if (value == null) return ADVICE.unknown;
    return `Tại ${where(target)}, PM2.5 đang là ${value} µg/m³ (${statusFor(target.pm25).label}).\n${ADVICE[statusFor(target.pm25).className]}`;
  }

  if (!named && nearest && hasAny(q, PERSONAL.slice(0, 6))) {
    const value = fmt(nearest.pm25);
    if (value != null) return `Theo vị trí của bạn, ${where(nearest)} đang có PM2.5 ${value} µg/m³ (${statusFor(nearest.pm25).label}).`;
  }

  if (named) {
    const value = fmt(named.pm25);
    if (value == null) return `Chưa có số liệu cho ${named.name}.`;
    return `${named.name}: PM2.5 ${value} µg/m³ (${statusFor(named.pm25).label}), PM10 ${fmt(named.pm10) ?? "--"} µg/m³.`;
  }

  if (hasAny(q, ["pm2.5", "pm25", "la gi", "bui min"])) {
    return "PM2.5 là các hạt bụi có đường kính dưới 2,5 micromet, nhỏ đến mức đi sâu vào phổi và máu. Đơn vị đo là µg/m³. Trên bản đồ này: dưới 25 là tốt, 25–49 trung bình, 50–99 cao, từ 100 là rất cao.";
  }

  if (hasAny(q, ["xin chao", "chao", "hello", "hi "]) || q.trim() === "hi") {
    return "Chào bạn! Bạn muốn xem khu vực nào, hay hỏi về mức cao nhất, trung bình, dự báo giờ tới?";
  }

  if (hasAny(q, ["cam on", "thanks"])) return "Không có gì! Cần xem thêm gì cứ hỏi mình nhé.";

  return "Mình chưa hiểu câu này. Bạn có thể hỏi về một khu vực (ví dụ “Nhân Chính”), mức cao nhất/thấp nhất, trung bình, dự báo giờ tới hoặc lời khuyên khi ra ngoài.";
}

function LocationBar({ location, onShow }) {
  const { status, nearest, outside, farFromStation } = location;
  const privacy = "Chỉ tên khu vực gần nhất được gửi cho trợ lý, tọa độ của bạn không rời khỏi trình duyệt.";
  const off = (
    <button type="button" className="chat-loc-off" onClick={location.disable} aria-label="Tắt dùng vị trí" title="Tắt dùng vị trí">
      <IconClose size={12} />
    </button>
  );

  if (outside) {
    return (
      <div className="chat-loc far" title="Trợ lý chỉ hỗ trợ Hà Nội">
        <IconStations size={14} />
        <span className="chat-loc-main">Bạn đang ở ngoài Hà Nội · trợ lý chỉ hỗ trợ Hà Nội</span>
        {off}
      </div>
    );
  }

  if (status === "ready" && nearest) {
    const km = nearest.km < 1 ? "< 1" : nearest.km.toFixed(1);
    return (
      <div className={`chat-loc ${farFromStation ? "far" : "on"}`} title={privacy}>
        <IconStations size={14} />
        <button type="button" className="chat-loc-main" onClick={onShow} title="Xem khu vực này trên bản đồ">
          Gần <strong>{nearest.station.name}</strong> · {km} km{farFromStation ? " (xa trạm)" : ""}
        </button>
        {off}
      </div>
    );
  }

  const text = {
    locating: "Đang xác định vị trí…",
    denied: "Trình duyệt đang chặn vị trí. Bật lại trong cài đặt trang web.",
    unavailable: "Trình duyệt này không định vị được (cần HTTPS).",
    error: "Không lấy được vị trí. Thử lại?"
  }[status];

  if (status === "locating" || status === "denied" || status === "unavailable") {
    return <div className="chat-loc muted"><IconStations size={14} /><span className="chat-loc-main">{text}</span></div>;
  }

  return (
    <div className="chat-loc">
      <button type="button" className="chat-loc-ask" onClick={location.request} title={privacy}>
        <IconStations size={14} />
        {status === "error" ? text : "Dùng vị trí của tôi cho câu hỏi chung chung"}
      </button>
    </div>
  );
}

export default function Chat({ stations, selected, city, cityAvg, lastUpdate, view, location, onNavigate, onSelectStation }) {
  const [messages, setMessages] = useState([
    {
      id: 0,
      from: "bot",
      text: "Xin chào! Mình trả lời về chất lượng không khí tại các trạm OpenAQ Hà Nội dựa trên số liệu crawl đang hiển thị. Thử một gợi ý bên dưới nhé."
    }
  ]);
  const [draft, setDraft] = useState("");
  const [typing, setTyping] = useState(false);
  const [step, setStep] = useState("");
  const endRef = useRef(null);
  const nextId = useRef(1);
  const history = useRef([]); // Gemini conversation (contents)
  const abortRef = useRef(null);

  // Tools read the latest dashboard data even if it refreshes mid-conversation.
  const live = useRef(null);
  useLayoutEffect(() => {
    live.current = { stations, selected, city, cityAvg, lastUpdate, view, location, onNavigate, onSelectStation };
  });

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, typing, step]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const add = (from, text, extra = {}) =>
    setMessages((list) => [...list, { id: nextId.current++, from, text, ...extra }]);

  async function send(text) {
    const question = text.trim();
    if (!question || typing) return;
    add("user", question);
    setDraft("");
    setTyping(true);
    setStep("");
    abortRef.current = new AbortController();

    const ctx = () => {
      const d = live.current;
      return {
        stationValues: d.stations,
        city: d.city,
        cityAvg: d.cityAvg,
        lastUpdate: d.lastUpdate,
        location: d.location,
        actions: { navigate: d.onNavigate, selectStation: d.onSelectStation }
      };
    };

    try {
      const result = await askAgent({
        history: history.current,
        question,
        context: () => {
          const { view: page, selected: sel, location: loc } = live.current;
          // Never coordinates: inside Hanoi the nearest area and a rounded distance, outside only a flag.
          let near = {};
          if (loc?.outside) near = { outside: true };
          else if (loc?.status === "ready" && loc.nearest) {
            near = { near: loc.nearest.station.name, nearKm: Math.round(loc.nearest.km * 10) / 10, far: loc.farFromStation };
          }
          return { view: page, station: sel?.name, ...near };
        },
        runTool: (name, args) => runTool(name, args, ctx()),
        onStep: (name) => setStep(TOOL_LABELS[name] ?? "Đang tra cứu…"),
        signal: abortRef.current.signal
      });
      history.current = result.history;
      add("bot", result.text, { tools: result.tools });
    } catch (err) {
      if (err.name === "AbortError") return;
      const reason = err instanceof AgentError ? FALLBACK_REASON[err.code] : null;
      const d = live.current;
      const nearId = d.location?.nearest?.station.id ?? null;
      const nearest = d.stations.find((st) => st.id === nearId) ?? null;
      add("bot", reply(question, { stations: d.stations, selected: d.selected, nearest, outside: d.location?.outside }), {
        note: `Trả lời nhanh theo luật vì trợ lý AI ${reason ? `tạm không dùng được (${reason})` : "đang gặp lỗi"}.`
      });
    } finally {
      setTyping(false);
      setStep("");
    }
  }

  return (
    <section className="chat" aria-label="Air quality assistant">
      <header className="chat-head">
        <span className="chat-avatar"><IconSpark size={18} /></span>
        <div>
          <h2>Hanoi Air Assistant</h2>
          <p>Gemini · trả lời từ số liệu đang hiển thị</p>
        </div>
      </header>

      <LocationBar
        location={location}
        onShow={() => {
          onSelectStation(location.nearest.station.id);
          onNavigate("Map");
        }}
      />

      <div className="chat-log" role="log" aria-live="polite">
        {messages.map((m) => (
          <div key={m.id} className={`bubble ${m.from}`}>
            {m.text}
            {m.note && <small className="bubble-note">{m.note}</small>}
          </div>
        ))}
        {typing && (
          <div className="bubble bot typing" aria-label="Đang trả lời">
            <i /><i /><i />
            {step && <span className="typing-step">{step}</span>}
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="chat-suggest">
        {SUGGESTIONS.map((s) => (
          <button key={s} type="button" onClick={() => send(s)}>{s}</button>
        ))}
      </div>

      <form
        className="chat-input"
        onSubmit={(event) => {
          event.preventDefault();
          send(draft);
        }}
      >
        <input
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          placeholder="Hỏi về chất lượng không khí…"
          aria-label="Câu hỏi"
        />
        <button type="submit" disabled={!draft.trim() || typing} aria-label="Gửi">
          <IconSend size={18} />
        </button>
      </form>
    </section>
  );
}
