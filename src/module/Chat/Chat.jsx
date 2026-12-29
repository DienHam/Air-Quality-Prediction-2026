import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { IconClose, IconSend, IconSpark, IconStations } from "../Icons";
import { adviceFor, statusFor } from "../aqi";
import { AgentError, askAgent } from "./agent";
import { runTool } from "./tools";
import { useLanguage } from "../../i18n/LanguageContext";
import "./Chat.css";

const normalize = (text) =>
  text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/đ/g, "d");

const fmt = (value) => (value == null || !Number.isFinite(Number(value)) ? null : Number(value).toFixed(1));

const hasAny = (text, words) => words.some((word) => text.includes(word));

const PERSONAL = ["o day", "cho toi", "gan toi", "bay gio", "hien tai", "the nao", "ra ngoai", "khau trang", "chay bo", "tap the duc", "here", "near me", "outside", "mask"];

function reply(question, { stations, selected, nearest, outside, modelLabel, t }) {
  const q = normalize(question);
  const withData = stations.filter((s) => fmt(s.pm25) != null);
  const named = stations.find((s) => q.includes(normalize(s.name)));

  if (outside && !named && !q.includes("ha noi") && !q.includes("hanoi") && hasAny(q, PERSONAL)) {
    return t("chat.outside");
  }
  const target = named ?? nearest ?? selected;
  const where = (s) => (s === nearest && !named ? t("chat.nearestWhere", { name: s.name }) : s.name);

  const wantsForecast = hasAny(q, ["du bao", "gio toi", "gio sau", "tiep theo", "sap toi", "forecast", "next hour", "next-hour"]);
  const needsData = named || wantsForecast || hasAny(q, ["cao nhat", "te nhat", "sach nhat", "thap nhat", "trung binh", "ra ngoai", "khau trang", "suc khoe", "tap the duc", "hien tai", "bay gio", "bao nhieu", "highest", "lowest", "average", "outside", "mask"]);

  if (needsData && !withData.length) {
    return t("chat.noData");
  }

  if (wantsForecast) {
    const now = fmt(target?.pm25);
    const next = fmt(target?.nextHourPM25);
    if (now == null || next == null) return t("chat.noFc", { name: target?.name ?? t("chat.thisArea") });
    const diff = Number(next) - Number(now);
    const trend = Math.abs(diff) < 0.5 ? t("chat.flat") : diff > 0 ? t("chat.rise", { n: diff.toFixed(1) }) : t("chat.fall", { n: Math.abs(diff).toFixed(1) });
    return t("chat.fc", { name: where(target), next, trend, now, model: modelLabel || t("chat.selected") });
  }

  if (hasAny(q, ["cao nhat", "te nhat", "o nhiem nhat", "nhieu bui nhat", "highest"])) {
    const top = [...withData].sort((a, b) => b.pm25 - a.pm25)[0];
    return t("chat.highest", { name: top.name, value: fmt(top.pm25), level: statusFor(top.pm25, t).label });
  }

  if (hasAny(q, ["sach nhat", "tot nhat", "thap nhat", "it bui nhat", "lowest"])) {
    const low = [...withData].sort((a, b) => a.pm25 - b.pm25)[0];
    return t("chat.lowest", { name: low.name, value: fmt(low.pm25), level: statusFor(low.pm25, t).label });
  }

  if (hasAny(q, ["trung binh", "average", "ca ha noi", "toan thanh pho"])) {
    const avg = withData.reduce((sum, s) => sum + Number(s.pm25), 0) / withData.length;
    return t("chat.average", { n: withData.length, value: avg.toFixed(1), level: statusFor(avg, t).label });
  }

  if (hasAny(q, ["ra ngoai", "khau trang", "suc khoe", "tap the duc", "chay bo", "nen ", "outside", "mask", "health"])) {
    const value = fmt(target?.pm25);
    if (value == null) return adviceFor("unknown", t);
    const status = statusFor(target.pm25, t);
    return t("chat.advice", { name: where(target), value, level: status.label, advice: adviceFor(status.className, t) });
  }

  if (!named && nearest && hasAny(q, PERSONAL.slice(0, 6))) {
    const value = fmt(nearest.pm25);
    if (value != null) return t("chat.personal", { name: where(nearest), value, level: statusFor(nearest.pm25, t).label });
  }

  if (named) {
    const value = fmt(named.pm25);
    if (value == null) return t("chat.namedEmpty", { name: named.name });
    return t("chat.named", { name: named.name, pm25: value, level: statusFor(named.pm25, t).label, pm10: fmt(named.pm10) ?? "--" });
  }

  if (hasAny(q, ["pm2.5", "pm25", "la gi", "bui min", "what is"])) {
    return t("chat.what");
  }

  if (hasAny(q, ["xin chao", "chao", "hello", "hi "]) || q.trim() === "hi") {
    return t("chat.hello");
  }

  if (hasAny(q, ["cam on", "thanks"])) return t("chat.thanks");

  return t("chat.unknown");
}

function LocationBar({ location, onShow, t }) {
  const { status, nearest, outside, farFromStation } = location;
  const privacy = t("chat.locPrivacy");
  const off = (
    <button type="button" className="chat-loc-off" onClick={location.disable} aria-label={t("chat.locOff")} title={t("chat.locOff")}>
      <IconClose size={12} />
    </button>
  );

  if (outside) {
    return (
      <div className="chat-loc far" title={t("chat.locOutsideTitle")}>
        <IconStations size={14} />
        <span className="chat-loc-main">{t("chat.locOutside")}</span>
        {off}
      </div>
    );
  }

  if (status === "ready" && nearest) {
    const km = nearest.km < 1 ? "< 1" : nearest.km.toFixed(1);
    return (
      <div className={`chat-loc ${farFromStation ? "far" : "on"}`} title={privacy}>
        <IconStations size={14} />
        <button type="button" className="chat-loc-main" onClick={onShow} title={t("chat.showOnMap")}>
          {t("chat.near")} <strong>{nearest.station.name}</strong> · {km} km{farFromStation ? ` ${t("chat.nearFar")}` : ""}
        </button>
        {off}
      </div>
    );
  }

  const text = {
    locating: t("chat.locating"),
    denied: t("chat.denied"),
    unavailable: t("chat.unavailable"),
    error: t("chat.locError")
  }[status];

  if (status === "locating" || status === "denied" || status === "unavailable") {
    return <div className="chat-loc muted"><IconStations size={14} /><span className="chat-loc-main">{text}</span></div>;
  }

  return (
    <div className="chat-loc">
      <button type="button" className="chat-loc-ask" onClick={location.request} title={privacy}>
        <IconStations size={14} />
        {status === "error" ? text : t("chat.useLocation")}
      </button>
    </div>
  );
}

export default function Chat({ stations, selected, city, cityAvg, lastUpdate, view, location, modelLabel, onNavigate, onSelectStation }) {
  const { lang, t } = useLanguage();
  const [messages, setMessages] = useState([
    { id: 0, from: "bot", text: t("chat.welcome") }
  ]);
  const [draft, setDraft] = useState("");
  const [typing, setTyping] = useState(false);
  const [step, setStep] = useState("");
  const endRef = useRef(null);
  const nextId = useRef(1);
  const history = useRef([]);
  const abortRef = useRef(null);

  const live = useRef(null);
  useLayoutEffect(() => {
    live.current = { stations, selected, city, cityAvg, lastUpdate, view, location, modelLabel, onNavigate, onSelectStation, lang, t };
  });

  useEffect(() => {
    setMessages([{ id: 0, from: "bot", text: t("chat.welcome") }]);
    nextId.current = 1;
    history.current = [];
  }, [lang, t]);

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
        modelLabel: d.modelLabel,
        lang: d.lang,
        t: d.t,
        actions: { navigate: d.onNavigate, selectStation: d.onSelectStation }
      };
    };

    try {
      const result = await askAgent({
        history: history.current,
        question,
        context: () => {
          const { view: page, selected: sel, location: loc, lang: uiLang, modelLabel: model } = live.current;
          let near = {};
          if (loc?.outside) near = { outside: true };
          else if (loc?.status === "ready" && loc.nearest) {
            near = { near: loc.nearest.station.name, nearKm: Math.round(loc.nearest.km * 10) / 10, far: loc.farFromStation };
          }
          return { view: page, station: sel?.name, lang: uiLang, model, ...near };
        },
        runTool: (name, args) => runTool(name, args, ctx()),
        onStep: (name) => setStep(t(`chat.tools.${name}`) || t("chat.looking")),
        signal: abortRef.current.signal
      });
      history.current = result.history;
      add("bot", result.text || t("chat.noAnswer"), { tools: result.tools });
    } catch (err) {
      if (err.name === "AbortError") return;
      const reason = err instanceof AgentError ? t(`chat.reasons.${err.code}`) : null;
      const d = live.current;
      const nearId = d.location?.nearest?.station.id ?? null;
      const nearest = d.stations.find((st) => st.id === nearId) ?? null;
      add("bot", reply(question, { stations: d.stations, selected: d.selected, nearest, outside: d.location?.outside, modelLabel: d.modelLabel, t: d.t }), {
        note: reason ? t("chat.fallbackReason", { reason }) : t("chat.fallback")
      });
    } finally {
      setTyping(false);
      setStep("");
    }
  }

  const suggestions = t("chat.suggestions");

  return (
    <section className="chat" aria-label={t("chat.label")}>
      <header className="chat-head">
        <span className="chat-avatar"><IconSpark size={18} /></span>
        <div>
          <h2>{t("chat.assistant")}</h2>
          <p>{t("chat.fromGemini")}</p>
        </div>
      </header>

      <LocationBar
        location={location}
        t={t}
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
          <div className="bubble bot typing" aria-label={t("chat.typing")}>
            <i /><i /><i />
            {step && <span className="typing-step">{step}</span>}
          </div>
        )}
        <div ref={endRef} />
      </div>

      <div className="chat-suggest">
        {suggestions.map((s) => (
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
          placeholder={t("chat.placeholder")}
          aria-label={t("chat.question")}
        />
        <button type="submit" disabled={!draft.trim() || typing} aria-label={t("chat.send")}>
          <IconSend size={18} />
        </button>
      </form>
    </section>
  );
}
