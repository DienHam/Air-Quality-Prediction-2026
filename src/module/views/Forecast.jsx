import { ResponsiveContainer, BarChart, Bar, Cell, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine } from "recharts";
import { formatValue, seriesFor } from "../aqi";
import { axisTick, tooltipStyle } from "./chartStyle";
import { useLanguage } from "../../i18n/LanguageContext";

const UP = "#e8833a";
const DOWN = "#5aa17f";

export default function Forecast({
  city,
  stationValues,
  selectedId,
  onSelect,
  cityAvg,
  models = [],
  selectedModelId,
  onSelectModel,
  modelLabel
}) {
  const { t } = useLanguage();
  const selected = stationValues.find((s) => s.id === selectedId) ?? stationValues[0];

  const changes = stationValues
    .filter((s) => s.pm25 != null && s.nextHourPM25 != null)
    .map((s) => ({ name: s.name, delta: Number((s.nextHourPM25 - s.pm25).toFixed(1)) }))
    .sort((a, b) => b.delta - a.delta);
  const rising = changes.filter((c) => c.delta > 0.4).length;
  const falling = changes.filter((c) => c.delta < -0.4).length;
  const cityDelta = city.avg25 != null && city.avgNext != null ? city.avgNext - city.avg25 : null;

  const series = seriesFor(selected, 24, cityAvg);

  return (
    <div className="view-grid two">
      <article className="card">
        <span className="eyebrow">{t("forecast.city", { model: String(modelLabel || "MODEL").toUpperCase() })}</span>
        <div className="forecast-pair">
          <div><small>{t("forecast.now")}</small><strong>{formatValue(city.avg25)}</strong></div>
          <span className="arrow">→</span>
          <div><small>+1 h</small><strong>{formatValue(city.avgNext)}</strong></div>
        </div>
        <p className={`delta ${cityDelta == null ? "" : cityDelta > 0.4 ? "up" : cityDelta < -0.4 ? "down" : ""}`}>
          {cityDelta == null
            ? t("forecast.noFc")
            : Math.abs(cityDelta) < 0.5
              ? t("forecast.flat")
              : cityDelta > 0
                ? t("forecast.up", { n: Math.abs(cityDelta).toFixed(1) })
                : t("forecast.down", { n: Math.abs(cityDelta).toFixed(1) })}
        </p>
      </article>

      <article className="card">
        <span className="eyebrow">{t("forecast.direction")}</span>
        <div className="who-row">
          <div><span className="eyebrow">{t("forecast.rising")}</span><div className="stat-number up">{rising}<small>{t("forecast.areas")}</small></div></div>
          <div><span className="eyebrow">{t("forecast.falling")}</span><div className="stat-number down">{falling}<small>{t("forecast.areas")}</small></div></div>
        </div>
      </article>

      <article className="card">
        <div className="card-head">
          <div><h3>{t("forecast.changeTitle")}</h3><p>{t("forecast.changeSub")}</p></div>
        </div>
        <div className="chart-box bars">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={changes} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }}>
              <CartesianGrid stroke="#eeebe3" horizontal={false} />
              <XAxis type="number" tick={axisTick} tickLine={false} axisLine={false} />
              <YAxis type="category" dataKey="name" tick={axisTick} tickLine={false} axisLine={false} width={96} />
              <ReferenceLine x={0} stroke="#c9c5b8" />
              <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "#f3f1ea" }} formatter={(v) => `${v > 0 ? "+" : ""}${v} µg/m³`} />
              <Bar dataKey="delta" radius={3} barSize={10}>
                {changes.map((c) => <Cell key={c.name} fill={c.delta > 0 ? UP : DOWN} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </article>

      <article className="card">
        <div className="card-head">
          <div><h3>{selected?.name}</h3><p>{t("forecast.last24")}</p></div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            <select className="select" value={selectedModelId} onChange={(e) => onSelectModel(e.target.value)} aria-label={t("forecast.pickModel")}>
              {models.map((m) => <option key={m.model_id} value={m.model_id}>{m.display_name || m.model_id}</option>)}
            </select>
            <select className="select" value={selectedId} onChange={(e) => onSelect(Number(e.target.value))} aria-label={t("forecast.pickArea")}>
              {stationValues.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
          </div>
        </div>
        <div className="chart-box bars">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="#eeebe3" vertical={false} />
              <XAxis dataKey="axis" tick={axisTick} tickLine={false} axisLine={false} minTickGap={26} />
              <YAxis tick={axisTick} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={tooltipStyle} labelFormatter={(_, p) => p?.[0]?.payload?.full} formatter={(v, name) => [`${Number(v).toFixed(1)} µg/m³`, name]} />
              <Line type="monotone" dataKey="hist" name={t("dash.measured")} stroke="#2f6f5e" strokeWidth={2} dot={false} connectNulls />
              <Line type="monotone" dataKey="fc" name={modelLabel || t("dash.forecastLine")} stroke={UP} strokeWidth={2} strokeDasharray="5 4" dot={{ r: 3, fill: UP }} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </article>

      <p className="note span-2">
        {t("forecast.note", { model: modelLabel || t("history.model") })}
      </p>
    </div>
  );
}
