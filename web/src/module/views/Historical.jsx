import { useMemo, useState } from "react";
import { ResponsiveContainer, ComposedChart, Area, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { downloadCsv, formatValue, seriesFor } from "../aqi";
import { axisTick, tooltipStyle } from "./chartStyle";

export default function Historical({
  stationValues,
  selectedId,
  onSelect,
  cityAvg,
  models = [],
  selectedModelId,
  onSelectModel
}) {
  const [hours, setHours] = useState(24);
  const selected = stationValues.find((s) => s.id === selectedId) ?? stationValues[0];
  const modelLabel =
    models.find((m) => m.model_id === selectedModelId)?.display_name || selectedModelId || "model";

  const series = useMemo(
    () => seriesFor(selected, hours, cityAvg),
    [selected, hours, cityAvg]
  );

  const values = series.map((p) => p.pm25).filter((v) => v != null);
  const mean = values.length ? values.reduce((a, b) => a + b, 0) / values.length : null;
  const peak = series.reduce((best, p) => (p.pm25 != null && (best == null || p.pm25 > best.pm25) ? p : best), null);
  const low = series.reduce((best, p) => (p.pm25 != null && (best == null || p.pm25 < best.pm25) ? p : best), null);
  const latest = series[series.length - 1];

  function exportCsv() {
    const rows = [
      ["time", "pm2_5_observed", "pm2_5_predicted", "pm10_ug_m3"],
      ...series.map((p) => [p.ts, p.pm25 ?? "", p.pred ?? "", p.pm10 ?? ""])
    ];
    downloadCsv(`${selected.name.replace(/\s+/g, "_")}_${hours}h.csv`, rows);
  }

  return (
    <div className="view-grid">
      <article className="card">
        <div className="card-head">
          <div><h3>{selected?.name}</h3><p>Observed vs {modelLabel}</p></div>
          <div className="controls">
            <select className="select" value={selectedId} onChange={(e) => onSelect(Number(e.target.value))} aria-label="Chọn trạm">
              {stationValues.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
            {models.length > 0 && (
              <select className="select" value={selectedModelId} onChange={(e) => onSelectModel?.(e.target.value)} aria-label="Chọn mô hình">
                {models.map((m) => (
                  <option key={m.model_id} value={m.model_id}>{m.display_name || m.model_id}</option>
                ))}
              </select>
            )}
            <div className="segmented" role="group" aria-label="Khoảng thời gian">
              {[[24, "24H"], [168, "7D"]].map(([h, label]) => (
                <button key={h} type="button" className={hours === h ? "on" : ""} onClick={() => setHours(h)}>{label}</button>
              ))}
            </div>
            <button type="button" className="btn" onClick={exportCsv} disabled={!series.length}>Export CSV</button>
          </div>
        </div>

        <div className="who-row" style={{ marginBottom: 12 }}>
          <div><span className="eyebrow">MEAN</span><div className="stat-number">{formatValue(mean)}<small>µg/m³</small></div></div>
          <div><span className="eyebrow">PEAK</span><div className="stat-number">{formatValue(peak?.pm25)}<small>{peak?.full || ""}</small></div></div>
          <div><span className="eyebrow">LOW</span><div className="stat-number">{formatValue(low?.pm25)}<small>{low?.full || ""}</small></div></div>
          <div><span className="eyebrow">LATEST</span><div className="stat-number">{formatValue(latest?.pm25)}<small>{latest?.full || ""}</small></div></div>
        </div>

        <div className="chart-box bars">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="#eeebe3" vertical={false} />
              <XAxis dataKey="axis" tick={axisTick} tickLine={false} axisLine={false} minTickGap={26} />
              <YAxis tick={axisTick} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={tooltipStyle} labelFormatter={(_, p) => p?.[0]?.payload?.full} formatter={(v, name) => [`${Number(v).toFixed(1)} µg/m³`, name]} />
              <Legend />
              <Area type="monotone" dataKey="pm25" name="Observed" stroke="#2f6f5e" fill="#2f6f5e22" strokeWidth={2} connectNulls />
              <Line type="monotone" dataKey="pred" name="Predicted" stroke="#e8833a" strokeWidth={2} strokeDasharray="5 4" dot={false} connectNulls />
              <Line type="monotone" dataKey="city" name="City avg" stroke="#9a8f7a" strokeWidth={1.5} dot={false} connectNulls />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
      </article>
    </div>
  );
}
