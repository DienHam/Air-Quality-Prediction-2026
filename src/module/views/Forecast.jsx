import { useEffect, useMemo, useState } from "react";
import { ResponsiveContainer, BarChart, Bar, Cell, LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine, Legend } from "recharts";
import { formatValue, seriesFor, timeParts } from "../aqi";
import { axisTick, tooltipStyle } from "./chartStyle";

const UP = "#e8833a";
const DOWN = "#5aa17f";

export default function Forecast({ city, stationValues, selectedId, onSelect, cityAvg }) {
  const [v4Data, setV4Data] = useState(null);
  const [v4StationId, setV4StationId] = useState(null);
  const [v4Status, setV4Status] = useState("loading");

  useEffect(() => {
    let cancelled = false;

    async function loadForecast() {
      try {
        const response = await fetch("/data/forecast_v4.json");
        if (!response.ok) throw new Error(`Forecast data returned HTTP ${response.status}`);
        const data = await response.json();
        if (!Array.isArray(data?.stations) || data.stations.length === 0) {
          throw new Error("Forecast data does not contain any stations");
        }
        if (cancelled) return;
        setV4Data(data);
        setV4StationId(data.stations[0].id);
        setV4Status("ready");
      } catch (error) {
        console.error("Trained forecast data error:", error);
        if (!cancelled) setV4Status("error");
      }
    }

    loadForecast();
    return () => {
      cancelled = true;
    };
  }, []);

  const selected = stationValues.find((s) => s.id === selectedId) ?? stationValues[0];

  const changes = stationValues
    .filter((s) => s.pm25 != null && s.nextHourPM25 != null)
    .map((s) => ({ name: s.name, delta: Number((s.nextHourPM25 - s.pm25).toFixed(1)) }))
    .sort((a, b) => b.delta - a.delta);
  const rising = changes.filter((c) => c.delta > 0.4).length;
  const falling = changes.filter((c) => c.delta < -0.4).length;
  const cityDelta = city.avg25 != null && city.avgNext != null ? city.avgNext - city.avg25 : null;

  const series = seriesFor(selected, 24, cityAvg);

  const v4Station = useMemo(() => {
    if (!v4Data?.stations?.length) return null;
    return v4Data.stations.find((s) => s.id === v4StationId) ?? v4Data.stations[0];
  }, [v4Data, v4StationId]);

  const v4Series = useMemo(() => {
    if (!v4Station?.series) return [];
    return v4Station.series.map((p) => {
      const { hm, full } = timeParts(p.targetHour);
      return { ...p, axis: hm, full };
    });
  }, [v4Station]);

  const latest = v4Station?.latestForecast;
  const stMetrics = v4Station?.testMetrics;
  const overallBest = v4Data?.benchmark?.find((b) => b.model === v4Data.bestModel);

  return (
    <div className="view-grid two">
      <article className="card">
        <span className="eyebrow">CITY AVERAGE · NEXT HOUR (OPEN-METEO LIVE)</span>
        <div className="forecast-pair">
          <div><small>Now</small><strong>{formatValue(city.avg25)}</strong></div>
          <span className="arrow">→</span>
          <div><small>+1 h</small><strong>{formatValue(city.avgNext)}</strong></div>
        </div>
        <p className={`delta ${cityDelta == null ? "" : cityDelta > 0.4 ? "up" : cityDelta < -0.4 ? "down" : ""}`}>
          {cityDelta == null
            ? "Chưa có số liệu dự báo"
            : Math.abs(cityDelta) < 0.5
              ? "Gần như không đổi"
              : `${cityDelta > 0 ? "Tăng" : "Giảm"} ${Math.abs(cityDelta).toFixed(1)} µg/m³`}
        </p>
      </article>

      <article className="card">
        <span className="eyebrow">DIRECTION ACROSS AREAS</span>
        <div className="who-row">
          <div><span className="eyebrow">RISING</span><div className="stat-number up">{rising}<small>khu vực</small></div></div>
          <div><span className="eyebrow">FALLING</span><div className="stat-number down">{falling}<small>khu vực</small></div></div>
        </div>
      </article>

      <article className="card">
        <div className="card-head">
          <div><h3>Change by area</h3><p>µg/m³ so với giờ hiện tại (Open-Meteo)</p></div>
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
          <div><h3>{selected?.name}</h3><p>24 giờ qua và giờ tiếp theo</p></div>
          <select className="select" value={selectedId} onChange={(e) => onSelect(Number(e.target.value))} aria-label="Chọn khu vực">
            {stationValues.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
        </div>
        <div className="chart-box bars">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
              <CartesianGrid stroke="#eeebe3" vertical={false} />
              <XAxis dataKey="axis" tick={axisTick} tickLine={false} axisLine={false} minTickGap={26} />
              <YAxis tick={axisTick} tickLine={false} axisLine={false} />
              <Tooltip contentStyle={tooltipStyle} labelFormatter={(_, p) => p?.[0]?.payload?.full} formatter={(v, name) => [`${Number(v).toFixed(1)} µg/m³`, name]} />
              <Line type="monotone" dataKey="hist" name="Measured" stroke="#2f6f5e" strokeWidth={2} dot={false} connectNulls />
              <Line type="monotone" dataKey="fc" name="Forecast" stroke={UP} strokeWidth={2} strokeDasharray="5 4" dot={{ r: 3, fill: UP }} connectNulls />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </article>

      {v4Status === "loading" && (
        <article className="card span-2">
          <p className="empty">Đang tải kết quả mô hình forecast đã train…</p>
        </article>
      )}

      {v4Status === "error" && (
        <article className="card span-2">
          <p className="empty">Không tải được dữ liệu mô hình forecast. Kiểm tra file public/data/forecast_v4.json.</p>
        </article>
      )}

      {v4Station && (
        <article className="card span-2">
          <div className="card-head">
            <div>
              <span className="eyebrow">SELF-TRAINED SEQUENCE MODEL · {v4Data.bestModel} (SEQ {v4Data.seqLen}H)</span>
              <h3>Dự báo chuỗi thời gian PyTorch — {v4Station.name}</h3>
              <p>Dự báo từ checkpoint đã train trên 3 trạm OpenAQ; không thay thế dữ liệu realtime của 12 khu vực bên trên.</p>
            </div>
            <select
              className="select"
              value={v4Station.id}
              onChange={(e) => setV4StationId(Number(e.target.value))}
              aria-label="Chọn trạm OpenAQ"
            >
              {v4Data.stations.map((s) => <option key={s.id} value={s.id}>{s.name}</option>)}
            </select>
          </div>

          <div className="stat-row">
            <div>
              <span className="eyebrow">SNAPSHOT +1H (N-BEATS)</span>
              <strong>{latest ? `${formatValue(latest.currentPm25)} → ${formatValue(latest.predNbeats)}` : "--"}</strong>
              <small>
                {latest
                  ? `${latest.deltaNbeats > 0 ? "+" : ""}${latest.deltaNbeats.toFixed(1)} µg/m³ · ${timeParts(latest.targetHour).full}`
                  : "Chưa có cửa sổ hợp lệ"}
              </small>
            </div>
            <div>
              <span className="eyebrow">STATION TEST MAE</span>
              <strong>{stMetrics ? `${stMetrics.nbeatsMae.toFixed(2)} µg/m³` : "--"}</strong>
              <small>{stMetrics ? `B0 persistence: ${stMetrics.b0Mae.toFixed(2)} (n=${stMetrics.n})` : ""}</small>
            </div>
            <div>
              <span className="eyebrow">SKILL VS B0</span>
              <strong>{stMetrics ? `+${(stMetrics.nbeatsSkill * 100).toFixed(1)}%` : "--"}</strong>
              <small>{overallBest ? `Toàn tập: +${(overallBest.skillVsB0 * 100).toFixed(1)}% (MAE ${overallBest.mae.toFixed(2)})` : ""}</small>
            </div>
            <div>
              <span className="eyebrow">LSTM / TFT (+1H)</span>
              <strong>{latest ? `${formatValue(latest.predLstm)} / ${formatValue(latest.predTft)}` : "--"}</strong>
              <small>{stMetrics ? `MAE ${stMetrics.lstmMae.toFixed(2)} / ${stMetrics.tftMae.toFixed(2)}` : ""}</small>
            </div>
          </div>

          <div className="chart-box tall" style={{ marginTop: 14 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={v4Series} margin={{ top: 8, right: 8, left: -18, bottom: 0 }}>
                <CartesianGrid stroke="#eeebe3" vertical={false} />
                <XAxis dataKey="axis" tick={axisTick} tickLine={false} axisLine={false} minTickGap={28} />
                <YAxis tick={axisTick} tickLine={false} axisLine={false} />
                <Tooltip contentStyle={tooltipStyle} labelFormatter={(_, p) => p?.[0]?.payload?.full} formatter={(v, name) => [`${Number(v).toFixed(1)} µg/m³`, name]} />
                <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="observed" name="Observed (OpenAQ)" stroke="#1d2320" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="nbeats" name="V4_NBEATS" stroke="#2f6f5e" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="b0" name="B0 Persistence" stroke="#9aa09b" strokeWidth={1.4} strokeDasharray="4 4" dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </article>
      )}

      {v4Data?.benchmark?.length > 0 && (
        <article className="card span-2">
          <div className="card-head">
            <div>
              <h3>Đối chiếu mô hình chuỗi V4 vs tham khảo bảng V1/V2</h3>
              <p>Đánh giá trên cùng tập test OpenAQ thuần (n = {v4Data.benchmark[0]?.n}, ngưỡng từ sau 23/09/2026)</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">n</th>
                  <th className="num">MAE (µg/m³)</th>
                  <th className="num">RMSE (µg/m³)</th>
                  <th className="num">Skill vs B0</th>
                </tr>
              </thead>
              <tbody>
                {v4Data.benchmark.map((row) => (
                  <tr key={row.model} className={row.model === v4Data.bestModel ? "selected" : ""}>
                    <td className="strong">{row.model}</td>
                    <td className="num">{row.n}</td>
                    <td className="num strong">{row.mae.toFixed(3)}</td>
                    <td className="num">{row.rmse.toFixed(3)}</td>
                    <td className={`num ${row.skillVsB0 > 0 ? "down" : ""}`}>
                      {row.skillVsB0 >= 0 ? `+${(row.skillVsB0 * 100).toFixed(2)}%` : `${(row.skillVsB0 * 100).toFixed(2)}%`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </article>
      )}

      <p className="note span-2">
        Phần trên hiển thị số liệu thời gian thực từ Open-Meteo cho 12 quận nội thành; phần dưới là kết quả kiểm thử và suy luận thực tế từ mô hình chuỗi tự huấn luyện của dự án (PyTorch V4 N-BEATS / LSTM / TFT) trên dữ liệu trạm OpenAQ Hà Nội.
      </p>
    </div>
  );
}
