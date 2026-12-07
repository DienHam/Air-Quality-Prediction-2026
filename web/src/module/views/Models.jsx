import { useMemo } from "react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell } from "recharts";
import { formatValue } from "../aqi";
import { axisTick, tooltipStyle } from "./chartStyle";

const FAMILY_COLOR = {
  foundation: "#2f6f5e",
  tree: "#3d6e9e",
  baseline: "#9a8f7a"
};

export default function Models({ models, selectedModelId, onSelectModel, compare }) {
  const rows = useMemo(() => {
    const fromCompare = compare?.payload?.metrics;
    if (Array.isArray(fromCompare) && fromCompare.length) {
      return [...fromCompare].sort((a, b) => (a.mae ?? 99) - (b.mae ?? 99));
    }
    return [...(models || [])]
      .map((m) => {
        const strict = m.metrics?.test_openaq_strict || m.metrics || {};
        return {
          model_id: m.model_id,
          display_name: m.display_name || m.model_id,
          family: m.family,
          mae: strict.mae,
          rmse: strict.rmse,
          skill_vs_b0: strict.skill_vs_b0,
          n: strict.n
        };
      })
      .sort((a, b) => (a.mae ?? 99) - (b.mae ?? 99));
  }, [models, compare]);

  const chart = rows
    .filter((r) => r.mae != null)
    .map((r) => ({ name: r.display_name || r.model_id, mae: Number(Number(r.mae).toFixed(2)), family: r.family, id: r.model_id }));

  return (
    <div className="view-grid two">
      <article className="card">
        <div className="card-head">
          <div>
            <h3>Model leaderboard</h3>
            <p>Test OpenAQ-strict · MAE µg/m³ (thấp hơn tốt hơn)</p>
          </div>
          <select
            className="select"
            value={selectedModelId}
            onChange={(e) => onSelectModel(e.target.value)}
            aria-label="Chọn mô hình hiển thị"
          >
            {rows.map((r) => (
              <option key={r.model_id} value={r.model_id}>
                {r.display_name || r.model_id}
              </option>
            ))}
          </select>
        </div>
        <div className="chart-box bars">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }}>
              <CartesianGrid stroke="#eeebe3" horizontal={false} />
              <XAxis type="number" tick={axisTick} tickLine={false} axisLine={false} />
              <YAxis type="category" dataKey="name" tick={axisTick} tickLine={false} axisLine={false} width={120} />
              <Tooltip contentStyle={tooltipStyle} formatter={(v) => [`${v} µg/m³`, "MAE"]} />
              <Bar dataKey="mae" radius={3} barSize={10}>
                {chart.map((c) => (
                  <Cell key={c.id} fill={c.id === selectedModelId ? "#e8833a" : FAMILY_COLOR[c.family] || "#888"} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </article>

      <article className="card">
        <div className="card-head">
          <div>
            <h3>Chi tiết metric</h3>
            <p>Skill dương = tốt hơn persistence B0</p>
          </div>
        </div>
        <div className="drawer-station-list" style={{ maxHeight: 360, overflow: "auto" }}>
          {rows.map((r) => {
            const skill = r.skill_vs_b0 == null ? null : Number(r.skill_vs_b0);
            return (
              <button
                type="button"
                key={r.model_id}
                className={`drawer-station ${r.model_id === selectedModelId ? "selected" : ""}`}
                onClick={() => onSelectModel(r.model_id)}
              >
                <span className="dot" style={{ background: FAMILY_COLOR[r.family] || "#999" }} />
                <span className="station-label">
                  {r.display_name || r.model_id}
                  <small>
                    {r.family || "model"} · n={r.n ?? "--"}
                    {skill == null ? "" : ` · skill ${(skill * 100).toFixed(1)}%`}
                  </small>
                </span>
                <strong>{formatValue(r.mae)}</strong>
              </button>
            );
          })}
        </div>
      </article>

      <p className="note span-2">
        Metric lấy từ `model_registry` / snapshot `model_compare` trong MongoDB. Forecast trên dashboard dùng mô hình đang chọn.
      </p>
    </div>
  );
}
