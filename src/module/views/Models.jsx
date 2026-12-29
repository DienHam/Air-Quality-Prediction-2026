import { useMemo } from "react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell } from "recharts";
import { formatValue } from "../aqi";
import { axisTick, tooltipStyle } from "./chartStyle";
import { useLanguage } from "../../i18n/LanguageContext";

const FAMILY_COLOR = {
  foundation: "#2f6f5e",
  sequence: "#3d6e9e",
  tree: "#c47b3a",
  linear: "#7a6aa6",
  baseline: "#9a8f7a"
};

export default function Models({ models, selectedModelId, onSelectModel }) {
  const { t } = useLanguage();
  const rows = useMemo(
    () => [...(models || [])].sort((a, b) => (a.mae ?? 99) - (b.mae ?? 99)),
    [models]
  );

  const chart = rows
    .filter((r) => r.mae != null)
    .map((r) => ({
      name: r.display_name || r.model_id,
      mae: Number(Number(r.mae).toFixed(2)),
      family: r.family,
      id: r.model_id
    }));

  const selected = rows.find((r) => r.model_id === selectedModelId) ?? rows[0];

  return (
    <div className="view-grid two">
      <article className="card">
        <div className="card-head">
          <div>
            <h3>{t("models.title")}</h3>
            <p>{t("models.sub")}</p>
          </div>
          <select
            className="select"
            value={selectedModelId}
            onChange={(e) => onSelectModel(e.target.value)}
            aria-label={t("models.pick")}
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
            <h3>{selected?.display_name || t("models.detail")}</h3>
            <p>{t("models.skillNote")}</p>
          </div>
        </div>
        <div className="table-wrap short">
          <table className="data-table">
            <thead>
              <tr>
                <th>{t("models.model")}</th>
                <th>{t("models.branch")}</th>
                <th className="num">MAE</th>
                <th className="num">RMSE</th>
                <th className="num">Skill</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const skill = r.skill_vs_b0 == null ? null : Number(r.skill_vs_b0);
                return (
                  <tr
                    key={r.model_id}
                    className={r.model_id === selectedModelId ? "selected" : ""}
                    onClick={() => onSelectModel(r.model_id)}
                  >
                    <td>
                      {r.display_name || r.model_id}
                      <div className="note" style={{ marginTop: 2 }}>
                        {r.family}
                        {r.has_preds ? "" : t("models.noSeries")}
                      </div>
                    </td>
                    <td>{r.branch || "--"}</td>
                    <td className="num strong">{formatValue(r.mae)}</td>
                    <td className="num">{formatValue(r.rmse)}</td>
                    <td className="num">{skill == null ? "--" : `${(skill * 100).toFixed(1)}%`}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </article>

      <p className="note span-2">
        {t("models.note")}
      </p>
    </div>
  );
}
