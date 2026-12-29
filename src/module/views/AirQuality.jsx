import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend } from "recharts";
import { BANDS, adviceFor, formatValue, statusFor } from "../aqi";
import { axisTick, tooltipStyle } from "./chartStyle";
import { useLanguage } from "../../i18n/LanguageContext";

const WHO_PM25 = 15;
const WHO_PM10 = 45;

export default function AirQuality({ city, stationValues }) {
  const { t } = useLanguage();
  const withData = stationValues.filter((s) => s.pm25 != null);
  const total = withData.length || 1;
  const counts = BANDS.map((band) => ({
    ...band,
    label: t(`bands.${band.className}`),
    count: withData.filter((s) => statusFor(s.pm25, t).className === band.className).length
  }));
  const overPm25 = withData.filter((s) => s.pm25 > WHO_PM25).length;
  const overPm10 = stationValues.filter((s) => s.pm10 != null && s.pm10 > WHO_PM10).length;
  const avgStatus = statusFor(city.avg25, t);

  const compare = [...withData]
    .sort((a, b) => b.pm25 - a.pm25)
    .map((s) => ({ name: s.name, pm25: Number(s.pm25.toFixed(1)), pm10: s.pm10 == null ? null : Number(s.pm10.toFixed(1)) }));

  return (
    <div className="view-grid two">
      <article className="card">
        <div className="card-head">
          <div><h3>{t("air.distTitle")}</h3><p>{t("air.distSub")}</p></div>
        </div>
        <div className="band-bar" role="img" aria-label={t("air.distAria")}>
          {counts.map((b) => b.count > 0 && <i key={b.className} style={{ flex: b.count, background: b.color }} />)}
        </div>
        <ul className="band-list">
          {counts.map((b) => (
            <li key={b.className}>
              <span className="dot" style={{ background: b.color }} />
              <span className="band-name">{b.label}<small>{b.range} µg/m³</small></span>
              <strong>{b.count}</strong>
              <small>{Math.round((b.count / total) * 100)}%</small>
            </li>
          ))}
        </ul>
      </article>

      <article className="card">
        <div className="card-head">
          <div><h3>{t("air.whoTitle")}</h3><p>{t("air.whoSub")}</p></div>
        </div>
        <div className="who-row">
          <div>
            <span className="eyebrow">PM2.5 &gt; {WHO_PM25}</span>
            <div className="stat-number">{overPm25}<small>/ {withData.length} {t("air.areas")}</small></div>
          </div>
          <div>
            <span className="eyebrow">PM10 &gt; {WHO_PM10}</span>
            <div className="stat-number">{overPm10}<small>/ {withData.length} {t("air.areas")}</small></div>
          </div>
        </div>
        <p className="note">
          {city.avg25 == null
            ? t("air.noData")
            : t("air.whoNote", { value: formatValue(city.avg25), times: (city.avg25 / WHO_PM25).toFixed(1) })}
        </p>
      </article>

      <article className="card span-2">
        <div className="card-head">
          <div><h3>{t("air.compareTitle")}</h3><p>{t("air.compareSub")}</p></div>
        </div>
        <div className="chart-box bars">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={compare} layout="vertical" margin={{ top: 4, right: 16, left: 8, bottom: 0 }} barGap={2}>
              <CartesianGrid stroke="#eeebe3" horizontal={false} />
              <XAxis type="number" tick={axisTick} tickLine={false} axisLine={false} />
              <YAxis type="category" dataKey="name" tick={axisTick} tickLine={false} axisLine={false} width={96} />
              <Tooltip contentStyle={tooltipStyle} cursor={{ fill: "#f3f1ea" }} formatter={(v) => `${v} µg/m³`} />
              <Legend iconType="circle" wrapperStyle={{ fontSize: 12 }} />
              <Bar dataKey="pm25" name="PM2.5" fill="#2f6f5e" radius={[0, 4, 4, 0]} barSize={9} />
              <Bar dataKey="pm10" name="PM10" fill="#d4c59a" radius={[0, 4, 4, 0]} barSize={9} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </article>

      <article className="card span-2 advice-card">
        <span className="eyebrow">{t("air.health", { level: avgStatus.label })}</span>
        <p>{adviceFor(avgStatus.className, t)}</p>
      </article>
    </div>
  );
}
