// Executes the model's tool calls in the browser, on the same data the dashboard is showing.
// Every number the assistant may quote comes out of here, computed by code rather than by the model.

import { adviceFor, seriesFor, statusFor } from "../aqi";
import { VI_LEVEL, WHO_PM25, buildCitySeries, buildInsights } from "../insights";
import { translate } from "../../i18n/messages";
import { DASHBOARD_VIEWS } from "./toolSchema";

const round = (v) => (v == null || !Number.isFinite(Number(v)) ? null : Math.round(Number(v) * 10) / 10);
const mean = (list) => (list.length ? list.reduce((a, b) => a + b, 0) / list.length : null);

export const normalizeName = (text = "") =>
  text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/đ/g, "d")
    .replace(/^(quan|phuong|khu vuc|khu)\s+/, "")
    .replace(/[^a-z0-9]/g, "");

const translator = (ctx) => ctx.t || ((key, vars) => translate(ctx.lang || "vi", key, vars));

const level = (value, ctx) => {
  const t = translator(ctx);
  const s = statusFor(value, t);
  return { level: ctx.lang === "en" ? s.label : VI_LEVEL[s.className], level_en: s.label };
};

const stamp = (lastUpdate) =>
  lastUpdate
    ? lastUpdate.toLocaleString("vi-VN", { timeZone: "Asia/Ho_Chi_Minh", hour: "2-digit", minute: "2-digit", day: "2-digit", month: "2-digit" })
    : null;

function findStation(ctx, name) {
  if (!name) return { station: null };
  const key = normalizeName(name);
  const station = ctx.stationValues.find((s) => normalizeName(s.name) === key);
  if (station) return { station };
  return { error: `Không có trạm "${name}". Các trạm hiện có: ${ctx.stationValues.map((s) => s.name).join(", ")}.` };
}

/** Facts the model tends to drop from the prompt are attached to the data it quotes. */
function locationCaveat(ctx, station) {
  const loc = ctx.location;
  if (!station || !loc?.farFromStation || loc.nearest?.station.id !== station.id) return {};
  return {
    caveat: `Người dùng cách trạm ${station.name} khoảng ${Math.round(loc.nearest.km)} km, số liệu chỉ mang tính tham khảo cho chỗ họ.`
  };
}

function summarize(points) {
  const valid = points.filter((p) => p.value != null);
  if (!valid.length) return null;
  const max = valid.reduce((a, b) => (b.value > a.value ? b : a));
  const min = valid.reduce((a, b) => (b.value < a.value ? b : a));
  const latest = valid[valid.length - 1];
  const dayAgo = points.length > 24 ? points[points.length - 25]?.value : null;
  return {
    hours_with_data: valid.length,
    mean: round(mean(valid.map((p) => p.value))),
    max: { value: round(max.value), time: max.full },
    min: { value: round(min.value), time: min.full },
    latest: { value: round(latest.value), time: latest.full },
    change_vs_24h_ago: dayAgo == null ? null : round(latest.value - dayAgo)
  };
}

const TOOLS = {
  get_current_readings(ctx, { station: name }) {
    const { station, error } = findStation(ctx, name);
    if (error) return { error };
    if (station) {
      if (station.pm25 == null) return { error: `Chưa có số liệu cho ${station.name}.` };
      return {
        station: station.name,
        pm25: round(station.pm25),
        pm10: round(station.pm10),
        ...level(station.pm25, ctx),
        updated_at: stamp(ctx.lastUpdate),
        ...locationCaveat(ctx, station)
      };
    }
    const live = ctx.stationValues.filter((s) => s.pm25 != null);
    if (!live.length) return { error: "Chưa có số liệu trực tiếp." };
    return {
      updated_at: stamp(ctx.lastUpdate),
      hanoi_average_pm25: round(ctx.city.avg25),
      hanoi_average_pm10: round(ctx.city.avg10),
      ...level(ctx.city.avg25, ctx),
      stations: live.map((s) => ({ station: s.name, pm25: round(s.pm25), pm10: round(s.pm10), ...level(s.pm25, ctx) }))
    };
  },

  get_history_stats(ctx, { station: name, hours = 24 }) {
    const span = hours === 168 ? 168 : 24;
    const { station, error } = findStation(ctx, name);
    if (error) return { error };
    let points;
    if (station) {
      points = seriesFor(station, span)
        .filter((p) => !p.isForecast)
        .map((p) => ({ value: p.pm25, full: p.full }));
    } else {
      points = buildCitySeries(ctx.stationValues, ctx.cityAvg).slice(-span);
    }
    const stats = summarize(points);
    if (!stats) return { error: "Chưa có số liệu lịch sử." };
    return {
      scope: station ? station.name : `Hà Nội (trung bình ${ctx.stationValues.length} trạm)`,
      window_hours: span,
      unit: "µg/m³",
      ...stats,
      ...locationCaveat(ctx, station)
    };
  },

  get_forecast(ctx, { station: name }) {
    const { station, error } = findStation(ctx, name);
    if (error) return { error };
    const source = ctx.modelLabel
      ? `dự báo t+1 từ mô hình ${ctx.modelLabel} đã lưu trọng số, trên cửa sổ crawl mới nhất`
      : "dự báo t+1 từ mô hình đã lưu trọng số trên cửa sổ crawl mới nhất";
    if (station) {
      if (station.pm25 == null || station.nextHourPM25 == null) return { error: `Chưa có dự báo cho ${station.name}.` };
      return {
        station: station.name,
        now: round(station.pm25),
        next_hour: round(station.nextHourPM25),
        change: round(station.nextHourPM25 - station.pm25),
        next_hour_level: level(station.nextHourPM25, ctx).level,
        source,
        ...locationCaveat(ctx, station)
      };
    }
    const deltas = ctx.stationValues
      .filter((s) => s.pm25 != null && s.nextHourPM25 != null)
      .map((s) => s.nextHourPM25 - s.pm25);
    if (ctx.city.avg25 == null || ctx.city.avgNext == null) return { error: "Chưa có dự báo." };
    return {
      scope: `Hà Nội (trung bình ${ctx.stationValues.length} trạm)`,
      now: round(ctx.city.avg25),
      next_hour: round(ctx.city.avgNext),
      change: round(ctx.city.avgNext - ctx.city.avg25),
      stations_rising: deltas.filter((d) => d > 0.4).length,
      stations_falling: deltas.filter((d) => d < -0.4).length,
      source
    };
  },

  rank_stations(ctx, { order = "highest", limit = 5 }) {
    const live = ctx.stationValues.filter((s) => s.pm25 != null);
    if (!live.length) return { error: "Chưa có số liệu trực tiếp." };
    const sorted = [...live].sort((a, b) => (order === "lowest" ? a.pm25 - b.pm25 : b.pm25 - a.pm25));
    return {
      order,
      updated_at: stamp(ctx.lastUpdate),
      ranking: sorted.slice(0, Math.min(12, Math.max(1, limit))).map((s, i) => ({
        rank: i + 1,
        station: s.name,
        pm25: round(s.pm25),
        ...level(s.pm25, ctx)
      }))
    };
  },

  get_insights(ctx) {
    const t = translator(ctx);
    const series = buildCitySeries(ctx.stationValues, ctx.cityAvg, t("overview.dow"));
    if (!series.length) return { error: "Chưa có số liệu để nhận định." };
    const { headline, cards } = buildInsights({ city: ctx.city, stationValues: ctx.stationValues, series, t });
    return {
      headline: `${headline.title}. ${headline.text}`,
      insights: cards.map((c) => ({ topic: c.kicker, key_value: c.stat, detail: c.text }))
    };
  },

  get_health_advice(ctx, { station: name }) {
    const { station, error } = findStation(ctx, name);
    if (error) return { error };
    const value = station ? station.pm25 : ctx.city.avg25;
    if (value == null) return { error: "Chưa có số liệu để đưa lời khuyên." };
    const t = translator(ctx);
    const s = statusFor(value, t);
    return {
      scope: station ? station.name : "Hà Nội (trung bình)",
      pm25: round(value),
      ...level(value, ctx),
      advice: adviceFor(s.className, t),
      who_guideline: `${WHO_PM25} µg/m³ (ngưỡng trung bình 24 giờ, WHO 2021)`,
      times_who_24h_guideline: round(value / WHO_PM25),
      note: "Thông tin tham khảo, không thay cho ý kiến bác sĩ.",
      ...locationCaveat(ctx, station)
    };
  },

  control_dashboard(ctx, { view, station: name }) {
    const { station, error } = findStation(ctx, name);
    if (error) return { error };
    if (view && !DASHBOARD_VIEWS.includes(view)) return { error: `Không có trang "${view}".` };
    if (!view && !station) return { error: "Cần ít nhất view hoặc station." };
    if (station) ctx.actions.selectStation(station.id);
    if (view) ctx.actions.navigate(view);
    return { ok: true, opened_view: view ?? null, selected_station: station?.name ?? null };
  }
};

export const TOOL_LABELS = {
  get_current_readings: "Đang đọc số liệu hiện tại…",
  get_history_stats: "Đang xem lịch sử…",
  get_forecast: "Đang xem dự báo…",
  rank_stations: "Đang xếp hạng các trạm…",
  get_insights: "Đang tổng hợp nhận định…",
  get_health_advice: "Đang tra lời khuyên sức khỏe…",
  control_dashboard: "Đang mở giao diện…"
};

/** Run one tool call. Never throws: errors go back to the model as data so it can explain them. */
export function runTool(name, args, ctx) {
  const tool = TOOLS[name];
  if (!tool) return { error: `Không có công cụ ${name}.` };
  try {
    return tool(ctx, args ?? {});
  } catch (err) {
    return { error: `Lỗi khi chạy ${name}: ${err.message}` };
  }
}
