import { formatValue, heatColor, statusFor } from "./aqi";

// WHO 2021 guideline for the 24-hour mean of PM2.5.
export const WHO_PM25 = 15;

export const VI_LEVEL = { good: "tốt", moderate: "trung bình", high: "cao", critical: "rất cao", unknown: "chưa có số liệu" };

const pad = (n) => String(n).padStart(2, "0");
const mean = (list) => (list.length ? list.reduce((a, b) => a + b, 0) / list.length : null);
const valid = (v) => v != null && Number.isFinite(Number(v));

export const rgb = (value) => `rgb(${heatColor(value).map(Math.round).join(",")})`;

/** Hanoi-wide average for every hour up to now, oldest first. */
export function buildCitySeries(stationValues, cityAvg, dow = ["CN", "T2", "T3", "T4", "T5", "T6", "T7"]) {
  const ref = stationValues.find((s) => s.times);
  if (!ref) return [];
  const series = [];
  for (let i = 0; i <= ref.currentIndex; i += 1) {
    const date = new Date(ref.times[i]);
    series.push({
      ts: ref.times[i],
      hour: date.getHours(),
      day: `${pad(date.getDate())}/${pad(date.getMonth() + 1)}`,
      dow: dow[date.getDay()],
      axis: `${pad(date.getDate())}/${pad(date.getMonth() + 1)}`,
      full: `${pad(date.getDate())}/${pad(date.getMonth() + 1)} ${pad(date.getHours())}:00`,
      value: valid(cityAvg[i]) ? Number(cityAvg[i]) : null
    });
  }
  return series;
}

/** Average PM2.5 for each hour of the day across the whole window. */
export function hourProfile(series) {
  return Array.from({ length: 24 }, (_, hour) => {
    const values = series.filter((p) => p.hour === hour && p.value != null).map((p) => p.value);
    return { hour, label: `${pad(hour)}h`, value: values.length ? mean(values) : null };
  });
}

/** One row per day, 24 cells each, for the calendar heatmap. */
export function dayHourGrid(series) {
  const days = [];
  for (const point of series) {
    let row = days.find((d) => d.day === point.day);
    if (!row) {
      row = { day: point.day, label: `${point.dow} ${point.day}`, cells: Array(24).fill(null) };
      days.push(row);
    }
    row.cells[point.hour] = point;
  }
  return days;
}

function spatial(stationValues, t) {
  const live = stationValues.filter((s) => valid(s.pm25));
  if (live.length < 4) return null;
  const median = (key) => [...live].map((s) => s[key]).sort((a, b) => a - b)[Math.floor(live.length / 2)];
  const lng = median("lng");
  const lat = median("lat");
  const side = (test) => mean(live.filter(test).map((s) => Number(s.pm25)));
  const west = side((s) => s.lng < lng);
  const east = side((s) => s.lng >= lng);
  const south = side((s) => s.lat < lat);
  const north = side((s) => s.lat >= lat);
  const ew = west - east;
  const ns = north - south;
  const useEw = Math.abs(ew) >= Math.abs(ns);
  const diff = useEw ? ew : ns;
  const high = useEw ? (ew > 0 ? t("overview.west") : t("overview.east")) : ns > 0 ? t("overview.north") : t("overview.south");
  const low = useEw ? (ew > 0 ? t("overview.east") : t("overview.west")) : ns > 0 ? t("overview.south") : t("overview.north");
  return { high, low, diff: Math.abs(diff) };
}

/** Everything the overview says in words, computed from the series and the latest readings. */
export function buildInsights({ city, stationValues, series, t }) {
  const last = series[series.length - 1];
  const now = last?.value ?? city.avg25;
  const level = statusFor(now, t);
  const profile = hourProfile(series);
  const known = profile.filter((p) => p.value != null);
  const peak = known.reduce((best, p) => (best == null || p.value > best.value ? p : best), null);
  const low = known.reduce((best, p) => (best == null || p.value < best.value ? p : best), null);
  const usual = last ? profile[last.hour]?.value : null;
  const yesterday = series[series.length - 25]?.value ?? null;
  const threeAgo = series[series.length - 4]?.value ?? null;
  const space = spatial(stationValues, t);

  const risers = stationValues
    .filter((s) => valid(s.pm25) && valid(s.pm25History?.[s.currentIndex - 24]))
    .map((s) => ({ name: s.name, delta: Number(s.pm25) - Number(s.pm25History[s.currentIndex - 24]) }))
    .sort((a, b) => b.delta - a.delta);
  const nextDeltas = stationValues
    .filter((s) => valid(s.pm25) && valid(s.nextHourPM25))
    .map((s) => Number(s.nextHourPM25) - Number(s.pm25));
  const rising = nextDeltas.filter((d) => d > 0.4).length;
  const falling = nextDeltas.filter((d) => d < -0.4).length;
  const nextCity = city.avgNext;

  const times = now != null ? now / WHO_PM25 : null;
  const vsYesterday = now != null && yesterday != null ? now - yesterday : null;

  const headline = {
    level,
    title:
      now == null
        ? t("overview.noInsight")
        : t("overview.headline", { level: t(`overview.levels.${level.className}`) }),
    text:
      now == null
        ? t("overview.reload")
        : t("overview.headlineText", { value: formatValue(now), times: times.toFixed(1), who: WHO_PM25 }) +
          (vsYesterday == null
            ? ""
            : Math.abs(vsYesterday) < 0.5
              ? t("overview.sameYesterday")
              : t("overview.vsYest", {
                  dir: vsYesterday > 0 ? t("overview.higher") : t("overview.lower"),
                  delta: Math.abs(vsYesterday).toFixed(1)
                })),
    times,
    vsYesterday
  };

  const cards = [];

  if (peak && low) {
    const rel = now != null && usual != null ? now - usual : null;
    cards.push({
      key: "rhythm",
      kicker: t("overview.rhythm"),
      stat: peak.label.replace("h", ":00"),
      statNote: t("overview.peakHour"),
      text:
        t("overview.rhythmText", {
          span: series.length > 48 ? t("overview.manyDays") : t("overview.today"),
          peak: peak.label.replace("h", ":00"),
          peakVal: formatValue(peak.value),
          low: low.label.replace("h", ":00"),
          lowVal: formatValue(low.value)
        }) +
        (rel == null ? "" : Math.abs(rel) < 1 ? t("overview.usual") : t("overview.vsUsual", { dir: rel > 0 ? t("overview.higher") : t("overview.lower"), delta: Math.abs(rel).toFixed(1) }))
    });
  }

  if (space) {
    cards.push({
      key: "space",
      kicker: t("overview.space"),
      stat: space.diff < 1 ? t("overview.even") : space.high,
      statNote: space.diff < 1 ? t("overview.evenNote") : t("overview.higherNote"),
      text:
        space.diff < 1
          ? t("overview.evenText")
          : t("overview.spaceText", { high: space.high, low: space.low, diff: space.diff.toFixed(1) })
    });
  }

  if (threeAgo != null || nextCity != null) {
    const d3 = now != null && threeAgo != null ? now - threeAgo : null;
    const dn = now != null && nextCity != null ? nextCity - now : null;
    cards.push({
      key: "trend",
      kicker: t("overview.trend"),
      stat: d3 == null ? "--" : `${d3 > 0 ? "+" : ""}${d3.toFixed(1)}`,
      statNote: t("overview.vs3h"),
      text:
        (dn == null
          ? ""
          : Math.abs(dn) < 0.5
            ? t("overview.nextFlat")
            : t("overview.nextMove", { dir: dn > 0 ? t("overview.rise") : t("overview.fall"), delta: Math.abs(dn).toFixed(1) })) +
        (rising + falling ? t("overview.movers", { up: rising, down: falling }) : "")
    });
  }

  if (risers.length) {
    const top = risers[0];
    const bottom = risers[risers.length - 1];
    cards.push({
      key: "movers",
      kicker: t("overview.change24"),
      stat: top.delta > 0 ? top.name : bottom.name,
      statNote: top.delta > 0 ? t("overview.mostUp") : t("overview.mostDown"),
      text:
        top.delta > 0
          ? t("overview.upText", {
              name: top.name,
              delta: top.delta.toFixed(1),
              extra: bottom.delta < 0 ? t("overview.downMost", { name: bottom.name, delta: bottom.delta.toFixed(1) }) : ""
            })
          : t("overview.allDown", { name: bottom.name, delta: bottom.delta.toFixed(1) })
    });
  }

  return { headline, cards, profile, now, usualHour: last?.hour ?? null };
}
