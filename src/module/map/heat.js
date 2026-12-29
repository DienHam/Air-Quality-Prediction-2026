// PM2.5 surface between stations (inverse-distance weighting), drawn once onto a canvas that the
// map then stretches over HEAT_BOUNDS. Shared by the Leaflet and MapLibre maps.

import { heatColor } from "../aqi";

export const HEAT_BOUNDS = [[20.84, 105.64], [21.22, 106.02]];
const HEAT_SIZE = 256;
const HEAT_FULL = 0.05; // degrees from a station where the colour is fully opaque
const HEAT_FADE = 0.15; // degrees from a station where it has faded out
const HEAT_ALPHA = 0.5;

/** Inverse-distance-weighted PM2.5 surface between stations, as a PNG data URL. */
export function buildHeatImage(points) {
  const canvas = document.createElement("canvas");
  canvas.width = HEAT_SIZE;
  canvas.height = HEAT_SIZE;
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(HEAT_SIZE, HEAT_SIZE);
  const [[south, west], [north, east]] = HEAT_BOUNDS;

  for (let y = 0; y < HEAT_SIZE; y += 1) {
    const lat = north - ((y + 0.5) / HEAT_SIZE) * (north - south);
    for (let x = 0; x < HEAT_SIZE; x += 1) {
      const lng = west + ((x + 0.5) / HEAT_SIZE) * (east - west);
      let weightSum = 0;
      let valueSum = 0;
      let nearest = Infinity;
      for (const p of points) {
        const dist = Math.hypot(p.lat - lat, p.lng - lng);
        if (dist < nearest) nearest = dist;
        const weight = 1 / (dist * dist + 1e-6);
        weightSum += weight;
        valueSum += weight * p.value;
      }
      const t = Math.min(1, Math.max(0, (HEAT_FADE - nearest) / (HEAT_FADE - HEAT_FULL)));
      const fade = t * t * (3 - 2 * t);
      const [r, g, b] = heatColor(valueSum / weightSum);
      const i = (y * HEAT_SIZE + x) * 4;
      image.data[i] = r;
      image.data[i + 1] = g;
      image.data[i + 2] = b;
      image.data[i + 3] = Math.round(255 * HEAT_ALPHA * fade);
    }
  }
  ctx.putImageData(image, 0, 0);
  return canvas.toDataURL("image/png");
}


/** Stations with a usable PM2.5 value, in the shape buildHeatImage expects. */
export function heatPoints(stations) {
  return stations
    .filter((s) => s.pm25 != null && Number.isFinite(Number(s.pm25)))
    .map((s) => ({ lat: s.lat, lng: s.lng, value: Number(s.pm25) }));
}
