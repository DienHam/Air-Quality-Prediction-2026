// "Satellite lock-on" intro for the MapLibre globe: the satellite flies its orbit around the Earth,
// leaves it to park above the target, sweeps a beam down, and the real map camera dives along it.
// The map does the camera work; this file draws the orbit, satellite and beam on a canvas laid over
// the map. Stars live on the space layer behind the map (space.js).

import { drawOrbit, drawSatellite, globeDisc, satelliteOnScreen, spaceVisibility } from "./space";

const ROTATE_MS = 1700; // globe turns to face the target
const DIVE_AT_MS = 2400; // camera starts falling towards the target
const DIVE_MS = 2800;

const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2);
const lerp = (a, b, t) => a + (b - a) * t;

/** Zoom at which the whole globe fills about two thirds of the shorter side of the map. */
export function globeZoom(map) {
  const canvas = map.getCanvas();
  const min = Math.min(canvas.clientWidth, canvas.clientHeight) || 600;
  return clamp(Math.log2((min * 0.33) / (512 / (2 * Math.PI))), 0.2, 3);
}

function drawBeam(ctx, from, to, width, alpha) {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const len = Math.hypot(dx, dy) || 1;
  const nx = (-dy / len) * (width / 2);
  const ny = (dx / len) * (width / 2);
  const grad = ctx.createLinearGradient(from.x, from.y, to.x, to.y);
  grad.addColorStop(0, `rgba(167,232,193,${0.75 * alpha})`);
  grad.addColorStop(1, `rgba(167,232,193,${0.12 * alpha})`);
  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x + nx, to.y + ny);
  ctx.lineTo(to.x - nx, to.y - ny);
  ctx.closePath();
  ctx.fill();
  ctx.strokeStyle = `rgba(255,255,255,${0.8 * alpha})`;
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 5]);
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.stroke();
  ctx.setLineDash([]);
}

function drawScan(ctx, at, now, alpha) {
  for (let i = 0; i < 3; i += 1) {
    const phase = (now / 1100 + i / 3) % 1;
    ctx.strokeStyle = `rgba(167,232,193,${(1 - phase) * 0.9 * alpha})`;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(at.x, at.y, 6 + phase * 34, 0, Math.PI * 2);
    ctx.stroke();
  }
  ctx.fillStyle = `rgba(255,255,255,${alpha})`;
  ctx.beginPath();
  ctx.arc(at.x, at.y, 4, 0, Math.PI * 2);
  ctx.fill();
}

/**
 * Play the intro. Returns a function that skips to the end.
 * `target` is { lng, lat }; `zoom` is where the dive ends.
 */
export function playSatelliteIntro(map, canvas, { target, zoom, onDone }) {
  const ctx = canvas.getContext("2d");
  const goal = [target.lng, target.lat];
  const startZoom = globeZoom(map);
  let raf = 0;
  let finished = false;
  let lastOrbit = null;

  map.stop();
  map.jumpTo({ center: [target.lng - 80, clamp(target.lat - 6, -30, 40)], zoom: startZoom, bearing: 0, pitch: 0 });

  // Start once the globe's imagery is on screen (or after a short wait on a slow connection),
  // so the satellite never circles an empty planet.
  let t0 = 0;
  let diveTimer = 0;
  const begin = () => {
    if (finished || t0) return;
    clearTimeout(idleTimer);
    t0 = performance.now();
    map.easeTo({ center: goal, zoom: startZoom, duration: ROTATE_MS, easing: ease, essential: true });
    diveTimer = setTimeout(() => {
      map.flyTo({ center: goal, zoom, duration: DIVE_MS, curve: 1.25, essential: true });
      map.once("moveend", finish);
    }, DIVE_AT_MS);
    raf = requestAnimationFrame(frame);
  };
  const idleTimer = setTimeout(begin, 2500);
  map.once("idle", begin);

  function frame(now) {
    const t = now - t0;
    const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 2), 3);
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    if (canvas.width !== Math.round(w * dpr)) canvas.width = Math.round(w * dpr);
    if (canvas.height !== Math.round(h * dpr)) canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const space = spaceVisibility(map.getZoom());
    const goalPx = map.project(goal);
    const hover = { x: goalPx.x - w * 0.14, y: goalPx.y - h * 0.32 };

    let sat = null;
    let satAngle = 0;
    if (space > 0.01) {
      const disc = globeDisc(map);
      drawOrbit(ctx, disc, space * (t < ROTATE_MS ? 1 : 1 - clamp((t - ROTATE_MS) / 600)));
      if (t < ROTATE_MS) {
        const s = satelliteOnScreen(disc, now);
        sat = s;
        satAngle = s.angle;
        lastOrbit = s;
      }
    }

    // After the orbit: leave it to park above the target, then rise out of frame as the camera dives.
    if (!sat) {
      const from = lastOrbit ?? hover;
      satAngle = lastOrbit?.angle ?? 0;
      if (t < DIVE_AT_MS) {
        const k = ease(clamp((t - ROTATE_MS) / (DIVE_AT_MS - ROTATE_MS)));
        sat = { x: lerp(from.x, hover.x, k), y: lerp(from.y, hover.y, k), visible: true };
        satAngle = lerp(satAngle, 0, k);
      } else {
        const k = ease(clamp((t - DIVE_AT_MS) / (DIVE_MS * 0.8)));
        sat = { x: lerp(hover.x, w * 0.18, k), y: lerp(hover.y, -40, k), visible: true };
        satAngle = 0;
      }
    }

    const beamAlpha = t < ROTATE_MS ? 0 : clamp((t - ROTATE_MS) / 400) * (1 - clamp((t - DIVE_AT_MS - DIVE_MS * 0.6) / (DIVE_MS * 0.4)));
    if (beamAlpha > 0.01) {
      drawBeam(ctx, sat, goalPx, lerp(70, 16, clamp((t - DIVE_AT_MS) / DIVE_MS)), beamAlpha);
      drawScan(ctx, goalPx, now, beamAlpha);
    }
    const satAlpha = 1 - clamp((t - DIVE_AT_MS - DIVE_MS * 0.5) / (DIVE_MS * 0.3));
    if (satAlpha > 0.01 && sat.visible !== false) drawSatellite(ctx, sat.x, sat.y, satAngle, satAlpha, t < DIVE_AT_MS);

    raf = requestAnimationFrame(frame);
  }

  function finish() {
    if (finished) return;
    finished = true;
    clearTimeout(idleTimer);
    clearTimeout(diveTimer);
    map.off("idle", begin);
    cancelAnimationFrame(raf);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    onDone?.();
  }

  return function skip() {
    if (finished) return;
    map.off("moveend", finish);
    map.stop();
    map.jumpTo({ center: goal, zoom, bearing: 0, pitch: 0 });
    finish();
  };
}
