// Space around the globe: a twinkling star field with a faint Milky Way, and a satellite on a real
// orbit shape drawn in 3D around the MapLibre globe.
//
// The satellite is Sentinel-5P, the ESA/Copernicus mission that maps air pollution (NO2, aerosols)
// from a sun-synchronous polar orbit: inclination about 98.7°, about 824 km up, one lap in about
// 100 minutes. On screen the lap is sped up to ORBIT_SECONDS and the altitude is exaggerated so the
// orbit reads clearly around the globe.

export const SATELLITE_NAME = "Sentinel-5P";
const INCLINATION = 98.7; // degrees
const ASCENDING_NODE = 112; // degrees of longitude where it crosses the equator northbound (chosen to pass near Vietnam)
const ORBIT_SECONDS = 36;
const ALTITUDE_SCALE = 1.22; // orbit radius / Earth radius on screen (the real ratio is about 1.13)

const DEG = Math.PI / 180;
const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

// ---------------------------------------------------------------- star field

function seeded(seed) {
  let s = seed;
  return () => {
    s = (s * 16807) % 2147483647;
    return s / 2147483647;
  };
}

/**
 * A quiet, deep-blue sky with sparse fine stars, so the glowing Earth is the only bright thing.
 * The static part is built once per size; a few stars twinkle gently on top.
 */
export function createStarfield() {
  let cache = null;
  let size = "";
  let twinklers = [];

  function build(w, h, dpr) {
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const rand = seeded(20260321);

    const bg = ctx.createRadialGradient(w * 0.45, h * 0.45, 0, w * 0.45, h * 0.45, Math.max(w, h) * 0.85);
    bg.addColorStop(0, "#04112e");
    bg.addColorStop(0.55, "#020818");
    bg.addColorStop(1, "#00030a");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, w, h);

    // soft nebulae in blue, violet and teal
    const NEBULA = ["60,110,255", "140,80,220", "40,170,200", "200,90,170"];
    for (let i = 0; i < 9; i += 1) {
      const nx = rand() * w;
      const ny = rand() * h;
      const nr = Math.max(w, h) * (0.18 + rand() * 0.3);
      const g = ctx.createRadialGradient(nx, ny, 0, nx, ny, nr);
      const tint = NEBULA[i % NEBULA.length];
      g.addColorStop(0, `rgba(${tint},${0.07 + rand() * 0.06})`);
      g.addColorStop(0.5, `rgba(${tint},0.025)`);
      g.addColorStop(1, `rgba(${tint},0)`);
      ctx.fillStyle = g;
      ctx.fillRect(nx - nr, ny - nr, nr * 2, nr * 2);
    }

    const count = Math.round((w * h) / 700);
    twinklers = [];
    for (let i = 0; i < count; i += 1) {
      const x = rand() * w;
      const y = rand() * h;
      const mag = rand() ** 4; // nearly all stars faint and tiny
      const r = 0.22 + mag * 0.85;
      const tint = rand() < 0.75 ? "220,232,255" : "255,244,230";
      if (mag > 0.28 && twinklers.length < 110) {
        twinklers.push({ x, y, r, tint, phase: rand() * 6.28, speed: 0.4 + rand() * 0.9 });
        continue;
      }
      ctx.fillStyle = `rgba(${tint},${0.18 + mag * 0.55})`;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fill();
    }
    return canvas;
  }

  return function draw(ctx, w, h, dpr, now, alpha = 1) {
    const key = `${w}x${h}@${dpr}`;
    if (key !== size) {
      cache = build(w, h, dpr);
      size = key;
    }
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.drawImage(cache, 0, 0, w, h);
    // a shooting star every few seconds, at a position derived from its slot so it is stable
    const SLOT = 5200;
    const slot = Math.floor(now / SLOT);
    const life = (now % SLOT) / 900;
    if (now > 0 && life < 1) {
      const r1 = seeded(slot * 7919 + 13);
      const sx = (0.15 + r1() * 0.7) * w;
      const sy = r1() * h * 0.45;
      const ang = 0.35 + r1() * 0.5;
      const len = 90 + r1() * 90;
      const head = { x: sx + Math.cos(ang) * len * 2.2 * life, y: sy + Math.sin(ang) * len * 2.2 * life };
      const tail = { x: head.x - Math.cos(ang) * len, y: head.y - Math.sin(ang) * len };
      const fade = Math.sin(life * Math.PI);
      const trail = ctx.createLinearGradient(tail.x, tail.y, head.x, head.y);
      trail.addColorStop(0, "rgba(200,225,255,0)");
      trail.addColorStop(1, `rgba(235,245,255,${0.85 * fade * alpha})`);
      ctx.strokeStyle = trail;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(tail.x, tail.y);
      ctx.lineTo(head.x, head.y);
      ctx.stroke();
    }

    for (const s of twinklers) {
      // sharp twinkle: mostly steady, with short bright flashes
      const wave = 0.5 + 0.5 * Math.sin((now / 1000) * s.speed + s.phase);
      const tw = 0.4 + 0.6 * wave ** 3;
      // crisp core
      ctx.fillStyle = `rgba(255,255,255,${Math.min(1, 0.55 + 0.45 * tw) * alpha})`;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r * 0.9, 0, Math.PI * 2);
      ctx.fill();
      // tight coloured glow
      const glow = ctx.createRadialGradient(s.x, s.y, 0, s.x, s.y, s.r * 3);
      glow.addColorStop(0, `rgba(${s.tint},${0.55 * tw * alpha})`);
      glow.addColorStop(1, `rgba(${s.tint},0)`);
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(s.x, s.y, s.r * 3, 0, Math.PI * 2);
      ctx.fill();
      // 4-point sparkle on the brighter ones, growing with the flash
      if (s.r > 0.7) {
        const len = s.r * (4 + 9 * tw);
        ctx.lineWidth = 0.6;
        for (const [dx, dy] of [[1, 0], [0, 1]]) {
          const g = ctx.createLinearGradient(s.x - dx * len, s.y - dy * len, s.x + dx * len, s.y + dy * len);
          g.addColorStop(0, `rgba(${s.tint},0)`);
          g.addColorStop(0.5, `rgba(255,255,255,${0.8 * tw * alpha})`);
          g.addColorStop(1, `rgba(${s.tint},0)`);
          ctx.strokeStyle = g;
          ctx.beginPath();
          ctx.moveTo(s.x - dx * len, s.y - dy * len);
          ctx.lineTo(s.x + dx * len, s.y + dy * len);
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  };
}

/**
 * Light on the globe, drawn over the map at space zoom levels: a blue halo spilling into space,
 * an atmospheric haze over the disc, a bright rim towards the light (upper right) and the night
 * side falling into shadow (lower left).
 */
export function drawGlobeLight(ctx, disc, alpha) {
  const { x, y, r } = disc;
  if (!(r > 0) || alpha <= 0.01) return;
  const lx = x + r * 0.45; // where the light comes from
  const ly = y - r * 0.5;

  ctx.save();
  ctx.globalAlpha = alpha;

  // halo, slightly brighter on the lit side
  const hx = x + r * 0.06;
  const hy = y - r * 0.07;
  const halo = ctx.createRadialGradient(hx, hy, r * 0.96, hx, hy, r * 1.75);
  halo.addColorStop(0, "rgba(150,210,255,0.75)");
  halo.addColorStop(0.08, "rgba(80,160,255,0.45)");
  halo.addColorStop(0.35, "rgba(30,90,220,0.16)");
  halo.addColorStop(1, "rgba(10,40,140,0)");
  // A radial gradient paints its first stop over everything inside the inner circle, so the halo
  // must be clipped to the space around the disc or it washes the whole planet out.
  ctx.save();
  ctx.beginPath();
  ctx.rect(hx - r * 1.8, hy - r * 1.8, r * 3.6, r * 3.6);
  ctx.arc(x, y, r - 0.5, 0, Math.PI * 2);
  ctx.clip("evenodd");
  ctx.fillStyle = halo;
  ctx.fillRect(hx - r * 1.8, hy - r * 1.8, r * 3.6, r * 3.6);
  ctx.restore();

  // everything below stays inside the disc
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.clip();

  // atmospheric haze: brightens and blues the surface, softening detail
  ctx.globalCompositeOperation = "screen";
  ctx.fillStyle = "rgba(40,130,255,0.07)";
  ctx.fillRect(x - r, y - r, r * 2, r * 2);

  // rim light
  const rim = ctx.createRadialGradient(x, y, r * 0.72, x, y, r);
  rim.addColorStop(0, "rgba(160,215,255,0)");
  rim.addColorStop(0.86, "rgba(120,190,255,0.05)");
  rim.addColorStop(0.96, "rgba(150,205,255,0.35)");
  rim.addColorStop(1, "rgba(200,232,255,0.7)");
  ctx.fillStyle = rim;
  ctx.fillRect(x - r, y - r, r * 2, r * 2);

  // soft highlight where the light is strongest
  const spec = ctx.createRadialGradient(lx, ly, 0, lx, ly, r * 0.9);
  spec.addColorStop(0, "rgba(255,255,255,0.06)");
  spec.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = spec;
  ctx.fillRect(x - r, y - r, r * 2, r * 2);

  // night side
  ctx.globalCompositeOperation = "source-over";
  const night = ctx.createRadialGradient(lx, ly, r * 0.2, lx, ly, r * 2.05);
  night.addColorStop(0, "rgba(0,4,18,0)");
  night.addColorStop(0.42, "rgba(0,4,18,0)");
  night.addColorStop(0.68, "rgba(0,4,18,0.6)");
  night.addColorStop(0.85, "rgba(0,3,12,0.92)");
  night.addColorStop(1, "rgba(0,3,12,0.96)");
  ctx.fillStyle = night;
  ctx.fillRect(x - r, y - r, r * 2, r * 2);

  ctx.restore();
}

// ---------------------------------------------------------------- globe geometry

/** Point reached by travelling `dist` degrees from (lng, lat) on bearing `bearing` (great circle). */
function destination(lng, lat, dist, bearing) {
  const d = dist * DEG;
  const b = bearing * DEG;
  const la1 = lat * DEG;
  const la2 = Math.asin(Math.sin(la1) * Math.cos(d) + Math.cos(la1) * Math.sin(d) * Math.cos(b));
  const lo2 = lng * DEG + Math.atan2(Math.sin(b) * Math.sin(d) * Math.cos(la1), Math.cos(d) - Math.sin(la1) * Math.sin(la2));
  return [lo2 / DEG, la2 / DEG];
}

/** The globe's disc on screen (centre and radius), found by projecting points towards the limb. */
export function globeDisc(map) {
  const c = map.getCenter();
  const centre = map.project(c);
  let r = 0;
  for (let d = 30; d <= 89; d += 3) {
    const p = map.project(destination(c.lng, c.lat, d, 90));
    const dist = Math.hypot(p.x - centre.x, p.y - centre.y);
    if (Number.isFinite(dist) && dist > r) r = dist;
  }
  return { x: centre.x, y: centre.y, r, lng: c.lng, lat: c.lat };
}

/**
 * Screen position of a point at (lng, lat) and `scale` Earth radii from the centre, as seen by the
 * map camera (close to orthographic at globe zoom levels). `front` > 0 means the near side.
 */
export function projectAround(disc, lng, lat, scale = 1) {
  const l0 = disc.lng * DEG;
  const p0 = disc.lat * DEG;
  const l = lng * DEG;
  const p = lat * DEG;
  const x = Math.cos(p) * Math.sin(l - l0);
  const y = Math.cos(p0) * Math.sin(p) - Math.sin(p0) * Math.cos(p) * Math.cos(l - l0);
  const front = Math.sin(p0) * Math.sin(p) + Math.cos(p0) * Math.cos(p) * Math.cos(l - l0);
  return { x: disc.x + disc.r * scale * x, y: disc.y - disc.r * scale * y, front };
}

/** Latitude/longitude under the satellite at orbit angle `u` (radians from the ascending node). */
function subSatellite(u) {
  const i = INCLINATION * DEG;
  const lat = Math.asin(Math.sin(i) * Math.sin(u));
  const lng = ASCENDING_NODE * DEG + Math.atan2(Math.cos(i) * Math.sin(u), Math.cos(u));
  return { lng: lng / DEG, lat: lat / DEG };
}

export const orbitAngle = (now) => ((now / 1000) / ORBIT_SECONDS) * Math.PI * 2;

/** Whether a projected orbit point is hidden behind the planet. */
const hidden = (pt, disc) => pt.front < 0 && Math.hypot(pt.x - disc.x, pt.y - disc.y) < disc.r;

/** Screen position and heading of the satellite at time `now`. */
export function satelliteOnScreen(disc, now) {
  const u = orbitAngle(now);
  const a = subSatellite(u);
  const b = subSatellite(u + 0.03);
  const pa = projectAround(disc, a.lng, a.lat, ALTITUDE_SCALE);
  const pb = projectAround(disc, b.lng, b.lat, ALTITUDE_SCALE);
  return { x: pa.x, y: pa.y, angle: Math.atan2(pb.y - pa.y, pb.x - pa.x), visible: !hidden(pa, disc), front: pa.front };
}

export function drawOrbit(ctx, disc, alpha) {
  const steps = 180;
  ctx.save();
  ctx.lineWidth = 1.2;
  ctx.setLineDash([3, 6]);
  let prev = null;
  for (let k = 0; k <= steps; k += 1) {
    const s = subSatellite((k / steps) * Math.PI * 2);
    const pt = projectAround(disc, s.lng, s.lat, ALTITUDE_SCALE);
    if (prev && !hidden(pt, disc) && !hidden(prev, disc)) {
      ctx.strokeStyle = `rgba(170,215,255,${alpha * (pt.front >= 0 ? 0.5 : 0.2)})`;
      ctx.beginPath();
      ctx.moveTo(prev.x, prev.y);
      ctx.lineTo(pt.x, pt.y);
      ctx.stroke();
    }
    prev = pt;
  }
  ctx.restore();
}

export function drawSatellite(ctx, x, y, angle, alpha, label = false) {
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.translate(x, y);
  ctx.rotate(angle);
  ctx.shadowColor = "#bfe2ff";
  ctx.shadowBlur = 14;
  // solar panels with cell lines
  ctx.fillStyle = "#264f8c";
  ctx.fillRect(-21, -4.5, 13, 9);
  ctx.fillRect(8, -4.5, 13, 9);
  ctx.shadowBlur = 0;
  ctx.strokeStyle = "rgba(190,215,255,0.8)";
  ctx.lineWidth = 0.8;
  for (const x0 of [-21, 8]) {
    ctx.strokeRect(x0, -4.5, 13, 9);
    ctx.beginPath();
    ctx.moveTo(x0 + 6.5, -4.5);
    ctx.lineTo(x0 + 6.5, 4.5);
    ctx.stroke();
  }
  // body (gold foil) and instrument
  ctx.fillStyle = "#d9b45a";
  ctx.fillRect(-7, -5.5, 14, 11);
  ctx.fillStyle = "#f4f7fb";
  ctx.fillRect(-3, -2.5, 6, 5);
  ctx.restore();

  if (label) {
    ctx.save();
    ctx.globalAlpha = alpha * 0.9;
    ctx.font = '600 11px "Be Vietnam Pro", system-ui, sans-serif';
    ctx.fillStyle = "#dbeaff";
    ctx.fillText(SATELLITE_NAME, x + 16, y - 12);
    ctx.restore();
  }
}

/** How much of "space" is visible at this zoom: 1 for the whole globe, 0 near the ground. */
export const spaceVisibility = (zoom) => clamp((4.2 - zoom) / 1.6);
