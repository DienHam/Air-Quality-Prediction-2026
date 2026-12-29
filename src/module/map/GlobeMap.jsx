import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { Map as MapLibreMap, Marker, Popup, setWorkerUrl } from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
// MapLibre finds its worker next to its own module file, which Vite moves when bundling.
// The worker is self-contained, so serving it as a plain asset and pointing MapLibre at it works in dev and build.
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?url";
import { formatValue, statusFor } from "../aqi";
import { useLanguage } from "../../i18n/LanguageContext";
import { IconExpand, IconGlobe, IconLayers, IconMinus, IconPlus, IconSatellite, IconShrink, IconTarget } from "../Icons";
import { HEAT_BOUNDS, buildHeatImage, heatPoints } from "./heat";
import { globeZoom, playSatelliteIntro } from "./satelliteIntro";
import { createStarfield, drawGlobeLight, drawOrbit, drawSatellite, globeDisc, satelliteOnScreen, spaceVisibility } from "./space";
import "./GlobeMap.css";

setWorkerUrl(workerUrl);

const HANOI = [105.8342, 21.0285];
const CITY_ZOOM = 11;
const STATION_ZOOM = 12.4;
const USER_ZOOM = 13.6;
const INTRO_KEY = "aq.intro";
const EMPTY = { type: "FeatureCollection", features: [] };
const BLANK_PNG =
  "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";
const [[SOUTH, WEST], [NORTH, EAST]] = HEAT_BOUNDS;
const HEAT_COORDS = [[WEST, NORTH], [EAST, NORTH], [EAST, SOUTH], [WEST, SOUTH]];

// From space: NASA Blue Marble satellite imagery (true colour, public domain). Diving in, it fades
// into OpenStreetMap so street names become readable. OSM alone looks washed out from orbit because
// its low zoom levels are drawn pale for reading labels, not for looking at the planet.
const EARTH_FADE = [5, 7.5]; // zoom range of the crossfade
const EARTH_TILES =
  "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/BlueMarble_ShadedRelief_Bathymetry/default/GoogleMapsCompatible_Level8/{z}/{y}/{x}.jpeg";

/** Warm the browser cache with the whole-globe tiles (zoom 0-2, 21 small JPEGs) used by the intro. */
function prefetchEarth() {
  for (let z = 0; z <= 2; z += 1) {
    const n = 2 ** z;
    for (let x = 0; x < n; x += 1) {
      for (let y = 0; y < n; y += 1) {
        const img = new Image();
        img.crossOrigin = "anonymous";
        img.src = EARTH_TILES.replace("{z}", z).replace("{x}", x).replace("{y}", y);
      }
    }
  }
}
const STYLE = {
  version: 8,
  projection: { type: "globe" },
  sky: {
    "sky-color": "#061a3a",
    "horizon-color": "#5aa8ff",
    "fog-color": "#0c2348",
    "sky-horizon-blend": 0.35,
    "horizon-fog-blend": 0.5,
    "fog-ground-blend": 1,
    "atmosphere-blend": ["interpolate", ["linear"], ["zoom"], 0, 0.55, 5, 0.55, 7, 0]
  },
  sources: {
    earth: {
      type: "raster",
      tiles: [EARTH_TILES],
      tileSize: 256,
      maxzoom: 8,
      attribution: 'Imagery &copy; <a href="https://earthdata.nasa.gov/gibs">NASA Blue Marble (GIBS)</a>'
    },
    osm: {
      type: "raster",
      tiles: ["https://tile.openstreetmap.org/{z}/{x}/{y}.png"],
      tileSize: 256,
      maxzoom: 19,
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
    }
  },
  layers: [
    { id: "ocean", type: "background", paint: { "background-color": "#0b1f3a" } },
    {
      id: "earth",
      type: "raster",
      source: "earth",
      maxzoom: EARTH_FADE[1] + 0.5,
      paint: {
        "raster-opacity": ["interpolate", ["linear"], ["zoom"], EARTH_FADE[0], 1, EARTH_FADE[1], 0],
        "raster-saturation": 0.22,
        "raster-contrast": 0.12,
        "raster-hue-rotate": -6,
        "raster-resampling": "linear",
        "raster-fade-duration": 200
      }
    },
    {
      id: "osm",
      type: "raster",
      source: "osm",
      minzoom: EARTH_FADE[0] - 0.5,
      paint: { "raster-opacity": ["interpolate", ["linear"], ["zoom"], EARTH_FADE[0], 0, EARTH_FADE[1], 1] }
    }
  ]
};

const canPlayIntro = () => {
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return false;
  try {
    return !sessionStorage.getItem(INTRO_KEY);
  } catch {
    return true;
  }
};

const markIntroPlayed = () => {
  try {
    sessionStorage.setItem(INTRO_KEY, "1");
  } catch {
    // ignore
  }
};

function stationFeatures(stations, selectedId, t) {
  return {
    type: "FeatureCollection",
    features: stations.map((s) => {
      const status = statusFor(s.pm25, t);
      return {
        type: "Feature",
        id: s.id,
        geometry: { type: "Point", coordinates: [s.lng, s.lat] },
        properties: {
          id: s.id,
          name: s.name,
          pm25: formatValue(s.pm25),
          pm10: formatValue(s.pm10),
          source: s.pm25Source ? t(`stations.sources.${s.pm25Source}`) : "",
          label: status.label,
          color: status.color,
          selected: s.id === selectedId
        }
      };
    })
  };
}

/** A polygon approximating a circle of `meters` around a point (for the location accuracy ring). */
function circlePolygon({ lng, lat }, meters, steps = 48) {
  const dLat = meters / 111320;
  const dLng = meters / (111320 * Math.cos((lat * Math.PI) / 180));
  const ring = Array.from({ length: steps + 1 }, (_, i) => {
    const a = (i / steps) * Math.PI * 2;
    return [lng + dLng * Math.cos(a), lat + dLat * Math.sin(a)];
  });
  return { type: "Feature", geometry: { type: "Polygon", coordinates: [ring] }, properties: {} };
}

function popupContent(p) {
  // Built from DOM nodes, not HTML strings, so data can never inject markup.
  const root = document.createElement("div");
  root.className = "map-popup";
  const add = (tag, text) => {
    const el = document.createElement(tag);
    el.textContent = text;
    root.appendChild(el);
  };
  add("strong", p.name);
  add("span", `PM2.5 · ${p.pm25} µg/m³`);
  add("span", `PM10 · ${p.pm10} µg/m³`);
  if (p.source) add("span", p.source);
  add("em", p.label);
  return root;
}

function addLayers(map) {
  map.addSource("heat", { type: "image", url: BLANK_PNG, coordinates: HEAT_COORDS });
  map.addLayer({
    id: "heat",
    type: "raster",
    source: "heat",
    layout: { visibility: "none" },
    paint: { "raster-fade-duration": 0, "raster-resampling": "linear" }
  });

  map.addSource("accuracy", { type: "geojson", data: EMPTY });
  map.addLayer({ id: "accuracy-fill", type: "fill", source: "accuracy", paint: { "fill-color": "#2563eb", "fill-opacity": 0.08 } });
  map.addLayer({ id: "accuracy-line", type: "line", source: "accuracy", paint: { "line-color": "#2563eb", "line-opacity": 0.5, "line-width": 1 } });

  const selected = ["boolean", ["get", "selected"], false];
  map.addSource("stations", { type: "geojson", data: EMPTY });
  map.addLayer({
    id: "stations",
    type: "circle",
    source: "stations",
    paint: {
      "circle-color": ["get", "color"],
      "circle-opacity": 0.92,
      "circle-radius": ["interpolate", ["linear"], ["zoom"], 4, ["case", selected, 5, 3], 10, ["case", selected, 12, 8], 15, ["case", selected, 17, 12]],
      "circle-stroke-color": ["case", selected, "#ffffff", ["get", "color"]],
      "circle-stroke-width": ["case", selected, 3, 2],
      "circle-pitch-alignment": "map"
    }
  });

  map.addSource("me", { type: "geojson", data: EMPTY });
  map.addLayer({
    id: "me",
    type: "circle",
    source: "me",
    paint: { "circle-color": "#2563eb", "circle-radius": 7, "circle-stroke-color": "#ffffff", "circle-stroke-width": 3 }
  });
}

export default function GlobeMap({
  stations,
  selectedId,
  onSelect,
  compact = false,
  heat = false,
  onToggleHeat,
  expanded = false,
  onToggleExpand,
  userLocation = null,
  nearestId = null,
  locationStatus = "idle",
  onRequestLocation,
  insetRight = 0
}) {
  const { t } = useLanguage();
  const wrapRef = useRef(null);
  const containerRef = useRef(null);
  const overlayRef = useRef(null);
  const spaceRef = useRef(null);
  const orbitRef = useRef(null);
  const mapRef = useRef(null);
  const loadedRef = useRef(false);
  const skipRef = useRef(null);
  const pendingLocateRef = useRef(false);
  const popupRef = useRef(null);

  // Latest props for map event handlers created once.
  const live = useRef({});
  useLayoutEffect(() => {
    live.current = { stations, selectedId, onSelect, heat, userLocation, nearestId, insetRight, t };
  });

  const heatUrl = useMemo(() => {
    const points = heatPoints(stations);
    return points.length ? buildHeatImage(points) : null;
  }, [stations]);

  // ---- sync data into the map (also called once the style has loaded)
  function syncStations(map = mapRef.current) {
    if (!map || !loadedRef.current) return;
    map.getSource("stations")?.setData(stationFeatures(live.current.stations, live.current.selectedId, live.current.t));
  }
  function syncHeat(map = mapRef.current) {
    if (!map || !loadedRef.current) return;
    if (heatUrl) map.getSource("heat")?.updateImage({ url: heatUrl, coordinates: HEAT_COORDS });
    map.setLayoutProperty("heat", "visibility", live.current.heat && heatUrl ? "visible" : "none");
  }
  function syncLocation(map = mapRef.current) {
    if (!map || !loadedRef.current) return;
    const me = live.current.userLocation;
    map.getSource("me")?.setData(
      me ? { type: "FeatureCollection", features: [{ type: "Feature", geometry: { type: "Point", coordinates: [me.lng, me.lat] }, properties: {} }] } : EMPTY
    );
    map.getSource("accuracy")?.setData(
      me && me.accuracy < 3000 ? { type: "FeatureCollection", features: [circlePolygon(me, me.accuracy)] } : EMPTY
    );
  }

  // ---- intro
  function ping(target) {
    const map = mapRef.current;
    if (!map) return;
    const el = document.createElement("div");
    el.className = "map-ping";
    const marker = new Marker({ element: el }).setLngLat([target.lng, target.lat]).addTo(map);
    setTimeout(() => marker.remove(), 4200);
  }

  function startIntro(target, zoom) {
    const map = mapRef.current;
    if (!map || !loadedRef.current || compact) return;
    skipRef.current?.();
    popupRef.current?.remove();
    markIntroPlayed();
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      map.jumpTo({ center: [target.lng, target.lat], zoom });
      ping(target);
      return;
    }
    wrapRef.current?.classList.add("intro");
    skipRef.current = playSatelliteIntro(map, overlayRef.current, {
      target,
      zoom,
      onDone: () => {
        skipRef.current = null;
        wrapRef.current?.classList.remove("intro");
        ping(target);
      }
    });
  }

  const selectedTarget = () => {
    const s = live.current.stations.find((st) => st.id === live.current.selectedId);
    return s ? { lng: s.lng, lat: s.lat } : { lng: HANOI[0], lat: HANOI[1] };
  };

  function locate() {
    const me = live.current.userLocation;
    if (me) {
      if (live.current.nearestId != null) live.current.onSelect(live.current.nearestId);
      startIntro(me, USER_ZOOM);
    } else {
      pendingLocateRef.current = true;
      onRequestLocation?.();
    }
  }

  // ---- create the map once
  useEffect(() => {
    if (!compact) prefetchEarth();
    const map = new MapLibreMap({
      container: containerRef.current,
      style: STYLE,
      center: HANOI,
      zoom: compact ? CITY_ZOOM - 0.6 : CITY_ZOOM,
      attributionControl: { compact: true },
      renderWorldCopies: false,
      dragRotate: false,
      pitchWithRotate: false,
      touchPitch: false,
      scrollZoom: !compact,
      maxZoom: 18,
      // Supersample: twice the pixels even on 1x screens, so the globe imagery comes in at full detail.
      pixelRatio: Math.min(Math.max(window.devicePixelRatio || 1, 2), 3)
    });
    map.touchZoomRotate.disableRotation();
    mapRef.current = map;

    map.on("load", () => {
      // Keep the globe and the landing point centred in the part of the map the drawer does not cover.
      map.setPadding({ top: 0, bottom: 0, left: 0, right: live.current.insetRight ?? 0 });
      addLayers(map);
      loadedRef.current = true;
      syncStations(map);
      syncHeat(map);
      syncLocation(map);
      if (!compact && canPlayIntro()) startIntro(selectedTarget(), STATION_ZOOM);
    });

    map.on("click", "stations", (e) => {
      const f = e.features?.[0];
      if (!f) return;
      live.current.onSelect(f.properties.id);
      popupRef.current?.remove();
      popupRef.current = new Popup({ offset: 14, closeButton: false, className: "aq-popup" })
        .setLngLat(f.geometry.coordinates)
        .setDOMContent(popupContent(f.properties))
        .addTo(map);
    });
    map.on("mouseenter", "stations", () => (map.getCanvas().style.cursor = "pointer"));
    map.on("mouseleave", "stations", () => (map.getCanvas().style.cursor = ""));

    // Space layer: stars behind the map, and the satellite on its orbit in front of it.
    // Runs while the globe is visible; near the ground it only checks the zoom.
    const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    const starfield = createStarfield();
    let spaceRaf = 0;
    const tick = (now) => {
      spaceRaf = requestAnimationFrame(tick);
      const bg = spaceRef.current;
      const fg = orbitRef.current;
      if (!bg || !fg) return;
      const t = reduced ? 0 : now;
      const w = bg.clientWidth;
      const h = bg.clientHeight;
      const dpr = Math.min(Math.max(window.devicePixelRatio || 1, 2), 3);
      for (const c of [bg, fg]) {
        if (c.width !== Math.round(w * dpr)) c.width = Math.round(w * dpr);
        if (c.height !== Math.round(h * dpr)) c.height = Math.round(h * dpr);
      }
      const fctx = fg.getContext("2d");
      fctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      fctx.clearRect(0, 0, w, h);
      const space = spaceVisibility(map.getZoom());
      wrapRef.current?.classList.toggle("far", space > 0.5);
      if (space <= 0.01) return;
      const bctx = bg.getContext("2d");
      bctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      starfield(bctx, w, h, dpr, t);
      if (!loadedRef.current) return;
      const disc = globeDisc(map);
      drawGlobeLight(fctx, disc, space);
      if (wrapRef.current?.classList.contains("intro")) return;
      drawOrbit(fctx, disc, space);
      const sat = satelliteOnScreen(disc, t);
      if (sat.visible) drawSatellite(fctx, sat.x, sat.y, sat.angle, space, true);
    };
    spaceRaf = requestAnimationFrame(tick);

    const ro = new ResizeObserver(() => map.resize());
    ro.observe(containerRef.current);

    const onKey = (e) => {
      if (e.key === "Escape") skipRef.current?.();
    };
    window.addEventListener("keydown", onKey);

    return () => {
      cancelAnimationFrame(spaceRaf);
      window.removeEventListener("keydown", onKey);
      ro.disconnect();
      skipRef.current?.();
      loadedRef.current = false;
      map.remove();
      mapRef.current = null;
    };
    // The map is created once per mount; later prop changes go through the sync effects below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [compact]);

  useEffect(() => syncStations(), [stations, selectedId, t]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => syncHeat(), [heat, heatUrl]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => syncLocation(), [userLocation]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const map = mapRef.current;
    if (map && loadedRef.current) map.easeTo({ padding: { top: 0, bottom: 0, left: 0, right: insetRight }, duration: 400 });
  }, [insetRight]);

  // Bring a newly selected station into view (chatbot "open Cầu Giấy", list clicks).
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !loadedRef.current || compact || skipRef.current) return;
    const s = stations.find((st) => st.id === selectedId);
    if (s && !map.getBounds().contains([s.lng, s.lat])) map.easeTo({ center: [s.lng, s.lat], duration: 900 });
  }, [selectedId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Finish a "locate me" request once the browser answers.
  useEffect(() => {
    if (!pendingLocateRef.current) return;
    if (userLocation) {
      pendingLocateRef.current = false;
      if (nearestId != null) onSelect(nearestId);
      startIntro(userLocation, USER_ZOOM);
    } else if (["denied", "unavailable", "error", "ready"].includes(locationStatus)) {
      // No usable position (blocked, or outside Hanoi): the satellite points at the selected area instead.
      pendingLocateRef.current = false;
      startIntro(selectedTarget(), STATION_ZOOM);
    }
  }, [userLocation, locationStatus]); // eslint-disable-line react-hooks/exhaustive-deps

  const map = () => mapRef.current;

  return (
    <div ref={wrapRef} className={`globe-map ${compact ? "compact" : ""}`}>
      <canvas ref={spaceRef} className="space-bg" aria-hidden="true" />
      <div ref={containerRef} className="globe-canvas" />
      <canvas ref={orbitRef} className="orbit-layer" aria-hidden="true" />
      <canvas ref={overlayRef} className="intro-overlay" onClick={() => skipRef.current?.()} aria-hidden="true" />
      <div className="intro-skip" aria-hidden="true">{t("map.skipIntro")}</div>

      {!compact && (
        <div className="map-controls">
          <div className="map-ctl-group">
            <button type="button" onClick={() => map()?.zoomIn({ duration: 250 })} aria-label={t("map.zoomIn")} title={t("map.zoomIn")}><IconPlus size={20} /></button>
            <button type="button" onClick={() => map()?.zoomOut({ duration: 250 })} aria-label={t("map.zoomOut")} title={t("map.zoomOut")}><IconMinus size={20} /></button>
          </div>
          <div className="map-ctl-group">
            {onToggleHeat && (
              <button type="button" className={heat ? "on" : ""} onClick={onToggleHeat} aria-pressed={heat} aria-label={t("dash.heatmap")} title={heat ? t("map.heatOn") : t("map.heatOff")}>
                <IconLayers size={20} />
              </button>
            )}
            <button type="button" onClick={locate} aria-label={t("map.locate")} title={t("map.locateTitle")}>
              <IconSatellite size={20} />
            </button>
            <button type="button" onClick={() => map()?.flyTo({ zoom: globeZoom(map()), duration: 1800, essential: true })} aria-label={t("map.globe")} title={t("map.globeTitle")}>
              <IconGlobe size={20} />
            </button>
            <button type="button" onClick={() => map()?.flyTo({ center: HANOI, zoom: CITY_ZOOM, duration: 1400, essential: true })} aria-label={t("map.reset")} title={t("map.reset")}>
              <IconTarget size={20} />
            </button>
            {onToggleExpand && (
              <button type="button" onClick={onToggleExpand} aria-label={expanded ? t("map.shrink") : t("map.expand")} title={expanded ? t("map.shrink") : t("map.expand")}>
                {expanded ? <IconShrink size={20} /> : <IconExpand size={20} />}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
