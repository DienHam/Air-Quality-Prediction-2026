import { useEffect, useMemo, useRef } from "react";
import L from "leaflet";
import { MapContainer, TileLayer, Circle, CircleMarker, Popup, ImageOverlay, Pane, Tooltip, useMap } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { formatValue, statusFor } from "./aqi";
import { HEAT_BOUNDS, buildHeatImage, heatPoints } from "./map/heat";
import { IconExpand, IconLayers, IconMinus, IconPlus, IconShrink, IconTarget } from "./Icons";

const CENTER = [21.0285, 105.8342];

function HeatLayer({ stations }) {
  const url = useMemo(() => {
    const points = heatPoints(stations);
    return points.length ? buildHeatImage(points) : null;
  }, [stations]);

  if (!url) return null;
  return (
    <Pane name="heat" style={{ zIndex: 350, pointerEvents: "none" }}>
      <ImageOverlay url={url} bounds={HEAT_BOUNDS} interactive={false} />
    </Pane>
  );
}

function FitHanoi({ zoom }) {
  const map = useMap();
  useEffect(() => {
    map.setView(CENTER, zoom);
    const timer = setTimeout(() => map.invalidateSize(), 150);
    return () => clearTimeout(timer);
  }, [map, zoom]);
  return null;
}

function MapControls({ zoom, expanded, onToggleExpand, heat, onToggleHeat }) {
  const map = useMap();
  const ref = useRef(null);

  // Keep clicks and scrolls on the buttons from reaching the map underneath.
  useEffect(() => {
    if (!ref.current) return;
    L.DomEvent.disableClickPropagation(ref.current);
    L.DomEvent.disableScrollPropagation(ref.current);
  }, []);

  // The map container changes size when the dashboard expands or shrinks.
  useEffect(() => {
    const timer = setTimeout(() => map.invalidateSize(), 400);
    return () => clearTimeout(timer);
  }, [map, expanded]);

  return (
    <div className="map-controls" ref={ref}>
      <div className="map-ctl-group">
        <button type="button" onClick={() => map.zoomIn()} aria-label="Zoom in" title="Phóng to"><IconPlus size={20} /></button>
        <button type="button" onClick={() => map.zoomOut()} aria-label="Zoom out" title="Thu nhỏ"><IconMinus size={20} /></button>
      </div>
      <div className="map-ctl-group">
        {onToggleHeat && (
          <button
            type="button"
            className={heat ? "on" : ""}
            onClick={onToggleHeat}
            aria-pressed={heat}
            aria-label="Heatmap"
            title={heat ? "Tắt heatmap" : "Bật heatmap"}
          >
            <IconLayers size={20} />
          </button>
        )}
        <button type="button" onClick={() => map.flyTo(CENTER, zoom, { duration: 0.6 })} aria-label="Reset view" title="Về giữa Hà Nội"><IconTarget size={20} /></button>
        {onToggleExpand && (
          <button type="button" onClick={onToggleExpand} aria-label={expanded ? "Exit full width" : "Full width"} title={expanded ? "Thu gọn (Esc)" : "Mở rộng bản đồ"}>
            {expanded ? <IconShrink size={20} /> : <IconExpand size={20} />}
          </button>
        )}
      </div>
    </div>
  );
}

export default function StationMap({ stations, selectedId, onSelect, compact = false, heat = false, onToggleHeat, expanded = false, onToggleExpand, userLocation = null }) {
  const zoom = compact ? 11.5 : 12;
  return (
    <MapContainer
      center={CENTER}
      zoom={zoom}
      minZoom={9}
      maxZoom={18}
      zoomSnap={0.25}
      zoomDelta={0.5}
      wheelPxPerZoomLevel={90}
      wheelDebounceTime={20}
      scrollWheelZoom={!compact}
      zoomControl={false}
      className="leaflet-map"
    >
      <FitHanoi zoom={zoom} />
      {!compact && (
        <MapControls zoom={zoom} expanded={expanded} onToggleExpand={onToggleExpand} heat={heat} onToggleHeat={onToggleHeat} />
      )}
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />
      {heat && <HeatLayer stations={stations} />}
      {stations.map((station) => {
        const status = statusFor(station.pm25);
        const selected = station.id === selectedId;
        return (
          <CircleMarker
            key={station.id}
            center={[station.lat, station.lng]}
            radius={selected ? 12 : 8}
            pathOptions={{
              color: selected ? "#ffffff" : status.color,
              weight: selected ? 3 : 2,
              fillColor: status.color,
              fillOpacity: 0.9
            }}
            eventHandlers={{ click: () => onSelect(station.id) }}
          >
            <Popup>
              <div className="map-popup">
                <strong>{station.name}</strong>
                <span>PM2.5 · {formatValue(station.pm25)} µg/m³</span>
                <span>PM10 · {formatValue(station.pm10)} µg/m³</span>
                <em>{status.label}</em>
              </div>
            </Popup>
          </CircleMarker>
        );
      })}
      {userLocation && (
        <>
          {userLocation.accuracy < 3000 && (
            <Circle
              center={[userLocation.lat, userLocation.lng]}
              radius={userLocation.accuracy}
              interactive={false}
              pathOptions={{ color: "#2563eb", weight: 1, opacity: 0.5, fillColor: "#2563eb", fillOpacity: 0.08 }}
            />
          )}
          <CircleMarker
            center={[userLocation.lat, userLocation.lng]}
            radius={7}
            pathOptions={{ color: "#ffffff", weight: 3, fillColor: "#2563eb", fillOpacity: 1 }}
          >
            <Tooltip direction="top" offset={[0, -8]}>Vị trí của bạn</Tooltip>
          </CircleMarker>
        </>
      )}
    </MapContainer>
  );
}
