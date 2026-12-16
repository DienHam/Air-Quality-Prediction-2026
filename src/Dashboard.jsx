import { Suspense, lazy, useEffect, useMemo, useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip
} from "recharts";
import "./index.css";
import "./module/views/views.css";
// Both maps are heavy (MapLibre, Leaflet): load them only when the Map page opens.
const GlobeMap = lazy(() => import("./module/map/GlobeMap"));
const StationMap = lazy(() => import("./module/StationMap"));
import Chat from "./module/Chat/Chat";
import { useUserLocation } from "./module/location";
import Overview from "./module/views/Overview";
import Stations from "./module/views/Stations";
import AirQuality from "./module/views/AirQuality";
import Forecast from "./module/views/Forecast";
import Historical from "./module/views/Historical";
import { axisTick, tooltipStyle } from "./module/views/chartStyle";
import { BANDS, formatValue, seriesFor, statusFor } from "./module/aqi";
import {
  IconAir,
  IconArrowRight,
  IconClose,
  IconForecast,
  IconHistory,
  IconLogout,
  IconMap,
  IconPulse,
  IconStations
} from "./module/Icons";

// The globe map needs WebGL; without it the dashboard falls back to the Leaflet map.
const HAS_WEBGL = (() => {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
})();

const MODULES = [
  { key: "Overview", label: "Overview", Icon: IconPulse, title: "Overview", subtitle: "Hà Nội theo số đo trạm OpenAQ" },
  { key: "Map", label: "Map", Icon: IconMap, title: "Air Quality Map", subtitle: "PM2.5 và PM10 tại các trạm quan trắc" },
  { key: "Stations", label: "Stations", Icon: IconStations, title: "Monitoring Stations", subtitle: "So sánh và sắp xếp các trạm" },
  { key: "Air Quality", label: "Air quality", Icon: IconAir, title: "Air Quality", subtitle: "Mức độ, ngưỡng WHO và khuyến nghị" },
  { key: "Forecast", label: "Forecast", Icon: IconForecast, title: "Forecast", subtitle: "PM2.5 giờ tiếp theo (nhãn t+1 trong crawl)" },
  { key: "Historical Data", label: "History", Icon: IconHistory, title: "Historical Data", subtitle: "30 ngày gần nhất từ dữ liệu crawl" }
];

const mean = (list) => (list.length ? list.reduce((sum, v) => sum + Number(v), 0) / list.length : null);

function Dashboard({ user, onLogout, onHome }) {
  const [stations, setStations] = useState([]);
  const [airData, setAirData] = useState({});
  const [selectedStationId, setSelectedStationId] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdate, setLastUpdate] = useState(null);
  const [dataAsOf, setDataAsOf] = useState(null);
  const [viewAll, setViewAll] = useState(false);
  const [showLive, setShowLive] = useState(true);
  const [showHeat, setShowHeat] = useState(true);
  const [mapExpanded, setMapExpanded] = useState(false);
  const location = useUserLocation(stations);
  const [activeModule, setActiveModule] = useState("Overview");
  const [period, setPeriod] = useState("24H");

  useEffect(() => {
    let cancelled = false;

    async function loadCrawledData() {
      setLoading(true);
      setError("");
      try {
        const [stationsRes, airRes] = await Promise.all([
          fetch("/data/stations.json"),
          fetch("/data/air.json")
        ]);
        if (!stationsRes.ok || !airRes.ok) {
          throw new Error(`Static data HTTP ${stationsRes.status}/${airRes.status}`);
        }
        const meta = await stationsRes.json();
        const air = await airRes.json();
        const list = Array.isArray(meta.stations) ? meta.stations : [];
        const next = {};
        list.forEach((station) => {
          const row = air[String(station.id)];
          if (!row?.times) return;
          next[station.id] = row;
        });

        if (!cancelled) {
          setStations(list);
          setAirData(next);
          setSelectedStationId(meta.defaultStationId ?? list[0]?.id ?? null);
          setDataAsOf(meta.asOf ? new Date(meta.asOf) : null);
          setLastUpdate(meta.asOf ? new Date(meta.asOf) : new Date());
          if (!Object.keys(next).length) setError("Không có chuỗi giờ trong public/data.");
        }
      } catch (err) {
        console.error("Crawled data load error:", err);
        if (!cancelled) {
          setError("Không tải được dữ liệu crawl. Chạy python scripts/export_dashboard_data.py rồi refresh.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    loadCrawledData();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    const onKey = (event) => {
      if (event.key === "Escape") setMapExpanded(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const stationValues = useMemo(
    () => stations.map((station) => ({ ...station, ...(airData[station.id] ?? {}) })),
    [stations, airData]
  );

  const selectedStation =
    stationValues.find((station) => station.id === selectedStationId) ?? stationValues[0] ?? { name: "—", id: null };
  const currentPM25 = selectedStation.pm25 ?? null;
  const nextHourPM25 = selectedStation.nextHourPM25 ?? null;
  const change = currentPM25 != null && nextHourPM25 != null ? nextHourPM25 - currentPM25 : null;
  const changePercent = currentPM25 > 0 && change != null ? (change / currentPM25) * 100 : null;

  // Hanoi-wide average at every hourly index (stations share the same time axis).
  const cityAvg = useMemo(() => {
    const length = Math.max(0, ...stationValues.map((s) => s.pm25History?.length ?? 0));
    return Array.from({ length }, (_, i) => {
      const values = stationValues.map((s) => s.pm25History?.[i]).filter((v) => v != null && Number.isFinite(Number(v)));
      return values.length ? mean(values) : null;
    });
  }, [stationValues]);

  const city = useMemo(() => {
    const live = stationValues.filter((s) => s.pm25 != null && Number.isFinite(Number(s.pm25)));
    const sorted = [...live].sort((a, b) => b.pm25 - a.pm25);
    return {
      count: live.length,
      avg25: mean(live.map((s) => s.pm25)),
      avg10: mean(stationValues.map((s) => s.pm10).filter((v) => v != null)),
      avgNext: mean(stationValues.map((s) => s.nextHourPM25).filter((v) => v != null)),
      highest: sorted[0] ?? null,
      lowest: sorted[sorted.length - 1] ?? null
    };
  }, [stationValues]);

  const drawerSeries = useMemo(() => {
    const hours = period === "30D" ? 720 : period === "7D" ? 168 : 24;
    return seriesFor(selectedStation, hours);
  }, [selectedStation, period]);

  function openStation(id) {
    setSelectedStationId(id);
    setActiveModule("Map");
  }

  const current = MODULES.find((m) => m.key === activeModule) ?? MODULES[0];
  const isMap = activeModule === "Map";
  const wide = isMap && mapExpanded;
  const statusText = error ? "Data unavailable" : loading ? "Loading crawl data" : "Data as of";
  const stationProps = { stationValues, selectedId: selectedStationId, onSelect: setSelectedStationId };
  const stationTotal = stations.length || stationValues.length;

  return (
    <div className={`page ${wide ? "wide" : ""}`}>
      <div className="dashboard">
        <nav className="rail" aria-label="Main modules">
          <button className="brand-mark" type="button" onClick={onHome} title="Về trang giới thiệu" aria-label="Về trang giới thiệu">AQ</button>
          {MODULES.map(({ key, label, Icon }) => (
            <button
              key={key}
              className={`rail-link ${activeModule === key ? "active" : ""}`}
              onClick={() => setActiveModule(key)}
              aria-current={activeModule === key ? "page" : undefined}
              type="button"
            >
              <Icon />
              <span>{label}</span>
            </button>
          ))}
          <div className="rail-status" title={error ? "Data unavailable" : loading ? "Loading…" : "OpenAQ crawl loaded"}>
            <span className={`online-dot ${loading || error ? "muted" : ""}`} />
          </div>
          {user && (
            <div className="rail-user">
              <span className="avatar" title={user.guest ? "Khách" : `${user.name} · ${user.email}`}>
                {(user.name || "K").trim().charAt(0).toUpperCase()}
              </span>
              <button type="button" className="rail-logout" onClick={onLogout} aria-label="Đăng xuất" title="Đăng xuất">
                <IconLogout size={18} />
              </button>
            </div>
          )}
        </nav>

        <div className="main">
          <header className="header">
            <div>
              <div className="eyebrow">HANOI · OPENAQ CRAWL</div>
              <h1>{current.title}</h1>
              <p>{current.subtitle}</p>
            </div>
            <div className="header-tools">
              <div className="update-chip">
                <span className={`online-dot ${loading || error ? "muted" : ""}`} />
                <div>
                  <span>{statusText}</span>
                  <strong>
                    {lastUpdate
                      ? lastUpdate.toLocaleString("vi-VN", {
                          day: "2-digit",
                          month: "2-digit",
                          year: "numeric",
                          hour: "2-digit",
                          minute: "2-digit"
                        })
                      : "--"}
                  </strong>
                </div>
              </div>
              {isMap && (
                <>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={showHeat}
                    className={`live-toggle ${showHeat ? "on" : ""}`}
                    onClick={() => setShowHeat((v) => !v)}
                  >
                    <span className="switch"><i /></span>
                    Heatmap
                  </button>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={showLive}
                    className={`live-toggle ${showLive ? "on" : ""}`}
                    onClick={() => setShowLive((v) => !v)}
                  >
                    <span className="switch"><i /></span>
                    Live data
                  </button>
                </>
              )}
            </div>
          </header>

          {error && !isMap && <div className="banner">{error}</div>}

          {isMap ? (
            <div className="stage">
              <Suspense fallback={<div className="map-loading">Đang tải bản đồ…</div>}>
              {HAS_WEBGL ? (
                <GlobeMap
                  stations={stationValues}
                  selectedId={selectedStationId}
                  onSelect={setSelectedStationId}
                  heat={showHeat}
                  onToggleHeat={() => setShowHeat((v) => !v)}
                  userLocation={location.inHanoi ? location.coords : null}
                  nearestId={location.nearest?.station.id ?? null}
                  locationStatus={location.status}
                  onRequestLocation={location.request}
                  insetRight={showLive && window.innerWidth > 720 ? (viewAll ? 362 : 332) : 0}
                  expanded={mapExpanded}
                  onToggleExpand={() => setMapExpanded((v) => !v)}
                />
              ) : (
                <StationMap
                  stations={stationValues}
                  selectedId={selectedStationId}
                  onSelect={setSelectedStationId}
                  heat={showHeat}
                  onToggleHeat={() => setShowHeat((v) => !v)}
                  userLocation={location.inHanoi ? location.coords : null}
                  expanded={mapExpanded}
                  onToggleExpand={() => setMapExpanded((v) => !v)}
                />
              )}
              </Suspense>

              <div className="map-legend">
                <strong>PM2.5</strong>
                {BANDS.map((band) => (
                  <span key={band.className}><i style={{ background: band.color }} />{band.label}<small>{band.range}</small></span>
                ))}
              </div>

              <aside className={`drawer ${showLive ? "open" : ""} ${viewAll ? "expanded" : ""}`} aria-hidden={!showLive}>
                <div className="drawer-heading">
                  <div>
                    <div className="eyebrow">LIVE DATA</div>
                    <h2>{viewAll ? "All monitoring areas" : selectedStation.name}</h2>
                  </div>
                  <button className="icon-button" onClick={() => setShowLive(false)} aria-label="Hide live data" type="button">
                    <IconClose size={16} />
                  </button>
                </div>

                <div className="drawer-body">
                  {viewAll ? (
                    <>
                      <div className="drawer-summary">
                        <div><span>Stations with PM2.5</span><strong>{city.count}<small> / {stationTotal}</small></strong></div>
                        <div><span>Average PM2.5</span><strong>{formatValue(city.avg25)}<small> µg/m³</small></strong></div>
                      </div>
                      <div className="drawer-station-list">
                        {stationValues.map((station) => {
                          const status = statusFor(station.pm25);
                          return (
                            <button
                              type="button"
                              key={station.id}
                              className={`drawer-station ${station.id === selectedStationId ? "selected" : ""}`}
                              onClick={() => setSelectedStationId(station.id)}
                            >
                              <span className="dot" style={{ background: status.color }} />
                              <span className="station-label">{station.name}<small>{status.label}</small></span>
                              <strong>{formatValue(station.pm25)}</strong>
                            </button>
                          );
                        })}
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="selected-value">
                        <span className="eyebrow">CURRENT PM2.5</span>
                        <div className="large-value">{loading && currentPM25 == null ? "…" : formatValue(currentPM25)}<span>µg/m³</span></div>
                        <span className={`pill ${statusFor(currentPM25).className}`}><i />{statusFor(currentPM25).label}</span>
                      </div>

                      <div className="metric-pair">
                        <div className="metric-tile"><span>PM10</span><strong>{formatValue(selectedStation.pm10)}<small> µg/m³</small></strong></div>
                        <div className="metric-tile"><span>Next hour</span><strong>{formatValue(nextHourPM25)}<small> µg/m³</small></strong></div>
                      </div>

                      <div className="forecast-card">
                        <span className="eyebrow">FORECAST · +1 HOUR</span>
                        <div className="forecast-line">
                          <strong>{formatValue(nextHourPM25)}</strong>
                          <span className={change != null && change > 0 ? "up" : "down"}>
                            {change == null ? "--" : `${change > 0 ? "+" : ""}${change.toFixed(1)}`}
                            {changePercent != null && ` (${changePercent > 0 ? "+" : ""}${changePercent.toFixed(1)}%)`}
                          </span>
                        </div>
                        <p>
                          Giờ t+1 lấy từ nhãn crawl (`pm25_next`), chưa phải mô hình đã train.
                          {dataAsOf ? ` Dữ liệu chốt ${dataAsOf.toLocaleDateString("vi-VN")}.` : ""}
                        </p>
                      </div>

                      <div className="drawer-chart">
                        <div className="drawer-chart-head">
                          <h3>PM2.5 trend</h3>
                          <div className="segmented small" role="group" aria-label="Range">
                            {["24H", "7D", "30D"].map((item) => (
                              <button key={item} type="button" className={period === item ? "on" : ""} onClick={() => setPeriod(item)}>{item}</button>
                            ))}
                          </div>
                        </div>
                        <div className="chart-box small">
                          <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={drawerSeries} margin={{ top: 6, right: 6, left: -26, bottom: 0 }}>
                              <CartesianGrid stroke="#eeebe3" vertical={false} />
                              <XAxis dataKey="axis" tick={axisTick} tickLine={false} axisLine={false} minTickGap={32} />
                              <YAxis tick={axisTick} tickLine={false} axisLine={false} />
                              <Tooltip contentStyle={tooltipStyle} labelFormatter={(_, p) => p?.[0]?.payload?.full} formatter={(v, name) => [`${Number(v).toFixed(1)} µg/m³`, name]} />
                              <Line type="monotone" dataKey="hist" name="Measured" stroke="#2f6f5e" strokeWidth={2} dot={false} connectNulls />
                              <Line type="monotone" dataKey="fc" name="Forecast" stroke="#e8833a" strokeWidth={2} strokeDasharray="4 3" dot={false} connectNulls />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </>
                  )}
                  {error && <div className="api-error">{error}</div>}
                </div>

                <button className="view-all-button" type="button" onClick={() => setViewAll((v) => !v)}>
                  {viewAll ? "Back to selected station" : `View all ${stationTotal} stations`} <IconArrowRight size={16} />
                </button>
              </aside>
            </div>
          ) : (
            <div className="view" key={activeModule}>
              {activeModule === "Overview" && (
                <Overview {...stationProps} city={city} cityAvg={cityAvg} onOpenStation={openStation} />
              )}
              {activeModule === "Stations" && <Stations {...stationProps} onOpenStation={openStation} />}
              {activeModule === "Air Quality" && <AirQuality city={city} stationValues={stationValues} />}
              {activeModule === "Forecast" && <Forecast {...stationProps} city={city} cityAvg={cityAvg} />}
              {activeModule === "Historical Data" && <Historical {...stationProps} cityAvg={cityAvg} />}
            </div>
          )}
        </div>
      </div>

      <Chat
        stations={stationValues}
        selected={selectedStation}
        city={city}
        cityAvg={cityAvg}
        lastUpdate={lastUpdate}
        view={activeModule}
        location={location}
        onNavigate={setActiveModule}
        onSelectStation={setSelectedStationId}
      />
    </div>
  );
}

export default Dashboard;
