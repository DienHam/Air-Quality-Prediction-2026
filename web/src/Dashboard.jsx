import { Suspense, lazy, useCallback, useEffect, useMemo, useState } from "react";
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
const GlobeMap = lazy(() => import("./module/map/GlobeMap"));
const StationMap = lazy(() => import("./module/StationMap"));
import Chat from "./module/Chat/Chat";
import { useUserLocation } from "./module/location";
import Overview from "./module/views/Overview";
import Stations from "./module/views/Stations";
import AirQuality from "./module/views/AirQuality";
import Forecast from "./module/views/Forecast";
import Historical from "./module/views/Historical";
import Models from "./module/views/Models";
import { axisTick, tooltipStyle } from "./module/views/chartStyle";
import { BANDS, formatValue, seriesFor, statusFor } from "./module/aqi";
import { fetchCompare, fetchLatest, fetchModels, fetchStations, fetchTimeseries, openMeteoFallback, triggerCatchup } from "./module/api";
import {
  IconAir,
  IconArrowRight,
  IconClose,
  IconForecast,
  IconHistory,
  IconLogout,
  IconMap,
  IconModels,
  IconPulse,
  IconStations
} from "./module/Icons";

const HAS_WEBGL = (() => {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(canvas.getContext("webgl2") || canvas.getContext("webgl"));
  } catch {
    return false;
  }
})();

const MODULES = [
  { key: "Overview", label: "Overview", Icon: IconPulse, title: "Overview", subtitle: "Hà Nội theo 6 trạm OpenAQ" },
  { key: "Map", label: "Map", Icon: IconMap, title: "Air Quality Map", subtitle: "PM2.5 thực tế · 6 trạm quan trắc" },
  { key: "Stations", label: "Stations", Icon: IconStations, title: "Monitoring Stations", subtitle: "So sánh các trạm OpenAQ" },
  { key: "Air Quality", label: "Air quality", Icon: IconAir, title: "Air Quality", subtitle: "Mức độ, ngưỡng WHO và khuyến nghị" },
  { key: "Forecast", label: "Forecast", Icon: IconForecast, title: "Forecast", subtitle: "PM2.5 t+1 theo mô hình đã chọn" },
  { key: "Models", label: "Models", Icon: IconModels, title: "Models", subtitle: "So sánh MAE / skill trên test OpenAQ-strict" },
  { key: "Historical Data", label: "History", Icon: IconHistory, title: "Historical Data", subtitle: "Observed vs predicted theo giờ" }
];

const mean = (list) => (list.length ? list.reduce((sum, v) => sum + Number(v), 0) / list.length : null);

function pointsToAir(points, nextHourPM25) {
  const times = points.map((p) => p.hour);
  const pm25History = points.map((p) => (p.observed == null ? null : Number(p.observed)));
  const pm10History = points.map((p) => (p.pm10 == null ? null : Number(p.pm10)));
  const predHistory = points.map((p) => (p.predicted == null ? null : Number(p.predicted)));
  let currentIndex = -1;
  for (let i = pm25History.length - 1; i >= 0; i -= 1) {
    if (pm25History[i] != null) {
      currentIndex = i;
      break;
    }
  }
  if (currentIndex < 0) currentIndex = Math.max(0, times.length - 1);
  return {
    times,
    pm25History,
    pm10History,
    predHistory,
    currentIndex,
    pm25: pm25History[currentIndex] ?? null,
    pm10: pm10History[currentIndex] ?? null,
    nextHourPM25: nextHourPM25 ?? null
  };
}

function Dashboard({ user, onLogout, onHome }) {
  const [stations, setStations] = useState([]);
  const [airData, setAirData] = useState({});
  const [models, setModels] = useState([]);
  const [compare, setCompare] = useState(null);
  const [selectedModelId, setSelectedModelId] = useState("lightgbm_v1");
  const [selectedStationId, setSelectedStationId] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [lastUpdate, setLastUpdate] = useState(null);
  const [viewAll, setViewAll] = useState(false);
  const [showLive, setShowLive] = useState(true);
  const [showHeat, setShowHeat] = useState(true);
  const [mapExpanded, setMapExpanded] = useState(false);
  const [activeModule, setActiveModule] = useState("Overview");
  const [period, setPeriod] = useState("24H");
  const [dataSource, setDataSource] = useState("mongo");

  const location = useUserLocation(stations);

  const loadDashboard = useCallback(async (modelId) => {
    setLoading(true);
    setError("");
    try {
      const [stationRows, modelRows, latest, comparePayload] = await Promise.all([
        fetchStations(),
        fetchModels(),
        fetchLatest(modelId),
        fetchCompare().catch(() => null)
      ]);

      const mappedStations = (stationRows.length ? stationRows : latest.stations || []).map((s) => ({
        id: Number(s.location_id ?? s.id),
        location_id: Number(s.location_id ?? s.id),
        name: s.name || String(s.location_id ?? s.id),
        lat: s.lat,
        lng: s.lng ?? s.lon,
        lon: s.lon ?? s.lng,
        in_train: s.in_train
      }));

      if (!mappedStations.length) throw new Error("MongoDB chưa có stations. Chạy import_history trước.");

      const latestById = Object.fromEntries((latest.stations || []).map((s) => [Number(s.location_id ?? s.id), s]));
      const histories = await Promise.all(
        mappedStations.map(async (station) => {
          try {
            const ts = await fetchTimeseries(station.id, modelId, 168);
            return [station.id, pointsToAir(ts.points || [], latestById[station.id]?.nextHourPM25)];
          } catch {
            const snap = latestById[station.id];
            return [
              station.id,
              {
                times: snap?.hour ? [snap.hour] : [],
                pm25History: snap?.pm25 != null ? [snap.pm25] : [],
                pm10History: snap?.pm10 != null ? [snap.pm10] : [],
                predHistory: snap?.nextHourPM25 != null ? [snap.nextHourPM25] : [],
                currentIndex: 0,
                pm25: snap?.pm25 ?? null,
                pm10: snap?.pm10 ?? null,
                nextHourPM25: snap?.nextHourPM25 ?? null
              }
            ];
          }
        })
      );

      const nextAir = Object.fromEntries(histories);
      // Fill missing current PM from Open-Meteo only when Mongo hour is empty.
      const missing = mappedStations.filter((s) => nextAir[s.id]?.pm25 == null && s.lat != null && s.lng != null);
      if (missing.length) {
        try {
          const raw = await openMeteoFallback(missing);
          const locations = Array.isArray(raw) ? raw : [raw];
          locations.forEach((item, index) => {
            const station = missing[index];
            if (!station || !item?.hourly?.time) return;
            const times = item.hourly.time;
            const pm25History = item.hourly.pm2_5 ?? [];
            const pm10History = item.hourly.pm10 ?? [];
            const currentIndex = Math.max(0, times.length - 2);
            nextAir[station.id] = {
              ...(nextAir[station.id] || {}),
              times,
              pm25History,
              pm10History,
              predHistory: nextAir[station.id]?.predHistory || [],
              currentIndex,
              pm25: pm25History[currentIndex] ?? null,
              pm10: pm10History[currentIndex] ?? null,
              nextHourPM25: nextAir[station.id]?.nextHourPM25 ?? pm25History[currentIndex + 1] ?? null
            };
          });
          setDataSource("mongo+open-meteo");
        } catch {
          setDataSource("mongo");
        }
      } else {
        setDataSource("mongo");
      }

      setStations(mappedStations);
      setAirData(nextAir);
      setModels(modelRows || []);
      setCompare(comparePayload);
      setSelectedStationId((prev) => prev ?? mappedStations[0]?.id ?? null);
      setLastUpdate(new Date());
    } catch (err) {
      console.error(err);
      setError(err.message || "Không tải được dữ liệu từ API Mongo.");
      setDataSource("error");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    let refreshTimer;

    async function bootstrap() {
      try {
        const catchup = await triggerCatchup({ force: false, background: true });
        if (!cancelled && catchup?.status === "started") {
          // Reload once catch-up has had time to crawl + score after downtime.
          refreshTimer = setTimeout(() => {
            if (!cancelled) loadDashboard(selectedModelId);
          }, 45_000);
        }
      } catch (err) {
        console.warn("Catch-up trigger failed:", err);
      }
    }

    bootstrap();
    loadDashboard(selectedModelId);
    const interval = setInterval(() => loadDashboard(selectedModelId), 15 * 60 * 1000);
    return () => {
      cancelled = true;
      clearInterval(interval);
      if (refreshTimer) clearTimeout(refreshTimer);
    };
  }, [selectedModelId, loadDashboard]);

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

  const selectedStation = stationValues.find((station) => station.id === selectedStationId) ?? stationValues[0] ?? {};
  const currentPM25 = selectedStation.pm25 ?? null;
  const nextHourPM25 = selectedStation.nextHourPM25 ?? null;
  const change = currentPM25 != null && nextHourPM25 != null ? nextHourPM25 - currentPM25 : null;
  const changePercent = currentPM25 > 0 && change != null ? (change / currentPM25) * 100 : null;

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

  const drawerSeries = useMemo(
    () => seriesFor(selectedStation, period === "7D" ? 168 : 24),
    [selectedStation, period]
  );

  function openStation(id) {
    setSelectedStationId(id);
    setActiveModule("Map");
  }

  const current = MODULES.find((m) => m.key === activeModule) ?? MODULES[0];
  const isMap = activeModule === "Map";
  const wide = isMap && mapExpanded;
  const statusText = error ? "API unavailable" : loading ? "Updating data" : `Source · ${dataSource}`;
  const stationProps = {
    stationValues,
    selectedId: selectedStationId,
    onSelect: setSelectedStationId,
    models,
    selectedModelId,
    onSelectModel: setSelectedModelId
  };
  const modelLabel = models.find((m) => m.model_id === selectedModelId)?.display_name || selectedModelId;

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
          <div className="rail-status" title={error ? "API unavailable" : loading ? "Connecting…" : "Mongo API online"}>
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
              <div className="eyebrow">HANOI · OPENAQ + MODEL FORECASTS</div>
              <h1>{current.title}</h1>
              <p>{current.subtitle}</p>
            </div>
            <div className="header-tools">
              <select
                className="select"
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                aria-label="Mô hình dự báo"
                title="Mô hình dự báo"
              >
                {(models.length ? models : [{ model_id: "timesfm3", display_name: "TimesFM-3" }]).map((m) => (
                  <option key={m.model_id} value={m.model_id}>{m.display_name || m.model_id}</option>
                ))}
              </select>
              <div className="update-chip">
                <span className={`online-dot ${loading || error ? "muted" : ""}`} />
                <div>
                  <span>{statusText}</span>
                  <strong>{lastUpdate ? lastUpdate.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" }) : "--:--"}</strong>
                </div>
              </div>
              {isMap && (
                <>
                  <button type="button" role="switch" aria-checked={showHeat} className={`live-toggle ${showHeat ? "on" : ""}`} onClick={() => setShowHeat((v) => !v)}>
                    <span className="switch"><i /></span>
                    Heatmap
                  </button>
                  <button type="button" role="switch" aria-checked={showLive} className={`live-toggle ${showLive ? "on" : ""}`} onClick={() => setShowLive((v) => !v)}>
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
                    <div className="eyebrow">LIVE DATA · {String(modelLabel).toUpperCase()}</div>
                    <h2>{viewAll ? "All stations" : selectedStation.name || "Station"}</h2>
                  </div>
                  <button className="icon-button" onClick={() => setShowLive(false)} aria-label="Hide live data" type="button">
                    <IconClose size={16} />
                  </button>
                </div>

                <div className="drawer-body">
                  {viewAll ? (
                    <>
                      <div className="drawer-summary">
                        <div><span>Stations online</span><strong>{city.count}<small> / {stationValues.length || 6}</small></strong></div>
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
                        <span className="eyebrow">MODEL · +1 HOUR</span>
                        <div className="forecast-line">
                          <strong>{formatValue(nextHourPM25)}</strong>
                          <span className={change != null && change > 0 ? "up" : "down"}>
                            {change == null ? "--" : `${change > 0 ? "+" : ""}${change.toFixed(1)}`}
                            {changePercent != null && ` (${changePercent > 0 ? "+" : ""}${changePercent.toFixed(1)}%)`}
                          </span>
                        </div>
                        <p>Dự báo từ MongoDB `predictions_hourly` · model {modelLabel}.</p>
                      </div>

                      <div className="drawer-chart">
                        <div className="drawer-chart-head">
                          <h3>PM2.5 trend</h3>
                          <div className="segmented small" role="group" aria-label="Range">
                            {["24H", "7D"].map((item) => (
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
                              <Line type="monotone" dataKey="hist" name="Observed" stroke="#2f6f5e" strokeWidth={2} dot={false} connectNulls />
                              <Line type="monotone" dataKey="pred" name="Predicted" stroke="#e8833a" strokeWidth={2} strokeDasharray="4 3" dot={false} connectNulls />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </>
                  )}
                  {error && <div className="api-error">{error}</div>}
                </div>

                <button className="view-all-button" type="button" onClick={() => setViewAll((v) => !v)}>
                  {viewAll ? "Back to selected station" : `View all ${stationValues.length || 6} stations`} <IconArrowRight size={16} />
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
              {activeModule === "Models" && (
                <Models
                  models={models}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                  compare={compare}
                />
              )}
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
