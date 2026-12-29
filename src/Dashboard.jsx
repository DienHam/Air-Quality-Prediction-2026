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
import Models from "./module/views/Models";
import { axisTick, tooltipStyle } from "./module/views/chartStyle";
import { BANDS, formatValue, seriesFor, statusFor } from "./module/aqi";
import { useLanguage } from "./i18n/LanguageContext";
import LanguageSwitch from "./i18n/LanguageSwitch";
import {
  IconAir,
  IconArrowRight,
  IconClose,
  IconForecast,
  IconHistory,
  IconLayers,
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
  { key: "Overview", labelKey: "dash.overview", Icon: IconPulse, titleKey: "dash.overviewTitle", subtitleKey: "dash.overviewSub" },
  { key: "Map", labelKey: "dash.map", Icon: IconMap, titleKey: "dash.mapTitle", subtitleKey: "dash.mapSub" },
  { key: "Stations", labelKey: "dash.stations", Icon: IconStations, titleKey: "dash.stationsTitle", subtitleKey: "dash.stationsSub" },
  { key: "Air Quality", labelKey: "dash.air", Icon: IconAir, titleKey: "dash.airTitle", subtitleKey: "dash.airSub" },
  { key: "Forecast", labelKey: "dash.forecast", Icon: IconForecast, titleKey: "dash.forecastTitle", subtitleKey: "dash.forecastSub" },
  { key: "Models", labelKey: "dash.models", Icon: IconLayers, titleKey: "dash.modelsTitle", subtitleKey: "dash.modelsSub" },
  { key: "Historical Data", labelKey: "dash.history", Icon: IconHistory, titleKey: "dash.historyTitle", subtitleKey: "dash.historySub" }
];

const mean = (list) => (list.length ? list.reduce((sum, v) => sum + Number(v), 0) / list.length : null);
const HIDDEN_MODEL_IDS = new Set(["catboost_v4", "xgboost_v4", "ensemble_v4"]);

function visibleModels(list) {
  return (Array.isArray(list) ? list : []).filter((model) => !HIDDEN_MODEL_IDS.has(model.model_id));
}

function visibleForecasts(pack) {
  return Object.fromEntries(Object.entries(pack || {}).filter(([id]) => !HIDDEN_MODEL_IDS.has(id)));
}

function Dashboard({ user, onLogout, onHome }) {
  const { lang, t } = useLanguage();
  const [stations, setStations] = useState([]);
  const [airData, setAirData] = useState({});
  const [models, setModels] = useState([]);
  const [forecasts, setForecasts] = useState({});
  const [selectedModelId, setSelectedModelId] = useState("ensemble_v3");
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
        const [stationsRes, airRes, modelsRes] = await Promise.all([
          fetch("/data/stations.json"),
          fetch("/data/air.json"),
          fetch("/data/models.json")
        ]);
        if (!stationsRes.ok || !airRes.ok) {
          throw new Error(`Static data HTTP ${stationsRes.status}/${airRes.status}`);
        }
        const meta = await stationsRes.json();
        const air = await airRes.json();
        const modelPack = modelsRes.ok ? await modelsRes.json() : { models: [], forecasts: {}, defaultModelId: "ensemble_v3" };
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
          const nextModels = visibleModels(modelPack.models);
          const nextForecasts = visibleForecasts(modelPack.forecasts);
          const defaultModelId = modelPack.defaultModelId || "ensemble_v3";
          setModels(nextModels);
          setForecasts(nextForecasts);
          setSelectedModelId(
            nextModels.some((model) => model.model_id === defaultModelId) ? defaultModelId : "ensemble_v3"
          );
          setSelectedStationId(meta.defaultStationId ?? list[0]?.id ?? null);
          setDataAsOf(meta.asOf ? new Date(meta.asOf) : null);
          setLastUpdate(meta.asOf ? new Date(meta.asOf) : new Date());
          if (!Object.keys(next).length) setError("noSeries");
        }
      } catch (err) {
        console.error("Crawled data load error:", err);
        if (!cancelled) {
          setError("loadFail");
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
    () =>
      stations.map((station) => {
        const air = airData[station.id] ?? {};
        const pack = forecasts[selectedModelId];
        const latest = pack?.latest?.[String(station.id)];
        const fallback = pack?.fallback?.[String(station.id)];
        const modelNext = latest ?? fallback?.value ?? null;
        return {
          ...station,
          ...air,
          modelHistory: pack?.history?.[String(station.id)] ?? null,
          nextHourPM25: modelNext ?? air.nextHourPM25 ?? null,
          forecastSource: latest != null ? "model" : fallback?.value != null ? "model-fallback" : "crawl"
        };
      }),
    [stations, airData, forecasts, selectedModelId]
  );

  const selectedModel = models.find((m) => m.model_id === selectedModelId);
  const modelLabel = selectedModel?.display_name || selectedModelId;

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
  const statusText = error ? t("dash.unavailable") : loading ? t("dash.loading") : t("dash.asOf");
  const stationProps = { stationValues, selectedId: selectedStationId, onSelect: setSelectedStationId };
  const stationTotal = stations.length || stationValues.length;
  const errorText = error === "noSeries" ? t("dash.noSeries") : error === "loadFail" ? t("dash.loadFail") : error;
  const locale = lang === "en" ? "en-GB" : "vi-VN";
  const guestName = user?.guest ? t("guest") : user?.name;

  return (
    <div className={`page ${wide ? "wide" : ""}`}>
      <div className="dashboard">
        <nav className="rail" aria-label={t("dash.modules")}>
          <button className="brand-mark" type="button" onClick={onHome} title={t("dash.home")} aria-label={t("dash.home")}>AQ</button>
          {MODULES.map(({ key, labelKey, Icon }) => (
            <button
              key={key}
              className={`rail-link ${activeModule === key ? "active" : ""}`}
              onClick={() => setActiveModule(key)}
              aria-current={activeModule === key ? "page" : undefined}
              type="button"
            >
              <Icon />
              <span>{t(labelKey)}</span>
            </button>
          ))}
          <div className="rail-status" title={error ? t("dash.unavailable") : loading ? t("dash.loadingShort") : t("dash.crawlLoaded")}>
            <span className={`online-dot ${loading || error ? "muted" : ""}`} />
          </div>
          {user && (
            <div className="rail-user">
              <span className="avatar" title={user.guest ? t("guest") : `${user.name} · ${user.email}`}>
                {(guestName || "K").trim().charAt(0).toUpperCase()}
              </span>
              <button type="button" className="rail-logout" onClick={onLogout} aria-label={t("dash.logout")} title={t("dash.logout")}>
                <IconLogout size={18} />
              </button>
            </div>
          )}
        </nav>

        <div className="main">
          <header className="header">
            <div>
              <div className="eyebrow">HANOI · OPENAQ CRAWL</div>
              <h1>{t(current.titleKey)}</h1>
              <p>{t(current.subtitleKey)}</p>
            </div>
            <div className="header-tools">
              <LanguageSwitch />
              <div className="update-chip">
                <span className={`online-dot ${loading || error ? "muted" : ""}`} />
                <div>
                  <span>{statusText}</span>
                  <strong>
                    {lastUpdate
                      ? lastUpdate.toLocaleString(locale, {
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
                    {t("dash.heatmap")}
                  </button>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={showLive}
                    className={`live-toggle ${showLive ? "on" : ""}`}
                    onClick={() => setShowLive((v) => !v)}
                  >
                    <span className="switch"><i /></span>
                    {t("dash.liveData")}
                  </button>
                </>
              )}
            </div>
          </header>

          {error && !isMap && <div className="banner">{errorText}</div>}

          {isMap ? (
            <div className="stage">
              <Suspense fallback={<div className="map-loading">{t("dash.mapLoading")}</div>}>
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
                  <span key={band.className}><i style={{ background: band.color }} />{t(`bands.${band.className}`)}<small>{band.range}</small></span>
                ))}
              </div>

              <aside className={`drawer ${showLive ? "open" : ""} ${viewAll ? "expanded" : ""}`} aria-hidden={!showLive}>
                <div className="drawer-heading">
                  <div>
                    <div className="eyebrow">LIVE DATA</div>
                    <h2>{viewAll ? t("dash.allAreas") : selectedStation.name}</h2>
                  </div>
                  <button className="icon-button" onClick={() => setShowLive(false)} aria-label={t("dash.hideLive")} type="button">
                    <IconClose size={16} />
                  </button>
                </div>

                <div className="drawer-body">
                  {viewAll ? (
                    <>
                      <div className="drawer-summary">
                        <div><span>{t("dash.stationsWith")}</span><strong>{city.count}<small> / {stationTotal}</small></strong></div>
                        <div><span>{t("dash.avgPm25")}</span><strong>{formatValue(city.avg25)}<small> µg/m³</small></strong></div>
                      </div>
                      <div className="drawer-station-list">
                        {stationValues.map((station) => {
                          const status = statusFor(station.pm25, t);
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
                        <span className="eyebrow">{t("dash.currentPm25")}</span>
                        <div className="large-value">{loading && currentPM25 == null ? "…" : formatValue(currentPM25)}<span>µg/m³</span></div>
                        <span className={`pill ${statusFor(currentPM25, t).className}`}><i />{statusFor(currentPM25, t).label}</span>
                        {selectedStation.pm25Source && (
                          <span className="eyebrow">{t(`stations.sources.${selectedStation.pm25Source}`)}</span>
                        )}
                      </div>

                      <div className="metric-pair">
                        <div className="metric-tile"><span>PM10</span><strong>{formatValue(selectedStation.pm10)}<small> µg/m³</small></strong></div>
                        <div className="metric-tile"><span>{t("dash.nextHour")}</span><strong>{formatValue(nextHourPM25)}<small> µg/m³</small></strong></div>
                      </div>

                      <div className="forecast-card">
                        <span className="eyebrow">{t("dash.forecastHour")}</span>
                        <div className="forecast-line">
                          <strong>{formatValue(nextHourPM25)}</strong>
                          <span className={change != null && change > 0 ? "up" : "down"}>
                            {change == null ? "--" : `${change > 0 ? "+" : ""}${change.toFixed(1)}`}
                            {changePercent != null ? ` (${changePercent > 0 ? "+" : ""}${changePercent.toFixed(1)}%)` : ""}
                          </span>
                        </div>
                        <p>
                          {t("dash.forecastNote", { model: modelLabel })}{dataAsOf ? t("dash.dataLocked", { date: dataAsOf.toLocaleDateString(locale) }) : ""}
                        </p>
                      </div>

                      <div className="drawer-chart">
                        <div className="drawer-chart-head">
                          <h3>{t("dash.trend")}</h3>
                          <div className="segmented small" role="group" aria-label={t("dash.range")}>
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
                              <Line type="monotone" dataKey="hist" name={t("dash.measured")} stroke="#2f6f5e" strokeWidth={2} dot={false} connectNulls />
                              <Line type="monotone" dataKey="fc" name={t("dash.forecastLine")} stroke="#e8833a" strokeWidth={2} strokeDasharray="4 3" dot={false} connectNulls />
                            </LineChart>
                          </ResponsiveContainer>
                        </div>
                      </div>
                    </>
                  )}
                  {error && <div className="api-error">{errorText}</div>}
                </div>

                <button className="view-all-button" type="button" onClick={() => setViewAll((v) => !v)}>
                  {viewAll ? t("dash.backStation") : t("dash.viewAll", { n: stationTotal })} <IconArrowRight size={16} />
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
              {activeModule === "Forecast" && (
                <Forecast
                  {...stationProps}
                  city={city}
                  cityAvg={cityAvg}
                  models={models}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                  modelLabel={modelLabel}
                />
              )}
              {activeModule === "Models" && (
                <Models models={models} selectedModelId={selectedModelId} onSelectModel={setSelectedModelId} />
              )}
              {activeModule === "Historical Data" && (
                <Historical
                  {...stationProps}
                  cityAvg={cityAvg}
                  models={models}
                  selectedModelId={selectedModelId}
                  onSelectModel={setSelectedModelId}
                  modelLabel={modelLabel}
                />
              )}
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
        modelLabel={modelLabel}
        onNavigate={setActiveModule}
        onSelectStation={setSelectedStationId}
      />
    </div>
  );
}

export default Dashboard;
