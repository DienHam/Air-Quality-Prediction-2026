// The user's position, used only in the browser to find the nearest monitoring area.
// Coordinates never leave the page: the chatbot receives the area name and a rounded distance.

import { useCallback, useEffect, useMemo, useState } from "react";

// The service covers Hanoi only. A rectangle around the city's boundary (it also takes in thin
// strips of neighbouring provinces) decides whether the user is "in Hanoi".
export const HANOI_BOUNDS = { south: 20.53, north: 21.39, west: 105.28, east: 106.03 };
// Inside Hanoi but further than this from every station: still answered, with a caveat.
export const FAR_FROM_STATION_KM = 15;

export const isInHanoi = ({ lat, lng }) =>
  lat >= HANOI_BOUNDS.south && lat <= HANOI_BOUNDS.north && lng >= HANOI_BOUNDS.west && lng <= HANOI_BOUNDS.east;
const PREF_KEY = "aq.location";

const readPref = () => {
  try {
    return localStorage.getItem(PREF_KEY);
  } catch {
    return null;
  }
};

const savePref = (value) => {
  try {
    localStorage.setItem(PREF_KEY, value);
  } catch {
    // storage blocked: the choice just isn't remembered
  }
};

/** Great-circle distance in km (haversine). */
export function distanceKm(a, b) {
  const rad = Math.PI / 180;
  const dLat = (b.lat - a.lat) * rad;
  const dLng = (b.lng - a.lng) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * rad) * Math.cos(b.lat * rad) * Math.sin(dLng / 2) ** 2;
  return 2 * 6371 * Math.asin(Math.sqrt(h));
}

export function nearestStation(coords, stations) {
  let best = null;
  for (const station of stations) {
    const km = distanceKm(coords, station);
    if (!best || km < best.km) best = { station, km };
  }
  return best;
}

/**
 * status: idle | locating | ready | denied | unavailable | error
 * Asks for permission only when `request()` is called, except when the browser has already granted it.
 */
export function useUserLocation(stations) {
  const [state, setState] = useState({ status: "idle", coords: null });

  const request = useCallback(() => {
    if (!("geolocation" in navigator) || !window.isSecureContext) {
      setState({ status: "unavailable", coords: null });
      return;
    }
    setState((s) => ({ ...s, status: "locating" }));
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        savePref("on");
        setState({
          status: "ready",
          coords: { lat: pos.coords.latitude, lng: pos.coords.longitude, accuracy: pos.coords.accuracy }
        });
      },
      (err) => setState({ status: err.code === err.PERMISSION_DENIED ? "denied" : "error", coords: null }),
      { enableHighAccuracy: false, timeout: 10000, maximumAge: 10 * 60 * 1000 }
    );
  }, []);

  const disable = useCallback(() => {
    savePref("off");
    setState({ status: "idle", coords: null });
  }, []);

  // Locate silently on load only if permission was granted before and the user has not switched it off.
  useEffect(() => {
    if (readPref() === "off" || !navigator.permissions?.query) return;
    navigator.permissions
      .query({ name: "geolocation" })
      .then((p) => {
        if (p.state === "granted") request();
      })
      .catch(() => {});
  }, [request]);

  const nearest = useMemo(
    () => (state.coords ? nearestStation(state.coords, stations) : null),
    [state.coords, stations]
  );

  const inHanoi = Boolean(state.coords && isInHanoi(state.coords));
  return {
    ...state,
    nearest: inHanoi ? nearest : null,
    inHanoi,
    outside: state.status === "ready" && !inHanoi,
    farFromStation: Boolean(inHanoi && nearest && nearest.km > FAR_FROM_STATION_KM),
    request,
    disable
  };
}
