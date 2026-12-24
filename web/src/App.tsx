import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import maplibregl, { GeoJSONSource, Map } from "maplibre-gl";

type Mode = "pedestrian" | "cyclist" | "car" | "two_wheeler";
type Preset = "balanced" | "coolest";

interface RouteStats {
  distance_m: number;
  duration_s: number;
  shaded_pct: number;
  tree_shade_pct?: number;
  building_shade_pct?: number;
  sun_minutes: number;
  avg_heat: number;
  avg_traffic: number;
  geometry: GeoJSON.LineString;
}

interface CorridorResponse {
  mode: Mode;
  preset: Preset;
  departure_time: string;
  trip_straight_km: number;
  corridor_bbox: [number, number, number, number];
  corridor_edges: number;
  osm_from_cache: boolean;
  building_source?: string;
  solar_elevation_deg: number;
  clear_sky_factor: number;
  heat_factor: number;
  weather: {
    source: string;
    air_temp_c: number;
    apparent_temp_c?: number;
    humidity_pct?: number;
    wind_speed_mps?: number;
  };
  same_route: boolean;
  detour_cap_triggered: boolean;
  explanation?: {
    sun_minutes_saved: number;
    shade_gain_pct: number;
    extra_minutes: number;
    reason: string;
    building_source: string;
    data_sources: string[];
  };
  fastest: RouteStats;
  comfortable: RouteStats;
  shade_geojson: GeoJSON.FeatureCollection;
  heat_geojson: GeoJSON.FeatureCollection;
}

interface GeocodeItem {
  title: string;
  subtitle: string;
  category?: string | null;
  label: string;
  lon: number;
  lat: number;
}

const API_URL = import.meta.env.VITE_API_URL || "http://localhost:8000";
const MAX_TRIP_KM = 8.0;
const INITIAL_ORIGIN: [number, number] = [72.5635, 23.0146];
const INITIAL_DEST: [number, number] = [72.5611, 23.0264];
const MODES: { id: Mode; label: string }[] = [
  { id: "pedestrian", label: "Pedestrian" },
  { id: "cyclist", label: "Cyclist" },
  { id: "car", label: "Car" },
  { id: "two_wheeler", label: "2-Wheeler" },
];
const EMPTY_FC: GeoJSON.FeatureCollection = { type: "FeatureCollection", features: [] };

function localNowDateStr(): string {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}

function localNowTimeStr(): string {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

function haversineKm(a: [number, number], b: [number, number]): number {
  const r = 6371.0;
  const p1 = (a[1] * Math.PI) / 180;
  const p2 = (b[1] * Math.PI) / 180;
  const dp = ((b[1] - a[1]) * Math.PI) / 180;
  const dl = ((b[0] - a[0]) * Math.PI) / 180;
  const h = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
  return 2 * r * Math.asin(Math.sqrt(h));
}

function fmtTime(sec: number): string {
  const m = Math.round(sec / 60);
  return m < 1 ? "<1 min" : `${m} min`;
}

function fmtEvaluatedTime(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}

function ModeIcon({ mode }: { mode: Mode }) {
  if (mode === "pedestrian") {
    return (
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="13" cy="4" r="2" />
        <path d="M13 7l-3 6 4 3 1 5" />
        <path d="M10 13l-3 8" />
        <path d="M9 9l4-2 4 3" />
      </svg>
    );
  }
  if (mode === "cyclist") {
    return (
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="5.5" cy="17.5" r="3.5" />
        <circle cx="18.5" cy="17.5" r="3.5" />
        <path d="M15 6a1 1 0 1 0 0-2 1 1 0 0 0 0 2zm-3 11.5V14l-3-3 4-3 2 3h2" />
      </svg>
    );
  }
  if (mode === "car") {
    return (
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <path d="M5 11l2-5h10l2 5" />
        <path d="M3 17v-4a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v4" />
        <circle cx="7" cy="17" r="2" />
        <circle cx="17" cy="17" r="2" />
      </svg>
    );
  }
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <circle cx="6" cy="17" r="3" />
      <circle cx="18" cy="17" r="3" />
      <path d="M9 17h4l3-7h-3l-2 4H8" />
      <path d="M15 7h3" />
    </svg>
  );
}

const SearchSvg = () => (
  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
    <circle cx="11" cy="11" r="8" />
    <path d="m21 21-4.3-4.3" />
  </svg>
);

const PinSvg = ({ color }: { color: string }) => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill={color} stroke="#ffffff" strokeWidth="1.5">
    <path d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5A2.5 2.5 0 1 1 12 6.5a2.5 2.5 0 0 1 0 5z" />
  </svg>
);

export default function App() {
  const mapEl = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<Map | null>(null);
  const lastRunKeyRef = useRef<string | null>(null);
  const skipSuggestRef = useRef<{ origin: boolean; dest: boolean }>({ origin: true, dest: true });
  const originFieldRef = useRef<HTMLFormElement | null>(null);
  const destFieldRef = useRef<HTMLFormElement | null>(null);

  const [mode, setMode] = useState<Mode>("pedestrian");
  const [preset, setPreset] = useState<Preset>("balanced");
  const [scheduleMode, setScheduleMode] = useState<"now" | "schedule">("now");
  const [schedDate, setSchedDate] = useState<string>(() => localNowDateStr());
  const [schedTime, setSchedTime] = useState<string>(() => localNowTimeStr());
  const [showShade, setShowShade] = useState<boolean>(false);
  const [showHeat, setShowHeat] = useState<boolean>(false);

  const [origin, setOrigin] = useState<[number, number]>(INITIAL_ORIGIN);
  const [dest, setDest] = useState<[number, number]>(INITIAL_DEST);
  const [originQuery, setOriginQuery] = useState<string>("Paldi, Ahmedabad");
  const [destQuery, setDestQuery] = useState<string>("Law Garden, Gulbai Tekra");
  const [originHits, setOriginHits] = useState<GeocodeItem[]>([]);
  const [destHits, setDestHits] = useState<GeocodeItem[]>([]);

  const [loading, setLoading] = useState<boolean>(false);
  const [progress, setProgress] = useState<{ step: number; total: number; message: string } | null>(null);
  const [routeData, setRouteData] = useState<CorridorResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mapReady, setMapReady] = useState<boolean>(false);

  const straightKm = useMemo(() => haversineKm(origin, dest), [origin, dest]);
  const overLimit = straightKm > MAX_TRIP_KM;
  const pairKey = `${origin[0]},${origin[1]}->${dest[0]},${dest[1]}`;

  useEffect(() => {
    if (!mapEl.current || mapRef.current) return;
    const map = new maplibregl.Map({
      container: mapEl.current,
      // Clean OSM-derived OpenFreeMap Positron vector style (no noisy clinic/POI clutter).
      style: "https://tiles.openfreemap.org/styles/positron",
      center: [72.562, 23.02],
      zoom: 14,
    });
    map.addControl(new maplibregl.NavigationControl(), "top-right");

    map.on("load", () => {
      map.addSource("pilot-bounds", { type: "geojson", data: EMPTY_FC });
      map.addLayer({
        id: "pilot-bounds-line",
        type: "line",
        source: "pilot-bounds",
        paint: { "line-color": "#64748b", "line-width": 1.5, "line-dasharray": [4, 3], "line-opacity": 0.7 },
      });

      map.addSource("heat", { type: "geojson", data: EMPTY_FC });
      map.addLayer({
        id: "heat-fill",
        type: "fill",
        source: "heat",
        layout: { visibility: "none" },
        paint: {
          "fill-color": ["interpolate", ["linear"], ["get", "heat_score"], 0.2, "#38bdf8", 0.55, "#facc15", 0.9, "#ef4444"],
          "fill-opacity": 0.22,
        },
      });

      map.addSource("shade", { type: "geojson", data: EMPTY_FC });
      map.addLayer({
        id: "shade-lines",
        type: "line",
        source: "shade",
        layout: { visibility: "none" },
        paint: {
          "line-width": 3,
          "line-opacity": 0.65,
          "line-color": ["interpolate", ["linear"], ["get", "sun_exposure"], 0, "#059669", 50, "#f59e0b", 100, "#dc2626"],
        },
      });

      map.addSource("fastest", { type: "geojson", data: EMPTY_FC });
      map.addLayer({
        id: "fastest-line",
        type: "line",
        source: "fastest",
        layout: { "line-cap": "round", "line-join": "round" },
        paint: { "line-color": "#2563eb", "line-width": 6, "line-dasharray": [2, 1.5] },
      });

      map.addSource("comfortable", { type: "geojson", data: EMPTY_FC });
      map.addLayer({
        id: "comfortable-line",
        type: "line",
        source: "comfortable",
        layout: { "line-cap": "round", "line-join": "round" },
        paint: { "line-color": "#059669", "line-width": 7, "line-opacity": 0.9 },
      });

      map.addSource("pins", { type: "geojson", data: EMPTY_FC });
      map.addLayer({
        id: "pins-circle",
        type: "circle",
        source: "pins",
        paint: {
          "circle-radius": 8,
          "circle-stroke-width": 2,
          "circle-stroke-color": "#ffffff",
          "circle-color": ["match", ["get", "kind"], "origin", "#0f766e", "#b91c1c"],
        },
      });

      setMapReady(true);
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const onDocDown = (ev: MouseEvent) => {
      const target = ev.target as Node;
      if (originFieldRef.current && !originFieldRef.current.contains(target)) setOriginHits([]);
      if (destFieldRef.current && !destFieldRef.current.contains(target)) setDestHits([]);
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        setOriginHits([]);
        setDestHits([]);
      }
    };
    document.addEventListener("mousedown", onDocDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onDocDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, []);

  useEffect(() => {
    if (!mapReady) return;
    (mapRef.current?.getSource("pins") as GeoJSONSource | undefined)?.setData({
      type: "FeatureCollection",
      features: [
        { type: "Feature", properties: { kind: "origin" }, geometry: { type: "Point", coordinates: origin } },
        { type: "Feature", properties: { kind: "dest" }, geometry: { type: "Point", coordinates: dest } },
      ],
    });
  }, [mapReady, origin, dest]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapReady) return;
    map.setLayoutProperty("shade-lines", "visibility", showShade ? "visible" : "none");
    map.setLayoutProperty("heat-fill", "visibility", showHeat ? "visible" : "none");
  }, [mapReady, showShade, showHeat]);

  useEffect(() => {
    if (!mapReady || lastRunKeyRef.current !== pairKey || loading || overLimit) return;
    const t = window.setTimeout(() => {
      void runCorridorRoute();
    }, 250);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, preset, scheduleMode, schedDate, schedTime]);

  // Debounced live related-place suggestions via Photon when typing >= 3 characters
  useEffect(() => {
    if (skipSuggestRef.current.origin) {
      skipSuggestRef.current.origin = false;
      return;
    }
    const q = originQuery.trim();
    if (q.length < 3 || /^-?\d+\.\d+\s*,\s*-?\d+\.\d+$/.test(q)) {
      setOriginHits([]);
      return;
    }
    const timer = window.setTimeout(() => void fetchPlaces("origin", q, true), 380);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [originQuery]);

  useEffect(() => {
    if (skipSuggestRef.current.dest) {
      skipSuggestRef.current.dest = false;
      return;
    }
    const q = destQuery.trim();
    if (q.length < 3 || /^-?\d+\.\d+\s*,\s*-?\d+\.\d+$/.test(q)) {
      setDestHits([]);
      return;
    }
    const timer = window.setTimeout(() => void fetchPlaces("dest", q, true), 380);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [destQuery]);

  async function fetchPlaces(target: "origin" | "dest", query: string, suggest: boolean) {
    const center = mapRef.current?.getCenter();
    const qs = new URLSearchParams({ q: query, suggest: String(suggest) });
    if (center) {
      qs.set("near_lon", String(center.lng.toFixed(4)));
      qs.set("near_lat", String(center.lat.toFixed(4)));
    }
    try {
      const r = await fetch(`${API_URL}/geocode?${qs.toString()}`);
      const body = await r.json();
      if (!r.ok) {
        if (!suggest) setError(body.detail || `Search error (${r.status})`);
        return;
      }
      const hits: GeocodeItem[] = body.results || [];
      if (target === "origin") {
        setOriginHits(hits);
        setDestHits([]);
      } else {
        setDestHits(hits);
        setOriginHits([]);
      }
      if (!suggest && hits.length === 1) selectPlace(target, hits[0]);
    } catch (err) {
      if (!suggest) setError(err instanceof Error ? err.message : "Search failed");
    }
  }

  function searchPlace(target: "origin" | "dest", e: FormEvent) {
    e.preventDefault();
    const q = (target === "origin" ? originQuery : destQuery).trim();
    if (q.length < 2) return;
    setError(null);
    if (target === "origin") setDestHits([]);
    else setOriginHits([]);
    void fetchPlaces(target, q, false);
  }

  function selectPlace(target: "origin" | "dest", item: GeocodeItem) {
    const pt: [number, number] = [item.lon, item.lat];
    setError(null);
    if (target === "origin") {
      skipSuggestRef.current.origin = true;
      setOrigin(pt);
      setOriginQuery(item.subtitle ? `${item.title}, ${item.subtitle.split(",")[0]}` : item.title);
      setOriginHits([]);
    } else {
      skipSuggestRef.current.dest = true;
      setDest(pt);
      setDestQuery(item.subtitle ? `${item.title}, ${item.subtitle.split(",")[0]}` : item.title);
      setDestHits([]);
    }
    mapRef.current?.flyTo({ center: pt, zoom: Math.max(mapRef.current.getZoom(), 14), duration: 400 });
  }

  async function runCorridorRoute() {
    if (overLimit) {
      setError(`Distance is ${straightKm.toFixed(1)} km — max supported corridor is ${MAX_TRIP_KM} km.`);
      return;
    }
    setLoading(true);
    setError(null);
    setOriginHits([]);
    setDestHits([]);
    setProgress({ step: 1, total: 5, message: "Starting corridor pipeline..." });
    lastRunKeyRef.current = pairKey;

    const dep = scheduleMode === "schedule" && schedDate && schedTime ? `${schedDate}T${schedTime}:00` : null;
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || "Asia/Kolkata";

    try {
      const resp = await fetch(`${API_URL}/corridor/route/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ origin, dest, mode, preset, departure_time: dep, timezone: tz }),
      });
      if (!resp.ok || !resp.body) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail || `Route error (${resp.status})`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const line of lines) {
          if (!line.trim()) continue;
          const ev = JSON.parse(line);
          if (ev.type === "progress") {
            setProgress({ step: ev.step, total: ev.total, message: ev.message });
          } else if (ev.type === "error") {
            throw new Error(ev.detail || "Corridor routing failed");
          } else if (ev.type === "result") {
            const data = ev.data as CorridorResponse;
            setRouteData(data);
            const map = mapRef.current;
            if (map) {
              const [x0, y0, x1, y1] = data.corridor_bbox;
              (map.getSource("pilot-bounds") as GeoJSONSource | undefined)?.setData({
                type: "Feature",
                properties: {},
                geometry: { type: "Polygon", coordinates: [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]] },
              });
              (map.getSource("shade") as GeoJSONSource | undefined)?.setData(data.shade_geojson);
              (map.getSource("heat") as GeoJSONSource | undefined)?.setData(data.heat_geojson);
              (map.getSource("fastest") as GeoJSONSource | undefined)?.setData({
                type: "Feature",
                properties: {},
                geometry: data.fastest.geometry,
              });
              (map.getSource("comfortable") as GeoJSONSource | undefined)?.setData({
                type: "Feature",
                properties: {},
                geometry: data.comfortable.geometry,
              });
              map.fitBounds([[x0, y0], [x1, y1]], { padding: 32, duration: 450 });
            }
          }
        }
      }
    } catch (err) {
      setRouteData(null);
      (mapRef.current?.getSource("fastest") as GeoJSONSource | undefined)?.setData(EMPTY_FC);
      (mapRef.current?.getSource("comfortable") as GeoJSONSource | undefined)?.setData(EMPTY_FC);
      setError(err instanceof Error ? err.message : "Corridor routing failed");
    } finally {
      setLoading(false);
      setProgress(null);
    }
  }

  return (
    <div className="layout">
      <aside className="panel">
        <div className="brand-header">
          <div className="brand-left">
            <svg width="30" height="30" viewBox="0 0 28 28" fill="none">
              <path d="M5 22l4.5-9.5L14 19l4.5-3.5L23 22H5z" stroke="#0f766e" strokeWidth="1.8" strokeLinejoin="round" />
              <path d="M14 3a4.5 4.5 0 0 0-4.5 4.5C9.5 10.8 14 15 14 15s4.5-4.2 4.5-7.5A4.5 4.5 0 0 0 14 3z" stroke="#0f766e" strokeWidth="1.8" fill="#ecfdf5" />
              <circle cx="14" cy="7.5" r="1.5" fill="#0f766e" />
            </svg>
            <div>
              <h1 className="brand-title">ShadeRoute Pilot</h1>
              <p className="brand-sub">Find the coolest, most comfortable route</p>
            </div>
          </div>
          <svg width="56" height="36" viewBox="0 0 64 42" fill="none" opacity="0.85">
            <rect x="34" y="10" width="9" height="28" rx="1" fill="#e2e8f0" />
            <rect x="46" y="4" width="11" height="34" rx="1" fill="#cbd5e1" />
            <circle cx="20" cy="18" r="10" fill="#15803d" opacity="0.85" />
            <circle cx="25" cy="14" r="7" fill="#22c55e" opacity="0.75" />
            <rect x="19" y="25" width="3" height="13" fill="#475569" />
            <path d="M4 38Q32 32 60 38" stroke="#86efac" strokeWidth="2" />
          </svg>
        </div>

        <form ref={originFieldRef} className="field" onSubmit={(e) => searchPlace("origin", e)}>
          <div className="field-label">
            <PinSvg color="#0f766e" />
            <span>Start (A)</span>
            <span className="coord-hint">({origin[1].toFixed(4)}, {origin[0].toFixed(4)})</span>
          </div>
          <div className="input-pill">
            <input
              value={originQuery}
              onFocus={() => setDestHits([])}
              onChange={(e) => {
                setDestHits([]);
                setOriginQuery(e.target.value);
              }}
              placeholder="Search start (e.g. DMart, cafe, Paldi)"
            />
            <button type="submit" className="search-icon-btn" title="Search start place">
              <SearchSvg />
            </button>
          </div>
          {originHits.length > 0 && (
            <div className="suggestions-menu">
              {originHits.map((hit, idx) => (
                <button type="button" key={idx} className="suggestion-item" onClick={() => selectPlace("origin", hit)}>
                  <div className="suggestion-head">
                    <span className="suggestion-title">{hit.title}</span>
                    {hit.category && <span className="suggestion-cat">{hit.category}</span>}
                  </div>
                  {hit.subtitle && <span className="suggestion-sub">{hit.subtitle}</span>}
                </button>
              ))}
            </div>
          )}
        </form>

        <form ref={destFieldRef} className="field" onSubmit={(e) => searchPlace("dest", e)}>
          <div className="field-label">
            <PinSvg color="#b91c1c" />
            <span>Destination (B)</span>
            <span className="coord-hint">({dest[1].toFixed(4)}, {dest[0].toFixed(4)})</span>
          </div>
          <div className="input-pill">
            <input
              value={destQuery}
              onFocus={() => setOriginHits([])}
              onChange={(e) => {
                setOriginHits([]);
                setDestQuery(e.target.value);
              }}
              placeholder="Search destination (e.g. Law Garden, pharmacy)"
            />
            <button type="submit" className="search-icon-btn" title="Search destination">
              <SearchSvg />
            </button>
          </div>
          {destHits.length > 0 && (
            <div className="suggestions-menu">
              {destHits.map((hit, idx) => (
                <button type="button" key={idx} className="suggestion-item" onClick={() => selectPlace("dest", hit)}>
                  <div className="suggestion-head">
                    <span className="suggestion-title">{hit.title}</span>
                    {hit.category && <span className="suggestion-cat">{hit.category}</span>}
                  </div>
                  {hit.subtitle && <span className="suggestion-sub">{hit.subtitle}</span>}
                </button>
              ))}
            </div>
          )}
        </form>

        <div className="field">
          <div className="field-label">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#0f766e" strokeWidth="2.2">
              <path d="M5 11l2-5h10l2 5" />
              <path d="M3 17v-4a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2v4" />
              <circle cx="7" cy="17" r="2" />
              <circle cx="17" cy="17" r="2" />
            </svg>
            <span>Travel mode</span>
          </div>
          <div className="chip-grid">
            {MODES.map((item) => (
              <button
                type="button"
                key={item.id}
                className={`pill-chip ${mode === item.id ? "active" : ""}`}
                onClick={() => setMode(item.id)}
              >
                <ModeIcon mode={item.id} />
                <span>{item.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <div className="field-label">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#0f766e" strokeWidth="2">
              <circle cx="12" cy="12" r="9" />
              <path d="M12 7v5l3 2" />
            </svg>
            <span>Departure</span>
          </div>
          <div className="chip-grid">
            <button
              type="button"
              className={`pill-chip ${scheduleMode === "now" ? "active" : ""}`}
              onClick={() => setScheduleMode("now")}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <circle cx="12" cy="12" r="9" />
                <path d="M12 7v5l3 2" />
              </svg>
              <span>Leave now</span>
            </button>
            <button
              type="button"
              className={`pill-chip ${scheduleMode === "schedule" ? "active" : ""}`}
              onClick={() => {
                setSchedDate(localNowDateStr());
                setSchedTime(localNowTimeStr());
                setScheduleMode("schedule");
              }}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <rect x="3" y="4" width="18" height="17" rx="2" />
                <path d="M16 2v4M8 2v4M3 10h18" />
              </svg>
              <span>Schedule</span>
            </button>
          </div>
        </div>

        {scheduleMode === "schedule" && (
          <div className="row">
            <label className="field">
              <span>Date</span>
              <div className="select-pill">
                <input type="date" value={schedDate} onChange={(e) => setSchedDate(e.target.value)} />
              </div>
            </label>
            <label className="field">
              <span>Time</span>
              <div className="select-pill">
                <input type="time" value={schedTime} onChange={(e) => setSchedTime(e.target.value)} />
              </div>
            </label>
          </div>
        )}

        <div className="options-bar">
          <select className="preset-select" value={preset} onChange={(e) => setPreset(e.target.value as Preset)}>
            <option value="balanced">Balanced comfort</option>
            <option value="coolest">Coolest shade</option>
          </select>
          <div className="toggles">
            <label>
              <input type="checkbox" checked={showShade} onChange={(e) => setShowShade(e.target.checked)} />
              Shade
            </label>
            <label>
              <input type="checkbox" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} />
              Heat grid
            </label>
          </div>
        </div>

        <button type="button" className="primary-cta" disabled={loading || overLimit} onClick={runCorridorRoute}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
            <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z" />
          </svg>
          <span>{loading ? "Processing corridor..." : "Find Route"}</span>
          <span className="cta-badge">{straightKm.toFixed(1)} / {MAX_TRIP_KM} km</span>
        </button>

        {overLimit && (
          <div className="error">
            Straight-line distance is {straightKm.toFixed(1)} km. Keep A and B within {MAX_TRIP_KM} km.
          </div>
        )}

        {progress && (
          <div className="progress-box">
            <div><strong>Step {progress.step}/{progress.total}:</strong> {progress.message}</div>
            <div className="progress-bar">
              <div className="progress-fill" style={{ width: `${(progress.step / progress.total) * 100}%` }} />
            </div>
          </div>
        )}

        {error && (
          <div className="error">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
              <circle cx="12" cy="12" r="10" />
              <path d="M12 8v4m0 4h.01" />
            </svg>
            <span>{error}</span>
          </div>
        )}

        {routeData && (
          <>
            <div className="banner">
              <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#0f766e" strokeWidth="2">
                <path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z" />
              </svg>
              <span>
                {fmtEvaluatedTime(routeData.departure_time)} · {routeData.weather.air_temp_c.toFixed(1)} °C
                {routeData.weather.apparent_temp_c !== undefined ? ` (feels ${routeData.weather.apparent_temp_c.toFixed(1)} °C)` : ""}
                {routeData.weather.humidity_pct !== undefined ? ` · ${routeData.weather.humidity_pct}% RH` : ""}
                {routeData.weather.wind_speed_mps !== undefined ? ` · ${routeData.weather.wind_speed_mps} m/s` : ""}
                {` · sun ${routeData.solar_elevation_deg}° · sky ${Math.round(routeData.clear_sky_factor * 100)}%`}
              </span>
            </div>

            {routeData.explanation && (
              <div className="banner">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="#0f766e">
                  <path d="M12 2a10 10 0 1 0 0 20 10 10 0 0 0 0-20zm-1 14-4-4 1.4-1.4L11 13.2l5.6-5.6L18 9l-7 7z" />
                </svg>
                <span>{routeData.explanation.reason}</span>
              </div>
            )}

            <div className="card fast">
              <div className="card-title">
                <span className="card-title-left">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="#2563eb">
                    <path d="M13 2L3 14h8l-1 8 10-12h-8l1-8z" />
                  </svg>
                  Fastest
                </span>
                <span>{fmtTime(routeData.fastest.duration_s)} · {Math.round(routeData.fastest.distance_m)} m</span>
              </div>
              <div className="stats">
                <div><span>Shaded</span><strong>{routeData.fastest.shaded_pct}%</strong></div>
                <div><span>Sun dose</span><strong>{routeData.fastest.sun_minutes} min</strong></div>
                <div><span>Heat / Traffic</span><strong>{routeData.fastest.avg_heat} / {routeData.fastest.avg_traffic}</strong></div>
              </div>
              <div className="shade-split">
                <div className="shade-split-labels">
                  <span>Trees {routeData.fastest.tree_shade_pct ?? 0}%</span>
                  <span>Buildings {routeData.fastest.building_shade_pct ?? 0}%</span>
                </div>
                <div className="split-bar">
                  <div className="split-tree" style={{ width: `${Math.min(100, routeData.fastest.tree_shade_pct ?? 0)}%` }} />
                  <div className="split-bldg" style={{ width: `${Math.min(100, routeData.fastest.building_shade_pct ?? 0)}%` }} />
                </div>
              </div>
            </div>

            <div className="card comf">
              <div className="card-title">
                <span className="card-title-left">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="#059669">
                    <path d="M17 8C8 10 5.9 16.17 3.82 21.34l1.89.66.95-2.3c.48.17.98.3 1.34.3C19 20 22 3 22 3c-1 2-8 2.25-13 3.25S2 11.5 2 13.5s1.75 3.75 1.75 3.75" />
                  </svg>
                  Most Comfortable
                </span>
                <span>{fmtTime(routeData.comfortable.duration_s)} · {Math.round(routeData.comfortable.distance_m)} m</span>
              </div>
              <div className="stats">
                <div><span>Shaded</span><strong>{routeData.comfortable.shaded_pct}%</strong></div>
                <div><span>Sun dose</span><strong>{routeData.comfortable.sun_minutes} min</strong></div>
                <div><span>Heat / Traffic</span><strong>{routeData.comfortable.avg_heat} / {routeData.comfortable.avg_traffic}</strong></div>
              </div>
              <div className="shade-split">
                <div className="shade-split-labels">
                  <span>Trees {routeData.comfortable.tree_shade_pct ?? 0}%</span>
                  <span>Buildings {routeData.comfortable.building_shade_pct ?? 0}%</span>
                </div>
                <div className="split-bar">
                  <div className="split-tree" style={{ width: `${Math.min(100, routeData.comfortable.tree_shade_pct ?? 0)}%` }} />
                  <div className="split-bldg" style={{ width: `${Math.min(100, routeData.comfortable.building_shade_pct ?? 0)}%` }} />
                </div>
              </div>
            </div>

            {routeData.explanation?.data_sources && (
              <div className="sources-note">
                Sources ({routeData.corridor_edges} edges): {routeData.explanation.data_sources.join(" · ")}
              </div>
            )}
          </>
        )}
      </aside>

      <main className="map-wrap">
        <div ref={mapEl} style={{ width: "100%", height: "100%" }} />
        <div className="legend">
          <span><i className="dot" style={{ background: "#059669" }} />Shaded / Comfortable</span>
          <span><i className="dot" style={{ background: "#f59e0b" }} />Partial</span>
          <span><i className="dot" style={{ background: "#dc2626" }} />Full sun</span>
          <span><i className="dot" style={{ background: "#2563eb" }} />Fastest</span>
        </div>
      </main>
    </div>
  );
}
