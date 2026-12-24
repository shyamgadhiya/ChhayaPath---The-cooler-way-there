"""FastAPI service: on-demand A->B corridor routing, Nominatim geocode, and optional Postgres endpoints."""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from zoneinfo import ZoneInfo

import httpx
import psycopg
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Allow importing shared pipeline modules when running either locally or inside Docker.
_PIPELINE_DIR = str(Path(__file__).resolve().parent.parent / "pipeline")
if _PIPELINE_DIR not in sys.path:
    sys.path.insert(0, _PIPELINE_DIR)

from corridor import _load_osm_index, haversine_m, run_corridor_pipeline
from poi_index import _tile_is_fresh, category_info, ensure_poi_tile_async, search_pois
from routing import (
    MODE_CONFIGS,
    Mode,
    Preset,
    apply_detour_cap,
    build_edges_sql,
    compute_apparent_temp_c,
    compute_clear_sky,
    compute_heat_factor,
    month_to_group,
    preset_weights,
    slot_idx_from_time,
    summarize_route,
)
from solar import sun_position_at

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/route_planner")
PILOT_TZ_NAME = os.getenv("PILOT_TIMEZONE", "Asia/Kolkata")
PILOT_TZ = ZoneInfo(PILOT_TZ_NAME)
WEATHER_API_URL = os.getenv("WEATHER_API_URL", "https://api.open-meteo.com/v1/forecast")
WEATHER_CACHE_SECONDS = int(os.getenv("WEATHER_CACHE_SECONDS", "900"))
WEATHER_ENABLED = os.getenv("WEATHER_ENABLED", "true").lower() == "true"
DETOUR_CAP_RATIO = float(os.getenv("DETOUR_CAP_RATIO", "1.35"))
MAX_SNAP_DISTANCE_M = float(os.getenv("MAX_SNAP_DISTANCE_M", "500"))
MAX_TRIP_KM = float(os.getenv("MAX_TRIP_KM", "8.0"))
CACHE_DIR = Path(os.getenv("CACHE_DIR", str(Path(__file__).resolve().parent.parent / "data" / "corridor_cache")))
PHOTON_URL = os.getenv("PHOTON_URL", "https://photon.komoot.io/api/")
NOMINATIM_URL = os.getenv("NOMINATIM_URL", "https://nominatim.openstreetmap.org/search")

app = FastAPI(title="ShadeRoute Pilot API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_weather_cache: dict[tuple[float, float], tuple[float, dict[str, Any]]] = {}
_geocode_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_nominatim_lock = threading.Lock()
_last_nominatim_ts = 0.0

# Pre-warm metro OSM street & POI indexes in background so first search/route hits RAM/SQLite directly.
_metro_cache = CACHE_DIR / "ahmedabad_metro.json.gz"
_metro_meta = CACHE_DIR / "ahmedabad_metro.meta.json"
_METRO_BBOX: tuple[float, float, float, float] | None = None
if _metro_meta.exists():
    try:
        _mb = json.loads(_metro_meta.read_text(encoding="utf-8")).get("bbox")
        if isinstance(_mb, list) and len(_mb) == 4:
            _METRO_BBOX = (float(_mb[0]), float(_mb[1]), float(_mb[2]), float(_mb[3]))
    except Exception:
        _METRO_BBOX = None
if _metro_cache.exists():
    threading.Thread(target=lambda: _load_osm_index(_metro_cache), daemon=True).start()
if _METRO_BBOX is not None:
    ensure_poi_tile_async(
        CACHE_DIR,
        (_METRO_BBOX[0] + _METRO_BBOX[2]) / 2.0,
        (_METRO_BBOX[1] + _METRO_BBOX[3]) / 2.0,
        preferred_bbox=_METRO_BBOX,
        preferred_key="ahmedabad_metro",
    )


class RouteRequest(BaseModel):
    origin: tuple[float, float] = Field(..., description="[lon, lat]")
    dest: tuple[float, float] = Field(..., description="[lon, lat]")
    mode: Mode = "pedestrian"
    departure_time: str | None = Field(None, description="ISO-8601 timestamp; defaults to now in timezone")
    timezone: str | None = Field(None, description="IANA timezone name (e.g. Asia/Kolkata)")
    preset: Preset = "balanced"


def _filter_nearby_hits(
    results: list[dict[str, Any]],
    near_lon: float | None,
    near_lat: float | None,
    local_km: float = 120.0,
) -> list[dict[str, Any]]:
    """Prefer matches near the active map center so typo fallback doesn't mix distant continents."""
    if near_lon is None or near_lat is None or not results:
        return results
    with_dist = [
        (haversine_m(near_lon, near_lat, r["lon"], r["lat"]) / 1000.0, r)
        for r in results
    ]
    nearby = [r for d, r in sorted(with_dist, key=lambda x: x[0]) if d <= local_km]
    return nearby if nearby else results


def parse_photon_results(
    features: list[dict[str, Any]],
    near_lon: float | None = None,
    near_lat: float | None = None,
) -> list[dict[str, Any]]:
    """Convert Photon GeoJSON features into deduplicated {title, subtitle, label, lon, lat} choices."""
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, float, float]] = set()
    for feat in features:
        try:
            coords = feat["geometry"]["coordinates"]
            lon, lat = round(float(coords[0]), 6), round(float(coords[1]), 6)
            p = feat.get("properties", {})
            cat, _, _ = category_info(p.get("osm_key"), p.get("osm_value"))
            title = str(p.get("name") or p.get("street") or p.get("district") or p.get("city") or "").strip()
            parts = [str(p[k]).strip() for k in ("street", "district", "city", "county", "state", "country") if p.get(k) and str(p[k]).strip() != title]
            uniq_parts: list[str] = []
            for part in parts:
                if part not in uniq_parts:
                    uniq_parts.append(part)
            subtitle = ", ".join(uniq_parts[:3])
            if not title:
                title = subtitle or f"{lat:.4f}, {lon:.4f}"
            key = (title.lower(), round(lon, 3), round(lat, 3))
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "title": title,
                "subtitle": subtitle,
                "label": f"{title}, {subtitle}" if subtitle else title,
                "category": cat,
                "lon": lon,
                "lat": lat,
                "source": "photon",
            })
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    return _filter_nearby_hits(results, near_lon, near_lat)


def parse_nominatim_results(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, float, float]] = set()
    for item in items:
        try:
            lon, lat = round(float(item["lon"]), 6), round(float(item["lat"]), 6)
            full = str(item.get("display_name", ""))
            segs = [s.strip() for s in full.split(",") if s.strip()]
            addr = item.get("address") or {}
            cat, _, _ = category_info(item.get("category"), item.get("type"))
            title = str(item.get("name") or (segs[0] if segs else full)).strip()
            sub_parts = [
                str(addr.get(k)).strip()
                for k in ("suburb", "neighbourhood", "road", "city", "town", "state_district", "state")
                if addr.get(k) and str(addr.get(k)).strip() != title
            ]
            uniq_sub: list[str] = []
            for s in (sub_parts or segs[1:4]):
                if s not in uniq_sub:
                    uniq_sub.append(s)
            subtitle = ", ".join(uniq_sub[:3])
            key = (title.lower(), round(lon, 3), round(lat, 3))
            if key in seen:
                continue
            seen.add(key)
            results.append({
                "title": title,
                "subtitle": subtitle,
                "label": f"{title}, {subtitle}" if subtitle else full,
                "category": cat,
                "lon": lon,
                "lat": lat,
                "source": "nominatim",
            })
        except (KeyError, TypeError, ValueError):
            continue
    return results


def _fetch_weather(lat: float, lon: float, target_dt: datetime | None = None) -> dict[str, Any]:
    """Fetch Open-Meteo current + 16-day hourly forecast (temp, RH, wind, direct/diffuse radiation)."""
    key = (round(lat, 2), round(lon, 2))
    now = time.time()
    cached = _weather_cache.get(key)
    raw_payload: dict[str, Any] | None = cached[1] if (cached and now - cached[0] < WEATHER_CACHE_SECONDS) else None

    fallback = {
        "source": "fallback_assumed_clear",
        "air_temp_c": 32.0,
        "apparent_temp_c": compute_apparent_temp_c(32.0, 50.0, 2.0),
        "humidity_pct": 50.0,
        "wind_speed_mps": 2.0,
        "direct_radiation": 600.0,
        "diffuse_radiation": 120.0,
    }
    if not WEATHER_ENABLED:
        return {**fallback, "source": "weather_disabled"}

    if raw_payload is None:
        try:
            resp = httpx.get(
                WEATHER_API_URL,
                params={
                    "latitude": round(lat, 4),
                    "longitude": round(lon, 4),
                    "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,direct_radiation,diffuse_radiation",
                    "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,direct_radiation,diffuse_radiation",
                    "forecast_days": 16,
                    "wind_speed_unit": "ms",
                    "timezone": "UTC",
                },
                timeout=4.0,
            )
            resp.raise_for_status()
            raw_payload = resp.json()
            _weather_cache[key] = (now, raw_payload)
        except Exception:
            return fallback

    cur = raw_payload.get("current", {})
    source = "open-meteo-live"
    temp = float(cur.get("temperature_2m", 32.0))
    rh = float(cur.get("relative_humidity_2m", 50.0))
    ws = float(cur.get("wind_speed_10m", 2.0))
    direct = float(cur.get("direct_radiation", 0.0))
    diffuse = float(cur.get("diffuse_radiation", 0.0))

    if target_dt is not None and abs((datetime.now(target_dt.tzinfo) - target_dt).total_seconds()) >= 3600:
        target_utc = target_dt.astimezone(timezone.utc)
        if target_utc.minute >= 30:
            target_utc = target_utc + timedelta(hours=1)
        hour_key = target_utc.strftime("%Y-%m-%dT%H:00")
        hourly = raw_payload.get("hourly", {})
        times = hourly.get("time", [])
        if hour_key in times:
            idx = times.index(hour_key)
            source = "open-meteo-forecast"
            temp = float(hourly["temperature_2m"][idx])
            rh = float(hourly["relative_humidity_2m"][idx])
            ws = float(hourly["wind_speed_10m"][idx])
            direct = float(hourly["direct_radiation"][idx])
            diffuse = float(hourly["diffuse_radiation"][idx])
        else:
            source = "open-meteo-seasonal"

    return {
        "source": source,
        "air_temp_c": round(temp, 1),
        "apparent_temp_c": compute_apparent_temp_c(temp, rh, ws),
        "humidity_pct": round(rh),
        "wind_speed_mps": round(ws, 1),
        "direct_radiation": round(direct, 1),
        "diffuse_radiation": round(diffuse, 1),
    }


def _parse_dt(raw: str | None, tz_name: str | None = None) -> datetime:
    try:
        tz = ZoneInfo(tz_name) if tz_name else PILOT_TZ
    except Exception:
        tz = PILOT_TZ
    if not raw:
        return datetime.now(tz)
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt.astimezone(tz)


def _corridor_factors(dt: datetime, lat: float, lon: float) -> tuple[float, float, dict[str, Any]]:
    weather = _fetch_weather(lat, lon, target_dt=dt)
    elev, _ = sun_position_at(lat, lon, dt)
    if elev <= 0.0:
        clear_sky = 0.0
    elif weather["source"] in ("open-meteo-live", "open-meteo-forecast"):
        clear_sky = compute_clear_sky(weather["direct_radiation"], weather["diffuse_radiation"])
    else:
        clear_sky = 0.85
    heat_factor = compute_heat_factor(weather["apparent_temp_c"])
    return clear_sky, heat_factor, weather


def _effective_factors(dt: datetime, lat: float, lon: float) -> tuple[int, int, float, float, dict[str, Any]]:
    mg = month_to_group(dt.month)
    slot_idx = slot_idx_from_time(dt.hour, dt.minute)
    clear_sky, heat_factor, weather = _corridor_factors(dt, lat, lon)
    return mg, slot_idx, clear_sky, heat_factor, weather


@app.get("/health")
def health() -> dict[str, Any]:
    db_edges = None
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=2) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM edges")
                db_edges = int(cur.fetchone()[0])
    except Exception:
        pass
    return {"status": "ok", "mode": "on_demand_corridor", "max_trip_km": MAX_TRIP_KM, "db_edges": db_edges}


def merge_geocode_hits(
    query: str,
    local_hits: list[dict[str, Any]],
    remote_hits: list[dict[str, Any]],
    near_lon: float | None = None,
    near_lat: float | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Merge local FTS5 POIs with Photon/Nominatim hits, deduplicating and ranking by match + proximity."""
    q_l = " ".join(query.strip().lower().split())
    q_compact = "".join(ch for ch in q_l if ch.isalnum())
    words = [w for w in q_l.split() if len(w) >= 2]

    deduped: list[dict[str, Any]] = []
    for item in [*local_hits, *remote_hits]:
        t_l = item["title"].strip().lower()
        duplicate = False
        for existing in deduped:
            if existing["title"].strip().lower() == t_l:
                if haversine_m(existing["lon"], existing["lat"], item["lon"], item["lat"]) <= 150.0:
                    if not existing.get("subtitle") and item.get("subtitle"):
                        existing["subtitle"] = item["subtitle"]
                    if not existing.get("category") and item.get("category"):
                        existing["category"] = item["category"]
                    duplicate = True
                    break
        if not duplicate:
            deduped.append(dict(item))

    def _rank_key(item: dict[str, Any]) -> tuple[int, int, float]:
        t_l = item["title"].strip().lower()
        t_compact = "".join(ch for ch in t_l if ch.isalnum())
        if t_l == q_l or (q_compact and t_compact == q_compact):
            tier = 0
        elif t_l.startswith(q_l) or (q_compact and t_compact.startswith(q_compact)):
            tier = 1
        elif words and all(w in t_l or w in t_compact for w in words):
            tier = 2
        elif item.get("category") and q_l in str(item["category"]).lower():
            tier = 3
        else:
            tier = 4
        # Prefer named stores/amenities on keyword queries, or local center points cleanly.
        src_bias = 0 if item.get("source") == "local_osm" else 1
        dist_km = haversine_m(near_lon, near_lat, item["lon"], item["lat"]) / 1000.0 if (near_lon is not None and near_lat is not None) else 0.0
        return (tier, src_bias if tier >= 3 else 0, round(dist_km, 2))

    deduped.sort(key=_rank_key)
    return deduped[:limit]


@app.get("/geocode")
def geocode(
    q: str = Query(..., min_length=2, max_length=200),
    near_lon: float | None = Query(None),
    near_lat: float | None = Query(None),
    suggest: bool = Query(False, description="True for fast type-ahead; False for explicit search"),
) -> dict[str, Any]:
    """Hybrid search: local SQLite FTS5 OSM POIs + city-bounded Photon + Nominatim address fallback."""
    global _last_nominatim_ts
    cleaned = q.strip()
    cache_key = f"v2|{cleaned.lower()}|{round(near_lon, 2) if near_lon is not None else ''}|{round(near_lat, 2) if near_lat is not None else ''}|{'s' if suggest else 'f'}"
    now = time.time()
    cached = _geocode_cache.get(cache_key)
    if cached and now - cached[0] < 600:
        return {"results": cached[1], "cached": True, "provider": "cache"}

    if near_lon is not None and near_lat is not None:
        in_metro = (
            _METRO_BBOX is not None
            and _METRO_BBOX[0] <= near_lon <= _METRO_BBOX[2]
            and _METRO_BBOX[1] <= near_lat <= _METRO_BBOX[3]
        )
        ensure_poi_tile_async(
            CACHE_DIR,
            near_lon,
            near_lat,
            preferred_bbox=_METRO_BBOX if in_metro else None,
            preferred_key="ahmedabad_metro" if in_metro else None,
        )

    headers = {"User-Agent": "ShadeRoutePilot/0.3 (route planner)", "Accept": "application/json"}
    local_hits = search_pois(CACHE_DIR, cleaned, near_lon, near_lat, limit=8)
    remote_hits: list[dict[str, Any]] = []
    sources: list[str] = ["local"] if local_hits else []
    upstream_err: Exception | None = None

    def _query_photon(bounded: bool) -> list[dict[str, Any]]:
        p_params: dict[str, Any] = {"q": cleaned, "limit": 20 if bounded else 15}
        if near_lon is not None and near_lat is not None:
            p_params["lat"] = round(near_lat, 4)
            p_params["lon"] = round(near_lon, 4)
            if bounded:
                p_params["bbox"] = f"{near_lon - 0.25},{near_lat - 0.25},{near_lon + 0.25},{near_lat + 0.25}"
        resp = httpx.get(PHOTON_URL, params=p_params, headers=headers, timeout=4.5)
        resp.raise_for_status()
        return parse_photon_results(resp.json().get("features", []), near_lon, near_lat)

    words = [w for w in cleaned.lower().split() if len(w) >= 2]
    cat_hits = sum(
        1 for h in local_hits
        if h.get("category") and words and all(w in str(h["category"]).lower() for w in words)
    )

    # Skip the ~850ms external Photon round-trip on type-ahead when local FTS5 already found >=5 category matches.
    if not (suggest and cat_hits >= 5):
        try:
            remote_hits.extend(_query_photon(bounded=True))
            if len(local_hits) + len(remote_hits) < 2:
                remote_hits.extend(_query_photon(bounded=False))
            if remote_hits:
                sources.append("photon")
        except Exception as exc:
            upstream_err = exc

    # Only pay Nominatim's 1 req/s rate-limit wait on explicit submit when local + Photon still lack hits.
    if not suggest and len(local_hits) + len(remote_hits) < 3:
        params: dict[str, Any] = {"q": cleaned, "format": "jsonv2", "addressdetails": 1, "limit": 8}
        if near_lon is not None and near_lat is not None:
            params["viewbox"] = f"{near_lon - 0.15},{near_lat + 0.15},{near_lon + 0.15},{near_lat - 0.15}"
        with _nominatim_lock:
            wait = 1.05 - (time.time() - _last_nominatim_ts)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = httpx.get(NOMINATIM_URL, params=params, headers=headers, timeout=8.0)
                _last_nominatim_ts = time.time()
                resp.raise_for_status()
                nom_hits = _filter_nearby_hits(parse_nominatim_results(resp.json()), near_lon, near_lat)[:6]
                if nom_hits:
                    remote_hits.extend(nom_hits)
                    sources.append("nominatim")
            except Exception as exc:
                _last_nominatim_ts = time.time()
                if upstream_err is None:
                    upstream_err = exc

    items = merge_geocode_hits(cleaned, local_hits, remote_hits, near_lon, near_lat, limit=8)
    provider = "+".join(sources) if sources else "none"

    if not items:
        if upstream_err is not None and not suggest:
            raise HTTPException(status_code=502, detail=f"Address lookup failed: {upstream_err}") from upstream_err
        if suggest:
            return {"results": [], "cached": False, "provider": provider}
        raise HTTPException(status_code=404, detail=f"No places found for '{cleaned}'.")

    if near_lon is None or near_lat is None or local_hits or _tile_is_fresh(CACHE_DIR, near_lon, near_lat):
        _geocode_cache[cache_key] = (time.time(), items)
    return {"results": items, "cached": False, "provider": provider}


def _execute_corridor(req: RouteRequest, on_progress: Any = None) -> dict[str, Any]:
    dt = _parse_dt(req.departure_time, req.timezone)
    mid_lat = (req.origin[1] + req.dest[1]) / 2.0
    mid_lon = (req.origin[0] + req.dest[0]) / 2.0
    clear_sky, heat_factor, weather = _corridor_factors(dt, mid_lat, mid_lon)
    return run_corridor_pipeline(
        origin=req.origin,
        dest=req.dest,
        mode=req.mode,
        preset=req.preset,
        dt=dt,
        clear_sky=clear_sky,
        heat_factor=heat_factor,
        weather=weather,
        cache_dir=CACHE_DIR,
        max_trip_km=MAX_TRIP_KM,
        detour_cap_ratio=DETOUR_CAP_RATIO,
        on_progress=on_progress,
    )


@app.post("/corridor/route")
def corridor_route(req: RouteRequest) -> dict[str, Any]:
    try:
        return _execute_corridor(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Corridor pipeline failed: {exc}") from exc


@app.post("/corridor/route/stream")
def corridor_route_stream(req: RouteRequest) -> StreamingResponse:
    """Stream NDJSON step progress (1/5..5/5) followed by final route payload or error."""
    events: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def on_progress(step: int, total: int, message: str) -> None:
        events.put({"type": "progress", "step": step, "total": total, "message": message})

    def worker() -> None:
        try:
            result = _execute_corridor(req, on_progress=on_progress)
            events.put({"type": "result", "data": result})
        except ValueError as exc:
            events.put({"type": "error", "detail": str(exc)})
        except Exception as exc:
            events.put({"type": "error", "detail": f"Corridor pipeline failed: {exc}"})
        finally:
            events.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def stream() -> Iterator[bytes]:
        while True:
            item = events.get()
            if item is None:
                break
            yield (json.dumps(item) + "\n").encode("utf-8")

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# --- Optional static PostGIS endpoints (retained for seeded/precomputed deployments) ---

def _nearest_vertex(cur: psycopg.Cursor[Any], lon: float, lat: float, mode: Mode, label: str) -> int:
    cfg = MODE_CONFIGS[mode]
    cur.execute(
        f"""
        WITH pts AS (
            SELECT source AS vid, ST_StartPoint(geom) AS pt FROM edges WHERE {cfg.fwd_col} OR {cfg.rev_col}
            UNION ALL
            SELECT target AS vid, ST_EndPoint(geom) AS pt FROM edges WHERE {cfg.fwd_col} OR {cfg.rev_col}
        ),
        nearest AS (
            SELECT vid, pt FROM pts
            ORDER BY pt <-> ST_SetSRID(ST_MakePoint(%s, %s), 4326)
            LIMIT 1
        )
        SELECT vid, ST_Distance(pt::geography, ST_SetSRID(ST_MakePoint(%s, %s), 4326)::geography) AS dist_m
        FROM nearest
        """,
        (lon, lat, lon, lat),
    )
    row = cur.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="No routable network edges found for mode")
    vid, dist_m = int(row[0]), float(row[1])
    if dist_m > MAX_SNAP_DISTANCE_M:
        raise HTTPException(status_code=400, detail=f"{label} is {int(dist_m)} m outside the covered area.")
    return vid


def _run_pgrouting(
    cur: psycopg.Cursor[Any],
    start_vid: int,
    end_vid: int,
    mode: Mode,
    mg: int,
    slot_idx: int,
    weights: tuple[float, float, float],
    clear_sky: float,
    heat_factor: float,
) -> tuple[dict[str, Any], list[list[float]]]:
    cfg = MODE_CONFIGS[mode]
    edges_sql = build_edges_sql(mode, mg, slot_idx, weights, clear_sky, heat_factor)
    use_trsp = False
    if cfg.use_turn_restrictions:
        cur.execute("SELECT 1 FROM turn_restrictions WHERE mode_scope IN ('motor', 'all') LIMIT 1")
        use_trsp = cur.fetchone() is not None
    if use_trsp:
        cur.execute(
            "SELECT edge, agg_cost FROM pgr_trsp(%s, %s, %s, %s, directed := true) WHERE edge <> -1 ORDER BY seq",
            (edges_sql, "SELECT path, cost FROM turn_restrictions WHERE mode_scope IN ('motor', 'all')", start_vid, end_vid),
        )
    else:
        cur.execute(
            "SELECT edge, agg_cost FROM pgr_dijkstra(%s, %s, %s, directed := true) WHERE edge <> -1 ORDER BY seq",
            (edges_sql, start_vid, end_vid),
        )
    path_rows = cur.fetchall()
    if not path_rows:
        raise HTTPException(status_code=404, detail=f"No legal route found for mode '{mode}'")
    if float(path_rows[-1][1]) >= 1_000_000_000.0:
        raise HTTPException(status_code=409, detail="Only restricted turns connect origin and destination")

    edge_ids = [int(r[0]) for r in path_rows]
    cur.execute(
        f"""
        SELECT e.id, e.length_m, e.length_m / GREATEST(e.{cfg.speed_col}, 0.5) AS travel_s,
               e.heat_score, e.{cfg.traffic_col} AS traffic_score,
               COALESCE(s.sun_exposure, 0) AS sun_exposure, s.sun_left, s.sun_right,
               ST_AsGeoJSON(e.geom) AS geojson
        FROM edges e
        LEFT JOIN edge_shade s ON s.edge_id = e.id AND s.month_group = %s AND s.slot_idx = %s
        WHERE e.id = ANY(%s)
        """,
        (mg, slot_idx, edge_ids),
    )
    by_id = {int(r[0]): r for r in cur.fetchall()}

    ordered_rows: list[dict[str, Any]] = []
    coords: list[list[float]] = []
    for eid in edge_ids:
        r = by_id[eid]
        ordered_rows.append({
            "id": int(r[0]),
            "length_m": float(r[1]),
            "travel_s": float(r[2]),
            "heat_score": float(r[3]),
            "traffic_score": float(r[4]),
            "sun_exposure": int(r[5]),
            "sun_left": None if r[6] is None else int(r[6]),
            "sun_right": None if r[7] is None else int(r[7]),
        })
        seg_coords = json.loads(r[8])["coordinates"]
        if coords and coords[-1] == seg_coords[0]:
            coords.extend(seg_coords[1:])
        else:
            coords.extend(seg_coords)

    return summarize_route(ordered_rows, clear_sky=clear_sky, use_curb_shade=cfg.use_curb_shade), coords


@app.get("/bounds")
def bounds() -> dict[str, Any]:
    with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*), ST_XMin(ST_Extent(geom)), ST_YMin(ST_Extent(geom)), "
                "ST_XMax(ST_Extent(geom)), ST_YMax(ST_Extent(geom)) FROM edges"
            )
            row = cur.fetchone()
    if not row or int(row[0]) == 0 or row[1] is None:
        return {"edges": 0, "bbox": None, "center": [72.564, 23.020], "sample_origin": None, "sample_dest": None}
    count, x0, y0, x1, y1 = int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4])
    dx, dy = x1 - x0, y1 - y0
    return {
        "edges": count,
        "bbox": [x0, y0, x1, y1],
        "center": [round((x0 + x1) / 2, 6), round((y0 + y1) / 2, 6)],
        "sample_origin": [round(x0 + 0.25 * dx, 6), round(y0 + 0.25 * dy, 6)],
        "sample_dest": [round(x0 + 0.72 * dx, 6), round(y0 + 0.72 * dy, 6)],
    }


@app.get("/shade")
def shade_layer(
    month: int = Query(5, ge=1, le=12),
    hour: int = Query(14, ge=0, le=23),
    minute: int = Query(0, ge=0, le=59),
) -> dict[str, Any]:
    mg = month_to_group(month)
    slot_idx = slot_idx_from_time(hour, minute)
    with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT e.id, e.heat_score,
                       COALESCE(s.sun_exposure, 0) AS sun_exposure,
                       ST_AsGeoJSON(e.geom, 5)
                FROM edges e
                LEFT JOIN edge_shade s ON s.edge_id = e.id AND s.month_group = %s AND s.slot_idx = %s
                """,
                (mg, slot_idx),
            )
            features = [
                {
                    "type": "Feature",
                    "geometry": json.loads(r[3]),
                    "properties": {"id": int(r[0]), "heat_score": float(r[1]), "sun_exposure": int(r[2])},
                }
                for r in cur.fetchall()
            ]
    return {"type": "FeatureCollection", "month_group": mg, "slot_idx": slot_idx, "features": features}


@app.get("/heat")
def heat_layer() -> dict[str, Any]:
    with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, season, heat_score, source, ST_AsGeoJSON(geom) FROM heat_grid")
            features = [
                {
                    "type": "Feature",
                    "geometry": json.loads(r[4]),
                    "properties": {"id": int(r[0]), "season": r[1], "heat_score": float(r[2]), "source": r[3]},
                }
                for r in cur.fetchall()
            ]
    return {"type": "FeatureCollection", "features": features}


@app.post("/route")
def route(req: RouteRequest) -> dict[str, Any]:
    dt = _parse_dt(req.departure_time, req.timezone)
    mid_lat = (req.origin[1] + req.dest[1]) / 2.0
    mid_lon = (req.origin[0] + req.dest[0]) / 2.0
    mg, slot_idx, clear_sky, heat_factor, weather = _effective_factors(dt, mid_lat, mid_lon)

    with psycopg.connect(DATABASE_URL, connect_timeout=3) as conn:
        with conn.cursor() as cur:
            start_vid = _nearest_vertex(cur, req.origin[0], req.origin[1], req.mode, "Start point")
            end_vid = _nearest_vertex(cur, req.dest[0], req.dest[1], req.mode, "Destination")
            if start_vid == end_vid:
                raise HTTPException(
                    status_code=400,
                    detail="Start and destination are at the same intersection — pick two points further apart.",
                )

            fast_sum, fast_coords = _run_pgrouting(cur, start_vid, end_vid, req.mode, mg, slot_idx, (0.0, 0.0, 0.0), clear_sky, heat_factor)
            full_w = preset_weights(req.mode, req.preset, scale=1.0)
            comf_sum, comf_coords = _run_pgrouting(cur, start_vid, end_vid, req.mode, mg, slot_idx, full_w, clear_sky, heat_factor)

            half_sum = half_coords = None
            if fast_sum["duration_s"] > 0 and comf_sum["duration_s"] > fast_sum["duration_s"] * DETOUR_CAP_RATIO:
                half_w = preset_weights(req.mode, req.preset, scale=0.5)
                half_sum, half_coords = _run_pgrouting(cur, start_vid, end_vid, req.mode, mg, slot_idx, half_w, clear_sky, heat_factor)

    chosen_sum, same_route, cap_triggered = apply_detour_cap(fast_sum, comf_sum, half_sum, cap_ratio=DETOUR_CAP_RATIO)
    chosen_coords = (
        fast_coords if same_route
        else half_coords if (cap_triggered and half_sum is not None and chosen_sum["edge_ids"] == half_sum["edge_ids"])
        else comf_coords
    )

    return {
        "mode": req.mode,
        "preset": req.preset,
        "departure_time": dt.isoformat(),
        "month_group": mg,
        "slot_idx": slot_idx,
        "clear_sky_factor": round(clear_sky, 2),
        "heat_factor": round(heat_factor, 2),
        "weather": weather,
        "same_route": same_route,
        "detour_cap_triggered": cap_triggered,
        "fastest": {**fast_sum, "geometry": {"type": "LineString", "coordinates": fast_coords}},
        "comfortable": {**chosen_sum, "geometry": {"type": "LineString", "coordinates": chosen_coords}},
    }
