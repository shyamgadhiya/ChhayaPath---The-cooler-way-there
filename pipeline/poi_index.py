"""Local SQLite FTS5 POI index powered by OpenStreetMap Overpass for fast Google-Maps-like search."""

from __future__ import annotations

from contextlib import contextmanager
import math
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from audit_area import _post_overpass
from osm_to_edges import haversine_m

BBox = tuple[float, float, float, float]
TILE_TTL_SECONDS = 7 * 86400
_DB_WRITE_LOCK = threading.Lock()
_IN_FLIGHT_LOCK = threading.Lock()
_IN_FLIGHT_TILES: set[str] = set()

_STOP_WORDS = {"in", "at", "near", "on", "the", "of", "for", "and"}

# Friendly labels + search synonyms (handles both exact names and generic queries like "grocery" or "medical store").
_CATEGORY_MAP: dict[tuple[str, str], tuple[str, str, float]] = {
    ("shop", "supermarket"): ("Supermarket", "grocery supermarket kirana provision general store mall", 0.95),
    ("shop", "convenience"): ("Grocery Store", "grocery kirana provision convenience general store shop", 0.85),
    ("shop", "greengrocer"): ("Grocery Store", "grocery vegetable fruit sabzi greengrocer store", 0.80),
    ("shop", "department_store"): ("Department Store", "department store shopping supermarket mall", 0.92),
    ("shop", "mall"): ("Shopping Mall", "mall shopping center complex plaza", 0.98),
    ("shop", "bakery"): ("Bakery", "bakery cake bread pastry sweets mithai", 0.82),
    ("shop", "pastry"): ("Bakery", "bakery cake pastry dessert sweets", 0.80),
    ("shop", "confectionery"): ("Sweet Shop", "sweets mithai candy confectionery bakery", 0.80),
    ("shop", "chemist"): ("Pharmacy", "pharmacy medical store chemist medicine drugstore", 0.88),
    ("shop", "electronics"): ("Electronics Store", "electronics appliance mobile laptop tv store", 0.84),
    ("shop", "mobile_phone"): ("Mobile Store", "mobile phone smartphone electronics shop", 0.80),
    ("shop", "computer"): ("Computer Store", "computer laptop pc electronics store", 0.80),
    ("shop", "clothes"): ("Clothing Store", "clothes clothing fashion apparel garment boutique", 0.82),
    ("shop", "shoes"): ("Shoe Store", "shoes footwear store", 0.78),
    ("shop", "books"): ("Bookstore", "books bookstore stationery library", 0.82),
    ("shop", "stationery"): ("Stationery Store", "stationery books office supplies", 0.76),
    ("shop", "jewelry"): ("Jewellery Store", "jewellery jewelry gold diamonds", 0.78),
    ("shop", "jewellery"): ("Jewellery Store", "jewellery jewelry gold diamonds", 0.78),
    ("shop", "hairdresser"): ("Salon", "salon barber hairdresser grooming", 0.76),
    ("shop", "beauty"): ("Beauty Salon", "salon beauty parlour spa cosmetics", 0.76),
    ("shop", "hardware"): ("Hardware Store", "hardware tools paint electrical store", 0.76),
    ("shop", "optician"): ("Optician", "optician spectacles glasses eyewear eye", 0.76),
    ("shop", "medical_supply"): ("Medical Store", "medical store surgical equipment pharmacy", 0.82),
    ("amenity", "pharmacy"): ("Pharmacy", "pharmacy medical store chemist medicine drugstore", 0.92),
    ("amenity", "hospital"): ("Hospital", "hospital medical emergency healthcare clinic doctor", 0.96),
    ("amenity", "clinic"): ("Clinic", "clinic medical doctor healthcare dispensary", 0.88),
    ("amenity", "doctors"): ("Doctor Clinic", "doctor clinic medical healthcare", 0.84),
    ("amenity", "dentist"): ("Dental Clinic", "dentist dental teeth clinic medical", 0.80),
    ("amenity", "cafe"): ("Cafe", "cafe coffee tea snack chai", 0.86),
    ("amenity", "restaurant"): ("Restaurant", "restaurant dining food eatery hotel", 0.86),
    ("amenity", "fast_food"): ("Fast Food", "fast food snacks burger pizza takeaway", 0.82),
    ("amenity", "ice_cream"): ("Ice Cream", "ice cream parlor parlour dessert", 0.80),
    ("amenity", "fuel"): ("Fuel Station", "fuel petrol pump diesel cng gas station", 0.88),
    ("amenity", "bank"): ("Bank", "bank finance branch", 0.86),
    ("amenity", "atm"): ("ATM", "atm cash bank", 0.82),
    ("amenity", "school"): ("School", "school education academy", 0.88),
    ("amenity", "college"): ("College", "college university institute campus", 0.92),
    ("amenity", "university"): ("University", "university college campus", 0.95),
    ("amenity", "cinema"): ("Cinema", "cinema multiplex movie theater theatre", 0.90),
    ("amenity", "place_of_worship"): ("Temple / Worship", "temple mandir mosque masjid church gurudwara", 0.86),
    ("healthcare", "pharmacy"): ("Pharmacy", "pharmacy medical store chemist medicine", 0.90),
    ("healthcare", "hospital"): ("Hospital", "hospital medical healthcare", 0.95),
    ("healthcare", "clinic"): ("Clinic", "clinic medical healthcare doctor", 0.86),
    ("leisure", "park"): ("Park", "park garden lawn ground", 0.90),
    ("leisure", "garden"): ("Garden", "garden park botanical", 0.90),
    ("leisure", "fitness_centre"): ("Gym", "gym fitness workout health club", 0.80),
    ("tourism", "hotel"): ("Hotel", "hotel stay lodge resort", 0.86),
    ("tourism", "guest_house"): ("Guest House", "guest house hotel stay lodge", 0.78),
    ("tourism", "attraction"): ("Attraction", "attraction landmark tourist spot museum", 0.92),
    ("tourism", "museum"): ("Museum", "museum heritage attraction", 0.90),
    ("highway", "bus_stop"): ("Bus Stop", "bus stop brts amts transit", 0.78),
    ("railway", "station"): ("Metro / Rail Station", "metro railway train station transit", 0.95),
}

_PRIMARY_KEYS = ("shop", "healthcare", "amenity", "tourism", "leisure", "office", "craft", "railway")


def category_info(osm_key: str | None, osm_val: str | None) -> tuple[str | None, str, float]:
    """Return (display_category, search_keywords, importance) for an OSM key/value pair."""
    if not osm_key or not osm_val or osm_val == "yes":
        if osm_key == "shop":
            return "Store", "store shop market retail", 0.75
        if osm_key == "healthcare":
            return "Healthcare", "medical clinic healthcare hospital", 0.80
        return None, "", 0.65

    k, v = osm_key.strip().lower(), osm_val.strip().lower()
    if (k, v) in _CATEGORY_MAP:
        return _CATEGORY_MAP[(k, v)]

    pretty = v.replace("_", " ").title()
    if k == "shop":
        return f"{pretty} Store", f"{v.replace('_', ' ')} store shop retail", 0.78
    if k == "healthcare":
        return f"{pretty} Clinic", f"{v.replace('_', ' ')} medical healthcare clinic", 0.82
    if k == "office":
        return f"{pretty} Office", f"{v.replace('_', ' ')} office", 0.72
    if k == "craft":
        return f"{pretty} Workshop", f"{v.replace('_', ' ')} craft shop service", 0.70
    if k in ("place", "highway", "landuse", "building"):
        return None, v.replace("_", " "), 0.60
    return pretty, v.replace("_", " "), 0.72


def _poi_db_path(cache_dir: Path) -> Path:
    return cache_dir / "pois.sqlite"


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_poi_db(cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    db_path = _poi_db_path(cache_dir)
    with _DB_WRITE_LOCK, _connect(db_path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS poi_tiles (
                tile_key TEXT PRIMARY KEY,
                min_lon REAL NOT NULL,
                min_lat REAL NOT NULL,
                max_lon REAL NOT NULL,
                max_lat REAL NOT NULL,
                fetched_at REAL NOT NULL,
                count INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS pois (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                osm_id TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                address TEXT NOT NULL,
                keywords TEXT NOT NULL,
                lon REAL NOT NULL,
                lat REAL NOT NULL,
                importance REAL NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS pois_fts USING fts5(
                name,
                category,
                address,
                keywords,
                tokenize='unicode61 remove_diacritics 2',
                prefix='2 3'
            );
            """
        )
    return db_path


def _extract_poi_row(el: dict[str, Any]) -> tuple[str, str, str, str, str, float, float, float] | None:
    tags = el.get("tags") or {}
    name = str(tags.get("name") or "").strip()
    if not name:
        return None
    if "lon" in el and "lat" in el:
        lon, lat = float(el["lon"]), float(el["lat"])
    elif "center" in el and "lon" in el["center"] and "lat" in el["center"]:
        lon, lat = float(el["center"]["lon"]), float(el["center"]["lat"])
    else:
        return None

    cat_label: str | None = None
    cat_kw = ""
    importance = 0.72
    for key in _PRIMARY_KEYS:
        if key in tags:
            cat_label, cat_kw, importance = category_info(key, str(tags[key]))
            if cat_label:
                break
    category = cat_label or "Place"

    addr_parts: list[str] = []
    for k in ("addr:street", "addr:suburb", "addr:neighbourhood", "addr:city"):
        v = str(tags.get(k) or "").strip()
        if v and v.lower() != name.lower() and v not in addr_parts:
            addr_parts.append(v)
    address = ", ".join(addr_parts[:3])

    extra_kw: list[str] = [cat_kw]
    for k in ("brand", "alt_name", "short_name", "cuisine", "shop", "amenity", "healthcare"):
        v = str(tags.get(k) or "").strip()
        if v and v != "yes":
            extra_kw.append(v.replace("_", " ").replace(";", " "))

    # Index joined forms ("D Mart" / "D-Mart" -> "dmart") so users don't need exact spacing.
    for raw_form in (name, str(tags.get("brand") or "")):
        compact = re.sub(r"[^a-z0-9]+", "", raw_form.lower())
        if len(compact) >= 3:
            extra_kw.append(compact)

    keywords = " ".join(part for part in extra_kw if part).strip()
    osm_id = f"{el.get('type', 'node')}/{el.get('id')}"
    return (osm_id, name, category, address, keywords, round(lon, 6), round(lat, 6), importance)


def ingest_overpass_elements(
    cache_dir: Path,
    elements: list[dict[str, Any]],
    tile_key: str | None = None,
    bbox: BBox | None = None,
) -> int:
    """Parse Overpass POI elements and atomically upsert them into SQLite + FTS5."""
    rows: list[tuple[str, str, str, str, str, float, float, float]] = []
    seen_ids: set[str] = set()
    for el in elements:
        row = _extract_poi_row(el)
        if row and row[0] not in seen_ids:
            seen_ids.add(row[0])
            rows.append(row)

    db_path = init_poi_db(cache_dir)
    with _DB_WRITE_LOCK, _connect(db_path) as conn:
        for i in range(0, len(rows), 400):
            chunk = rows[i : i + 400]
            placeholders = ",".join("?" for _ in chunk)
            osm_ids = [r[0] for r in chunk]
            old_ids = [
                r["id"]
                for r in conn.execute(f"SELECT id FROM pois WHERE osm_id IN ({placeholders})", osm_ids)
            ]
            if old_ids:
                ph_id = ",".join("?" for _ in old_ids)
                conn.execute(f"DELETE FROM pois_fts WHERE rowid IN ({ph_id})", old_ids)
                conn.execute(f"DELETE FROM pois WHERE id IN ({ph_id})", old_ids)
            for row in chunk:
                cur = conn.execute(
                    "INSERT INTO pois (osm_id, name, category, address, keywords, lon, lat, importance) VALUES (?,?,?,?,?,?,?,?)",
                    row,
                )
                conn.execute(
                    "INSERT INTO pois_fts (rowid, name, category, address, keywords) VALUES (?,?,?,?,?)",
                    (cur.lastrowid, row[1], row[2], row[3], row[4]),
                )
        if tile_key and bbox:
            conn.execute(
                "INSERT OR REPLACE INTO poi_tiles (tile_key, min_lon, min_lat, max_lon, max_lat, fetched_at, count) VALUES (?,?,?,?,?,?,?)",
                (tile_key, bbox[0], bbox[1], bbox[2], bbox[3], time.time(), len(rows)),
            )
    return len(rows)


def _tile_for_point(lon: float, lat: float, step: float = 0.25) -> tuple[str, BBox]:
    min_lon = round(math.floor(lon / step) * step, 3)
    min_lat = round(math.floor(lat / step) * step, 3)
    bbox = (min_lon, min_lat, round(min_lon + step, 3), round(min_lat + step, 3))
    return f"tile_{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}", bbox


def _tile_is_fresh(cache_dir: Path, lon: float, lat: float, ttl_s: int = TILE_TTL_SECONDS) -> bool:
    db_path = _poi_db_path(cache_dir)
    if not db_path.exists():
        return False
    cutoff = time.time() - ttl_s
    try:
        with _connect(db_path) as conn:
            row = conn.execute(
                """
                SELECT 1 FROM poi_tiles
                WHERE min_lon <= ? AND max_lon >= ? AND min_lat <= ? AND max_lat >= ? AND fetched_at >= ?
                LIMIT 1
                """,
                (lon, lon, lat, lat, cutoff),
            ).fetchone()
            return row is not None
    except sqlite3.Error:
        return False


def fetch_and_index_bbox(cache_dir: Path, bbox: BBox, tile_key: str) -> int:
    """Fetch named shops/amenities/medical/food POIs from Overpass and index locally."""
    min_lon, min_lat, max_lon, max_lat = bbox
    query = (
        f"[out:json][timeout:25];"
        f'(nwr["name"][~"^(shop|amenity|healthcare|tourism|leisure|office|craft)$"~"."]'
        f"({min_lat},{min_lon},{max_lat},{max_lon}););"
        f"out center tags;"
    )
    payload = _post_overpass(query, timeout=25)
    return ingest_overpass_elements(cache_dir, payload.get("elements", []), tile_key=tile_key, bbox=bbox)


def ensure_poi_tile_async(
    cache_dir: Path,
    lon: float,
    lat: float,
    preferred_bbox: BBox | None = None,
    preferred_key: str | None = None,
) -> None:
    """Trigger a non-blocking Overpass POI download if no fresh local tile covers (lon, lat)."""
    if _tile_is_fresh(cache_dir, lon, lat):
        return
    if preferred_bbox and preferred_key:
        tile_key, bbox = preferred_key, preferred_bbox
    else:
        tile_key, bbox = _tile_for_point(lon, lat)

    with _IN_FLIGHT_LOCK:
        if tile_key in _IN_FLIGHT_TILES:
            return
        _IN_FLIGHT_TILES.add(tile_key)

    def _run() -> None:
        try:
            fetch_and_index_bbox(cache_dir, bbox, tile_key)
        except Exception:
            pass
        finally:
            with _IN_FLIGHT_LOCK:
                _IN_FLIGHT_TILES.discard(tile_key)

    threading.Thread(target=_run, daemon=True).start()


def _tokenize_query(query: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", query.lower())
    filtered = [t for t in raw_tokens if t not in _STOP_WORDS]
    tokens = filtered or raw_tokens
    if any(len(t) >= 2 for t in tokens):
        tokens = [t for t in tokens if len(t) >= 2]
    return tokens[:6]


def search_pois(
    cache_dir: Path,
    query: str,
    near_lon: float | None = None,
    near_lat: float | None = None,
    limit: int = 8,
    max_km: float = 120.0,
) -> list[dict[str, Any]]:
    """Query local FTS5 POIs by name, brand, category, or address and rank by relevance + proximity."""
    db_path = _poi_db_path(cache_dir)
    if not db_path.exists():
        return []
    tokens = _tokenize_query(query)
    if not tokens:
        return []

    q_clean = re.sub(r"\s+", " ", query.strip().lower())
    q_compact = re.sub(r"[^a-z0-9]+", "", q_clean)
    and_expr = " AND ".join(f'"{t}"*' for t in tokens)
    if len(q_compact) >= 3 and q_compact not in tokens:
        and_expr = f'({and_expr}) OR "{q_compact}"*'
    or_expr = " OR ".join(f'"{t}"*' for t in tokens)
    sql = """
        SELECT p.osm_id, p.name, p.category, p.address, p.keywords, p.lon, p.lat, p.importance,
               bm25(pois_fts, 4.0, 2.0, 1.0, 1.5) AS rank
        FROM pois_fts
        JOIN pois p ON p.id = pois_fts.rowid
        WHERE pois_fts MATCH ?
        ORDER BY rank
        LIMIT 80
    """
    try:
        with _connect(db_path) as conn:
            rows = conn.execute(sql, (and_expr,)).fetchall()
            if len(rows) < limit and len(tokens) > 1:
                seen_ids = {r["osm_id"] for r in rows}
                for extra in conn.execute(sql, (or_expr,)):
                    if extra["osm_id"] not in seen_ids:
                        rows.append(extra)
                        seen_ids.add(extra["osm_id"])
    except sqlite3.Error:
        return []
    scored: list[tuple[float, dict[str, Any]]] = []
    for r in rows:
        lon, lat = float(r["lon"]), float(r["lat"])
        dist_km = haversine_m(near_lon, near_lat, lon, lat) / 1000.0 if (near_lon is not None and near_lat is not None) else 0.0
        if near_lon is not None and dist_km > max_km:
            continue

        name = str(r["name"])
        category = str(r["category"])
        address = str(r["address"])
        name_l = name.lower()
        name_c = re.sub(r"[^a-z0-9]+", "", name_l)

        score = float(r["importance"]) * 20.0
        if name_l == q_clean or (q_compact and name_c == q_compact):
            score += 120.0
        elif name_l.startswith(q_clean) or (q_compact and name_c.startswith(q_compact)):
            score += 75.0
        elif all(t in name_l or t in name_c for t in tokens):
            score += 50.0
        elif any(t in name_l for t in tokens):
            score += 22.0
        if q_clean in category.lower():
            score += 30.0
        score -= dist_km * 1.4

        scored.append((
            score,
            {
                "title": name,
                "subtitle": address,
                "label": f"{name}, {address}" if address else name,
                "category": category,
                "lon": lon,
                "lat": lat,
                "source": "local_osm",
            },
        ))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    out: list[dict[str, Any]] = []
    seen_out: set[tuple[str, float, float]] = set()
    for _, item in scored:
        key = (item["title"].lower(), round(item["lon"], 3), round(item["lat"], 3))
        if key in seen_out:
            continue
        seen_out.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out
