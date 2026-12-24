"""Load real OSM network + Meta/WRI CHMv2 canopy heights (and optional DSM/ECOSTRESS) into PostGIS."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import rasterio
from rasterio.transform import from_bounds
from rasterio.warp import transform as warp_transform, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

from osm_to_edges import _keep_main_components, convert_osm
from score_shade import _sample_points_on_line, compute_sun_exposure_grid
from solar import GROUP_REPRESENTATIVE_DATE, sun_positions_for_group


def bing_quadkey(lat: float, lon: float, zoom: int = 10) -> str:
    sin_lat = math.sin(math.radians(lat))
    x = int(((lon + 180.0) / 360.0) * (1 << zoom))
    y = int((0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * (1 << zoom))
    return "".join(str((((x >> i) & 1) | (((y >> i) & 1) << 1))) for i in range(zoom - 1, -1, -1))


def fetch_chmv2_clip(bbox: tuple[float, float, float, float], out_tif: Path, pad_deg: float = 0.0025) -> Path:
    """Clip Meta/WRI CHMv2 (~1.19 m) for bbox + ~250 m shadow buffer directly from public AWS S3 COG."""
    if out_tif.exists():
        return out_tif
    out_tif.parent.mkdir(parents=True, exist_ok=True)
    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat, mid_lon = (min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0
    qk = bing_quadkey(mid_lat, mid_lon, zoom=10)
    url = f"/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/{qk}.tif"

    with rasterio.open(url) as src:
        b = transform_bounds(
            "EPSG:4326",
            src.crs,
            min_lon - pad_deg,
            min_lat - pad_deg,
            max_lon + pad_deg,
            max_lat + pad_deg,
        )
        win = window_from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win)
        tf = src.window_transform(win)
        profile = src.profile.copy()
        profile.update({"height": arr.shape[0], "width": arr.shape[1], "transform": tf, "compress": "lzw"})
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(arr, 1)
    return out_tif


def _mask_fraction_near_edges(
    pts_xy: np.ndarray,
    raster: np.ndarray,
    threshold: float,
    ox: float,
    oy: float,
    px: float,
    edge_count: int,
    n_pts: int = 5,
) -> np.ndarray:
    """Compute local raster feature fraction (>= threshold) in a ~15 m window around each edge."""
    rows_h, cols_w = raster.shape
    cols = np.clip(np.floor((pts_xy[:, 0] - ox) / px).astype(np.int32), 2, cols_w - 3)
    rows = np.clip(np.floor((oy - pts_xy[:, 1]) / px).astype(np.int32), 2, rows_h - 3)
    hits = np.zeros(len(pts_xy), dtype=np.float32)
    for dr in (-4, 0, 4):
        for dc in (-4, 0, 4):
            rr = np.clip(rows + dr, 0, rows_h - 1)
            cc = np.clip(cols + dc, 0, cols_w - 1)
            hits += (raster[rr, cc] >= threshold).astype(np.float32)
    hits /= 9.0
    return hits.reshape(edge_count, n_pts).mean(axis=1)


def _canopy_fraction_near_edges(
    pts_xy: np.ndarray,
    chm: np.ndarray,
    ox: float,
    oy: float,
    px: float,
    edge_count: int,
    n_pts: int = 5,
) -> np.ndarray:
    return _mask_fraction_near_edges(pts_xy, chm, 3.0, ox, oy, px, edge_count, n_pts)


def _baseline_heat(highway: str, canopy_frac: float, bldg_frac: float = 0.0) -> float:
    """
    Proxy afternoon heat score in [0, 1] combining impervious road class, CHMv2 canopy cooling,
    and dense building-canyon shading proxy.
    ponytail: replace with NASA ECOSTRESS afternoon LST anomaly when regional thermal rasters are supplied.
    """
    base = {
        "motorway": 0.90, "trunk": 0.88, "primary": 0.85, "primary_link": 0.82,
        "secondary": 0.72, "secondary_link": 0.70, "tertiary": 0.60, "tertiary_link": 0.58,
        "residential": 0.48, "unclassified": 0.50, "service": 0.52,
        "living_street": 0.40, "footway": 0.35, "pedestrian": 0.38, "cycleway": 0.38, "path": 0.25, "steps": 0.40,
    }.get(highway, 0.50)
    return round(max(0.05, min(1.0, base - 0.35 * canopy_frac - 0.12 * bldg_frac)), 2)


def load_osm_into_postgres(
    osm_json: Path,
    bbox: tuple[float, float, float, float],
    chm_tif: Path,
    dsm_tif: Path | None,
    database_url: str,
    tz_name: str = "Asia/Kolkata",
    max_len_m: float = 30.0,
) -> None:
    data = json.loads(osm_json.read_text(encoding="utf-8"))
    raw_edges, restrictions = convert_osm(data, max_len_m=max_len_m)
    min_lon, min_lat, max_lon, max_lat = bbox
    # Drop long Overpass highway extensions that reach outside the scored raster bbox, then re-prune islands.
    raw_edges = [
        e for e in raw_edges
        if min_lon <= (e["coords"][0][0] + e["coords"][1][0]) / 2.0 <= max_lon
        and min_lat <= (e["coords"][0][1] + e["coords"][1][1]) / 2.0 <= max_lat
    ]
    _keep_main_components(raw_edges)
    edges = [
        e for e in raw_edges
        if e["allow_ped"] or e["allow_bike_fwd"] or e["allow_bike_rev"]
        or e["allow_car_fwd"] or e["allow_car_rev"] or e["allow_2w_fwd"] or e["allow_2w_rev"]
    ]
    kept_ids = {e["id"] for e in edges}
    restrictions = [r for r in restrictions if all(eid in kept_ids for eid in r["path"])]

    with rasterio.open(chm_tif) as src:
        chm = src.read(1).astype(np.float32)
        chm = np.where(np.isfinite(chm), chm, 0.0)
        ox, oy = float(src.transform.c), float(src.transform.f)
        px_proj = abs(float(src.transform.a))
        raster_crs = src.crs

    if dsm_tif and dsm_tif.exists():
        with rasterio.open(dsm_tif) as dsrc:
            dsm = dsrc.read(1).astype(np.float32)
            dsm = np.where(np.isfinite(dsm), dsm, 0.0)
    else:
        dsm = np.zeros_like(chm, dtype=np.float32)

    mid_lon = (bbox[0] + bbox[2]) / 2.0
    mid_lat = (bbox[1] + bbox[3]) / 2.0
    # Correct Web Mercator pixel/step scale to ground meters at pilot latitude.
    is_3857 = str(raster_crs).upper() in {"EPSG:3857", "3857"}
    ground_scale = math.cos(math.radians(mid_lat)) if is_3857 else 1.0
    px_ground = px_proj * ground_scale

    # Transform edge endpoints from EPSG:4326 into raster CRS
    lons = [pt[0] for e in edges for pt in e["coords"]]
    lats = [pt[1] for e in edges for pt in e["coords"]]
    xs, ys = warp_transform("EPSG:4326", raster_crs, lons, lats)

    pts_list = []
    for i in range(len(edges)):
        p0 = [xs[2 * i], ys[2 * i]]
        p1 = [xs[2 * i + 1], ys[2 * i + 1]]
        pts_list.append(_sample_points_on_line([p0, p1], n=5))
    pts_arr = np.vstack(pts_list)

    canopy_frac = _canopy_fraction_near_edges(pts_arr, chm, ox, oy, px_proj, edge_count=len(edges))
    for i, e in enumerate(edges):
        e["heat_score"] = _baseline_heat(e["highway"], float(canopy_frac[i]))

    print(f"Scoring shade across {len(edges)} edges ({len(pts_arr)} sample points)...")
    shade_rows: list[tuple[int, int, int, int]] = []
    pts_ground = (pts_arr - np.array([[ox, oy]])) * ground_scale
    chunk_size = 20000

    for mg in sorted(GROUP_REPRESENTATIVE_DATE):
        for slot_idx, elev, azim in sun_positions_for_group(mid_lat, mid_lon, tz_name, mg):
            exp = np.empty(len(pts_arr), dtype=np.float32)
            for s0 in range(0, len(pts_arr), chunk_size):
                s1 = min(s0 + chunk_size, len(pts_arr))
                exp[s0:s1] = compute_sun_exposure_grid(
                    pts_ground[s0:s1],
                    dsm,
                    chm,
                    origin_x=0.0,
                    origin_y=0.0,
                    px_size=px_ground,
                    elevation_deg=elev,
                    azimuth_deg=azim,
                    max_dist_m=150.0,
                    step_m=3.0,
                )
            edge_means = exp.reshape(len(edges), 5).mean(axis=1)
            sun_vals = np.rint(100.0 * edge_means).astype(np.int32)
            for i, e in enumerate(edges):
                shade_rows.append((e["id"], mg, slot_idx, int(sun_vals[i])))

    # Coarse 10x10 heat_grid cells summarizing canopy-cooled vs exposed blocks
    heat_cells: list[tuple[str, float, str, str]] = []
    min_lon, min_lat, max_lon, max_lat = bbox
    nx, ny = 10, 10
    dlon, dlat = (max_lon - min_lon) / nx, (max_lat - min_lat) / ny
    for iy in range(ny):
        for ix in range(nx):
            x0, y0 = min_lon + ix * dlon, min_lat + iy * dlat
            x1, y1 = x0 + dlon, y0 + dlat
            cell_edges = [
                e["heat_score"]
                for e in edges
                if x0 <= (e["coords"][0][0] + e["coords"][1][0]) / 2 <= x1
                and y0 <= (e["coords"][0][1] + e["coords"][1][1]) / 2 <= y1
            ]
            if not cell_edges:
                continue
            avg_h = round(sum(cell_edges) / len(cell_edges), 2)
            wkt = f"POLYGON(({x0} {y0}, {x1} {y0}, {x1} {y1}, {x0} {y1}, {x0} {y0}))"
            heat_cells.append(("summer", avg_h, "chmv2_road_proxy", wkt))

    print(f"Writing {len(edges)} edges and {len(shade_rows)} shade rows to Postgres...")
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE edge_shade, turn_restrictions, traffic_observations, heat_grid, edges RESTART IDENTITY CASCADE")
            with cur.copy(
                """
                COPY edges (
                    id, osm_way_id, seq_idx, name, highway, source, target, length_m,
                    lanes, width_m, maxspeed_kmh, sidewalk, cycleway,
                    allow_ped, allow_bike_fwd, allow_bike_rev,
                    allow_car_fwd, allow_car_rev, allow_2w_fwd, allow_2w_rev,
                    speed_car_mps, speed_2w_mps,
                    heat_score, traffic_ped, traffic_bike, traffic_motor, geom
                ) FROM STDIN
                """
            ) as copy:
                for e in edges:
                    (x0, y0), (x1, y1) = e["coords"]
                    copy.write_row((
                        e["id"], e["osm_way_id"], e["seq_idx"], e["name"], e["highway"],
                        e["source"], e["target"], e["length_m"],
                        e["lanes"], e["width_m"], e["maxspeed_kmh"], e["sidewalk"], e["cycleway"],
                        e["allow_ped"], e["allow_bike_fwd"], e["allow_bike_rev"],
                        e["allow_car_fwd"], e["allow_car_rev"], e["allow_2w_fwd"], e["allow_2w_rev"],
                        e["speed_car_mps"], e["speed_2w_mps"],
                        e["heat_score"], e["traffic_ped"], e["traffic_bike"], e["traffic_motor"],
                        f"SRID=4326;LINESTRING({x0} {y0}, {x1} {y1})",
                    ))
            cur.execute("SELECT setval('edges_id_seq', (SELECT MAX(id) FROM edges))")

            with cur.copy("COPY edge_shade (edge_id, month_group, slot_idx, sun_exposure) FROM STDIN") as copy:
                for row in shade_rows:
                    copy.write_row(row)

            for r in restrictions:
                cur.execute(
                    "INSERT INTO turn_restrictions (mode_scope, path, cost, note) VALUES (%s, %s, %s, %s)",
                    (r["mode_scope"], r["path"], r["cost"], r["note"]),
                )
            for season, hs, src_name, wkt in heat_cells:
                cur.execute(
                    "INSERT INTO heat_grid (season, heat_score, source, geom) VALUES (%s, %s, %s, ST_GeomFromText(%s, 4326))",
                    (season, hs, src_name, wkt),
                )
        conn.commit()
    print(f"Loaded {len(edges)} edges, {len(shade_rows)} shade rows, {len(restrictions)} restrictions, {len(heat_cells)} heat cells.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load OSM + Meta/WRI CHMv2 shade into PostGIS")
    parser.add_argument("--osm", required=True, help="Path to osm_raw.json from audit_area.py")
    parser.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--chm-cache", default="data/chmv2_clip.tif")
    parser.add_argument("--dsm", help="Optional aligned building DSM GeoTIFF")
    parser.add_argument("--database-url", default="postgresql://postgres:postgres@localhost:5432/route_planner")
    parser.add_argument("--tz", default="Asia/Kolkata")
    parser.add_argument("--max-len", type=float, default=30.0)
    args = parser.parse_args()

    bbox = tuple(float(x.strip()) for x in args.bbox.split(","))
    assert len(bbox) == 4
    chm_path = fetch_chmv2_clip(bbox, Path(args.chm_cache))
    load_osm_into_postgres(
        osm_json=Path(args.osm),
        bbox=bbox,
        chm_tif=chm_path,
        dsm_tif=Path(args.dsm) if args.dsm else None,
        database_url=args.database_url,
        tz_name=args.tz,
        max_len_m=args.max_len,
    )


if __name__ == "__main__":
    main()
