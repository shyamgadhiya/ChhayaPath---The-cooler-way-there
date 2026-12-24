"""On-demand A->B corridor pipeline: bbox -> OSM fetch/cache -> CHMv2 single-slot shade -> routing."""

from __future__ import annotations

import gzip
import heapq
import json
import math
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.merge import merge as rasterio_merge
from rasterio.warp import transform as warp_transform, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from audit_area import _post_overpass
from buildings import get_corridor_dsm, read_dsm_aligned
from load_osm import _baseline_heat, _mask_fraction_near_edges, bing_quadkey
from osm_to_edges import _keep_main_components, convert_osm, haversine_m
from routing import (
    MODE_CONFIGS,
    Mode,
    Preset,
    build_route_explanation,
    compute_sun_stress,
    preset_weights,
    select_comfortable_route,
    summarize_route,
)
from score_shade import _sample_points_on_line, compute_sun_exposure_grid
from solar import sun_position_at

BBox = tuple[float, float, float, float]
ProgressCb = Callable[[int, int, str], None]

# Small LRU cache of converted corridor graphs so slider scrubs & mode changes run in milliseconds.
_GRAPH_CACHE: OrderedDict[tuple[float, float, float, float], tuple[list[dict[str, Any]], list[dict[str, Any]]]] = OrderedDict()
# Indexed raw OSM caches (e.g. citywide ahmedabad_metro.json.gz) so corridor slicing avoids re-parsing JSON.
_RAW_INDEX_CACHE: OrderedDict[Path, dict[str, Any]] = OrderedDict()
_RAW_INDEX_LOCK = threading.Lock()
# Aligned (chm, dsm, bldg_presence) corridor sub-windows so mode/time tweaks skip disk & reprojection.
_ALIGNED_GRID_CACHE: OrderedDict[tuple[Path, Path | None, BBox], tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, Any]] = OrderedDict()


def compute_corridor_bbox(
    origin: tuple[float, float],
    dest: tuple[float, float],
    max_trip_km: float = 8.0,
) -> tuple[BBox, float]:
    """Validate A->B distance and return padded detour corridor bbox (min_lon, min_lat, max_lon, max_lat) + km."""
    o_lon, o_lat = origin
    d_lon, d_lat = dest
    dist_m = haversine_m(o_lon, o_lat, d_lon, d_lat)
    if dist_m < 50.0:
        raise ValueError("Start and destination are less than 50 m apart.")
    trip_km = dist_m / 1000.0
    if trip_km > max_trip_km:
        raise ValueError(f"Trip distance is {trip_km:.1f} km, exceeding the {max_trip_km:.0f} km corridor limit.")

    mid_lat = (o_lat + d_lat) / 2.0
    pad_m = max(600.0, min(1000.0, 0.25 * dist_m))
    pad_lat = pad_m / 111320.0
    pad_lon = pad_m / (111320.0 * max(0.2, math.cos(math.radians(mid_lat))))
    bbox = (
        round(min(o_lon, d_lon) - pad_lon, 5),
        round(min(o_lat, d_lat) - pad_lat, 5),
        round(max(o_lon, d_lon) + pad_lon, 5),
        round(max(o_lat, d_lat) + pad_lat, 5),
    )
    return bbox, trip_km


def _bbox_contains(outer: BBox, inner: BBox, tol: float = 1e-6) -> bool:
    return (
        outer[0] <= inner[0] + tol
        and outer[1] <= inner[1] + tol
        and outer[2] >= inner[2] - tol
        and outer[3] >= inner[3] - tol
    )


def _find_cached_osm(bbox: BBox, cache_dir: Path) -> Path | None:
    """Reuse the tightest cached OSM raw file (including metro extracts) whose bbox encloses this corridor."""
    candidates: list[tuple[float, BBox, Path]] = []
    for meta_path in cache_dir.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_path = meta_path.with_name(meta["file"])
            if raw_path.exists():
                cb = tuple(meta["bbox"])
                area = (cb[2] - cb[0]) * (cb[3] - cb[1])
                candidates.append((area, cb, raw_path))
        except Exception:
            continue
    audit_report = cache_dir.parent / "ahmedabad_audit" / "audit_report.json"
    audit_raw = cache_dir.parent / "ahmedabad_audit" / "osm_raw.json"
    if audit_report.exists() and audit_raw.exists():
        try:
            cb = tuple(json.loads(audit_report.read_text(encoding="utf-8"))["bbox"])
            area = (cb[2] - cb[0]) * (cb[3] - cb[1])
            candidates.append((area, cb, audit_raw))
        except Exception:
            pass

    for _, c_bbox, path in sorted(candidates, key=lambda x: x[0]):
        if _bbox_contains(c_bbox, bbox):
            return path
    return None


def _load_osm_index(path: Path) -> dict[str, Any]:
    """Load and spatially index raw OSM nodes/ways/relations once per file."""
    with _RAW_INDEX_LOCK:
        if path in _RAW_INDEX_CACHE:
            _RAW_INDEX_CACHE.move_to_end(path)
            return _RAW_INDEX_CACHE[path]

        if path.suffix == ".gz":
            with gzip.open(path, "rt", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = json.loads(path.read_text(encoding="utf-8"))

        nodes: dict[int, dict[str, Any]] = {}
        ways: list[tuple[BBox, dict[str, Any]]] = []
        rels: list[dict[str, Any]] = []
        for el in data.get("elements", []):
            t = el.get("type")
            if t == "node":
                nodes[el["id"]] = el
            elif t == "way" and "highway" in el.get("tags", {}):
                ways.append(((0.0, 0.0, 0.0, 0.0), el))
            elif t == "relation" and el.get("tags", {}).get("type") == "restriction":
                rels.append(el)

        indexed_ways: list[tuple[BBox, dict[str, Any]]] = []
        for _, w in ways:
            lons = [nodes[nid]["lon"] for nid in w.get("nodes", []) if nid in nodes]
            lats = [nodes[nid]["lat"] for nid in w.get("nodes", []) if nid in nodes]
            if len(lons) >= 2:
                indexed_ways.append(((min(lons), min(lats), max(lons), max(lats)), w))

        idx = {"nodes": nodes, "ways": indexed_ways, "rels": rels}
        _RAW_INDEX_CACHE[path] = idx
        if len(_RAW_INDEX_CACHE) > 2:
            _RAW_INDEX_CACHE.popitem(last=False)
        return idx


def _slice_osm_to_bbox(index: dict[str, Any], bbox: BBox, pad_deg: float = 0.002) -> dict[str, Any]:
    """Slice only ways intersecting bbox (+margin) so convert_osm runs in milliseconds."""
    b0, b1, b2, b3 = bbox[0] - pad_deg, bbox[1] - pad_deg, bbox[2] + pad_deg, bbox[3] + pad_deg
    kept_ways: list[dict[str, Any]] = []
    kept_nids: set[int] = set()
    kept_wids: set[int] = set()
    for (w0, w1, w2, w3), w in index["ways"]:
        if w2 >= b0 and w0 <= b2 and w3 >= b1 and w1 <= b3:
            kept_ways.append(w)
            kept_wids.add(w["id"])
            kept_nids.update(w.get("nodes", []))

    nodes = index["nodes"]
    kept_nodes = [nodes[nid] for nid in kept_nids if nid in nodes]
    kept_rels = [
        r for r in index["rels"]
        if any(m.get("type") == "way" and m.get("ref") in kept_wids for m in r.get("members", []))
    ]
    return {"elements": kept_nodes + kept_ways + kept_rels}


def _round_outward(bbox: BBox, step: float = 0.005) -> BBox:
    return (
        round(math.floor(bbox[0] / step) * step, 4),
        round(math.floor(bbox[1] / step) * step, 4),
        round(math.ceil(bbox[2] / step) * step, 4),
        round(math.ceil(bbox[3] / step) * step, 4),
    )


def get_corridor_network(bbox: BBox, cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Fetch (or reuse cached) OSM streets + restrictions clipped & pruned to bbox."""
    if bbox in _GRAPH_CACHE:
        _GRAPH_CACHE.move_to_end(bbox)
        edges, rest = _GRAPH_CACHE[bbox]
        return edges, rest, True

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_osm = _find_cached_osm(bbox, cache_dir)
    from_cache = cached_osm is not None
    if cached_osm:
        data = _slice_osm_to_bbox(_load_osm_index(cached_osm), bbox)
    else:
        fetch_box = _round_outward(bbox, step=0.005)
        min_lon, min_lat, max_lon, max_lat = fetch_box
        query = f"""
        [out:json][timeout:25];
        (
          way["highway"]({min_lat},{min_lon},{max_lat},{max_lon});
          relation["type"="restriction"]({min_lat},{min_lon},{max_lat},{max_lon});
        );
        out body;
        >;
        out skel qt;
        """
        data = _post_overpass(query, timeout=25)
        stem = f"osm_{fetch_box[0]}_{fetch_box[1]}_{fetch_box[2]}_{fetch_box[3]}"
        raw_path = cache_dir / f"{stem}.json"
        raw_path.write_text(json.dumps(data), encoding="utf-8")
        (cache_dir / f"{stem}.meta.json").write_text(
            json.dumps({"bbox": list(fetch_box), "file": raw_path.name}), encoding="utf-8"
        )

    raw_edges, restrictions = convert_osm(data, max_len_m=30.0)
    min_lon, min_lat, max_lon, max_lat = bbox
    edges = [
        e for e in raw_edges
        if min_lon <= (e["coords"][0][0] + e["coords"][1][0]) / 2.0 <= max_lon
        and min_lat <= (e["coords"][0][1] + e["coords"][1][1]) / 2.0 <= max_lat
    ]
    _keep_main_components(edges)
    edges = [
        e for e in edges
        if e["allow_ped"] or e["allow_bike_fwd"] or e["allow_bike_rev"]
        or e["allow_car_fwd"] or e["allow_car_rev"] or e["allow_2w_fwd"] or e["allow_2w_rev"]
    ]
    kept_ids = {e["id"] for e in edges}
    restrictions = [r for r in restrictions if all(eid in kept_ids for eid in r["path"])]

    _GRAPH_CACHE[bbox] = (edges, restrictions)
    if len(_GRAPH_CACHE) > 8:
        _GRAPH_CACHE.popitem(last=False)
    return edges, restrictions, from_cache


def _find_cached_chm(bbox: BBox, cache_dir: Path, pad_deg: float = 0.002) -> Path | None:
    need = (bbox[0] - pad_deg, bbox[1] - pad_deg, bbox[2] + pad_deg, bbox[3] + pad_deg)
    candidates = list(cache_dir.glob("chm_*.tif"))
    shared_clip = cache_dir.parent / "chmv2_clip.tif"
    if shared_clip.exists():
        candidates.insert(0, shared_clip)
    for path in candidates:
        try:
            with rasterio.open(path) as src:
                wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            if _bbox_contains(wgs, need, tol=1e-4):
                return path
        except Exception:
            continue
    return None


def get_corridor_chm(bbox: BBox, cache_dir: Path, pad_deg: float = 0.0025) -> Path:
    """Clip Meta/WRI CHMv2 (~1.19 m) for bbox + shadow margin, merging across quadkeys if needed."""
    cached = _find_cached_chm(bbox, cache_dir, pad_deg=0.002)
    if cached:
        return cached

    cache_dir.mkdir(parents=True, exist_ok=True)
    fetch_box = _round_outward(bbox, step=0.005)
    min_lon = fetch_box[0] - pad_deg
    min_lat = fetch_box[1] - pad_deg
    max_lon = fetch_box[2] + pad_deg
    max_lat = fetch_box[3] + pad_deg

    # Sample the 4 corners to catch corridors straddling Bing zoom-10 quadkey borders.
    qks = sorted({
        bing_quadkey(lat, lon, zoom=10)
        for lat in (min_lat, max_lat)
        for lon in (min_lon, max_lon)
    })
    out_tif = cache_dir / f"chm_{fetch_box[0]}_{fetch_box[1]}_{fetch_box[2]}_{fetch_box[3]}.tif"

    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE=True, VSI_CACHE_SIZE=67108864):
        opened = []
        try:
            for qk in qks:
                url = f"/vsicurl/https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/{qk}.tif"
                opened.append(rasterio.open(url))
            b = transform_bounds("EPSG:4326", opened[0].crs, min_lon, min_lat, max_lon, max_lat)
            if len(opened) == 1:
                src = opened[0]
                win = window_from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                # Read 2x overview (~2.4 m) to cut S3 HTTP transfer 4x while preserving canopy accuracy.
                oh = max(1, int(round(win.height / 2.0)))
                ow = max(1, int(round(win.width / 2.0)))
                arr = src.read(1, window=win, out_shape=(oh, ow), resampling=Resampling.bilinear)
                tf = src.window_transform(win) * src.transform.scale(win.width / ow, win.height / oh)
                profile = src.profile.copy()
            else:
                arr_m, tf = rasterio_merge(opened, bounds=b, res=2.4)
                arr = arr_m[0]
                profile = opened[0].profile.copy()
            profile.update({"height": arr.shape[0], "width": arr.shape[1], "transform": tf, "compress": "lzw"})
            with rasterio.open(out_tif, "w", **profile) as dst:
                dst.write(arr, 1)
        finally:
            for src in opened:
                src.close()
    return out_tif


def _get_aligned_corridor_grids(
    bbox: BBox, chm_tif: Path, dsm_tif: Path | None, pad_deg: float = 0.0022
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, Any]:
    """Load/crop CHM and aligned DSM strictly to bbox (+shadow margin), cached in RAM."""
    key = (chm_tif, dsm_tif, bbox)
    if key in _ALIGNED_GRID_CACHE:
        _ALIGNED_GRID_CACHE.move_to_end(key)
        return _ALIGNED_GRID_CACHE[key]

    with rasterio.open(chm_tif) as src:
        cb = transform_bounds("EPSG:4326", src.crs, bbox[0] - pad_deg, bbox[1] - pad_deg, bbox[2] + pad_deg, bbox[3] + pad_deg)
        win = window_from_bounds(*cb, transform=src.transform).round_offsets().round_lengths()
        # Clamp window inside raster extent
        win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
        chm = src.read(1, window=win).astype(np.float32)
        chm = np.where(np.isfinite(chm), chm, 0.0)
        win_tf = src.window_transform(win)
        ox, oy = float(win_tf.c), float(win_tf.f)
        px_proj = abs(float(win_tf.a))
        raster_crs = src.crs

    if dsm_tif and dsm_tif.exists():
        bldg_h, bldg_presence = read_dsm_aligned(dsm_tif, raster_crs, win_tf, chm.shape[0], chm.shape[1])
        chm = np.where(bldg_presence >= 0.45, 0.0, chm)
        dsm = np.where((bldg_presence >= 0.45) & (bldg_h >= 1.5), bldg_h, 0.0)
    else:
        bldg_presence = np.zeros_like(chm, dtype=np.float32)
        dsm = np.zeros_like(chm, dtype=np.float32)

    val = (chm, dsm, bldg_presence, ox, oy, px_proj, raster_crs)
    _ALIGNED_GRID_CACHE[key] = val
    if len(_ALIGNED_GRID_CACHE) > 6:
        _ALIGNED_GRID_CACHE.popitem(last=False)
    return val


def _to_raster_xy(lons: list[float], lats: list[float], raster_crs: Any) -> tuple[np.ndarray, np.ndarray]:
    if str(raster_crs).upper() in {"EPSG:3857", "3857"}:
        r_m = 6378137.0
        lon_r = np.radians(np.asarray(lons, dtype=np.float64))
        lat_r = np.radians(np.asarray(lats, dtype=np.float64))
        return r_m * lon_r, r_m * np.log(np.tan(np.pi / 4.0 + lat_r / 2.0))
    xs, ys = warp_transform("EPSG:4326", raster_crs, lons, lats)
    return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def score_single_slot(
    edges: list[dict[str, Any]],
    bbox: BBox,
    chm_tif: Path,
    dsm_tif: Path | None,
    dt: datetime,
    mode: Mode,
) -> tuple[dict[int, tuple[int, int | None, int | None, float, float]], float, float]:
    """Compute heat_score + 1-slot building & tree shade for corridor edges."""
    mid_lon = (bbox[0] + bbox[2]) / 2.0
    mid_lat = (bbox[1] + bbox[3]) / 2.0
    elev, azim = sun_position_at(mid_lat, mid_lon, dt)

    chm, dsm, bldg_presence, ox, oy, px_proj, raster_crs = _get_aligned_corridor_grids(bbox, chm_tif, dsm_tif)

    lons = [pt[0] for e in edges for pt in e["coords"]]
    lats = [pt[1] for e in edges for pt in e["coords"]]
    xs, ys = _to_raster_xy(lons, lats, raster_crs)

    pts_list = [_sample_points_on_line([[xs[2 * i], ys[2 * i]], [xs[2 * i + 1], ys[2 * i + 1]]], n=5) for i in range(len(edges))]
    pts_arr = np.vstack(pts_list)

    canopy_frac = _mask_fraction_near_edges(pts_arr, chm, 3.0, ox, oy, px_proj, edge_count=len(edges))
    bldg_frac = _mask_fraction_near_edges(pts_arr, bldg_presence, 0.45, ox, oy, px_proj, edge_count=len(edges))
    for i, e in enumerate(edges):
        e["heat_score"] = _baseline_heat(e["highway"], float(canopy_frac[i]), float(bldg_frac[i]))

    shade_map: dict[int, tuple[int, int | None, int | None, float, float]] = {}
    if elev < 2.0:
        for e in edges:
            shade_map[e["id"]] = (0, None, None, 0.0, 0.0)
        return shade_map, elev, azim

    is_3857 = str(raster_crs).upper() in {"EPSG:3857", "3857"}
    ground_scale = math.cos(math.radians(mid_lat)) if is_3857 else 1.0
    px_ground = px_proj * ground_scale

    pts_ground = (pts_arr - np.array([[ox, oy]])) * ground_scale
    exp = np.empty(len(pts_arr), dtype=np.float32)
    bldg_hit = np.zeros(len(pts_arr), dtype=bool)
    tree_hit = np.zeros(len(pts_arr), dtype=bool)
    chunk_size = 20000
    for s0 in range(0, len(pts_arr), chunk_size):
        s1 = min(s0 + chunk_size, len(pts_arr))
        e_chunk, b_chunk, t_chunk = compute_sun_exposure_grid(
            pts_ground[s0:s1], dsm, chm,
            origin_x=0.0, origin_y=0.0, px_size=px_ground,
            elevation_deg=elev, azimuth_deg=azim, max_dist_m=220.0, step_m=4.0,
            return_components=True,
        )
        exp[s0:s1] = e_chunk
        bldg_hit[s0:s1] = b_chunk
        tree_hit[s0:s1] = t_chunk
    center_vals = np.rint(100.0 * exp.reshape(len(edges), 5).mean(axis=1)).astype(np.int32)
    bldg_edge = bldg_hit.reshape(len(edges), 5).mean(axis=1)
    tree_edge = tree_hit.reshape(len(edges), 5).mean(axis=1)

    # Wide-road left/right curb shade for pedestrians
    lr_indices: list[int] = []
    lr_pts: list[np.ndarray] = []
    if MODE_CONFIGS[mode].use_curb_shade:
        for i, e in enumerate(edges):
            w = float(e.get("width_m") or ((e.get("lanes") or 0) * 3.2))
            if w >= 12.0:
                p0, p1 = [xs[2 * i], ys[2 * i]], [xs[2 * i + 1], ys[2 * i + 1]]
                lr_indices.append(i)
                lr_pts.append(_sample_points_on_line([p0, p1], n=5, offset_m=w / 2.0))
                lr_pts.append(_sample_points_on_line([p0, p1], n=5, offset_m=-w / 2.0))

    lr_map: dict[int, tuple[int, int]] = {}
    if lr_pts:
        lr_ground = (np.vstack(lr_pts) - np.array([[ox, oy]])) * ground_scale
        lr_exp = compute_sun_exposure_grid(
            lr_ground, dsm, chm,
            origin_x=0.0, origin_y=0.0, px_size=px_ground,
            elevation_deg=elev, azimuth_deg=azim, max_dist_m=220.0, step_m=4.0,
        ).reshape(len(lr_indices), 2, 5).mean(axis=2)
        for k, idx in enumerate(lr_indices):
            lr_map[idx] = (int(round(100.0 * float(lr_exp[k, 0]))), int(round(100.0 * float(lr_exp[k, 1]))))

    for i, e in enumerate(edges):
        l_val, r_val = lr_map.get(i, (None, None))
        shade_map[e["id"]] = (int(center_vals[i]), l_val, r_val, round(float(bldg_edge[i]), 2), round(float(tree_edge[i]), 2))
    return shade_map, elev, azim


def _snap_candidates(
    edges: list[dict[str, Any]], pt: tuple[float, float], mode: Mode, label: str, max_snap_m: float = 650.0, k: int = 4
) -> list[int]:
    cfg = MODE_CONFIGS[mode]
    lon, lat = pt
    dists: list[tuple[float, int]] = []
    seen: set[int] = set()
    for e in edges:
        if not (e[cfg.fwd_col] or e[cfg.rev_col]):
            continue
        for vid, coord in ((e["source"], e["coords"][0]), (e["target"], e["coords"][1])):
            if vid in seen:
                continue
            seen.add(vid)
            dists.append((haversine_m(lon, lat, coord[0], coord[1]), vid))
    if not dists:
        raise ValueError(f"No routable streets found for mode '{mode}' in this sector.")
    dists.sort(key=lambda x: x[0])
    within = [vid for d, vid in dists[:k] if d <= max_snap_m]
    if not within:
        raise ValueError(f"{label} is {int(dists[0][0])} m away from the nearest {mode} street.")
    return within


def _snap_vertex(edges: list[dict[str, Any]], pt: tuple[float, float], mode: Mode, label: str, max_snap_m: float = 650.0) -> int:
    return _snap_candidates(edges, pt, mode, label, max_snap_m=max_snap_m, k=1)[0]


def _edge_cost(
    e: dict[str, Any],
    shade: tuple[Any, ...],
    mode: Mode,
    weights: tuple[float, float, float],
    sun_stress: float,
    heat_factor: float,
) -> tuple[float, float]:
    cfg = MODE_CONFIGS[mode]
    speed = max(0.5, float(e.get(cfg.speed_col, 1.35)))
    travel_s = float(e["length_m"]) / speed
    sun_c, sun_l, sun_r = shade[0], shade[1], shade[2]
    raw_sun = min(v for v in (sun_c, sun_l, sun_r) if v is not None) if cfg.use_curb_shade else sun_c
    a, b, c = weights
    mult = 1.0 + a * (raw_sun / 100.0) * sun_stress + b * float(e["heat_score"]) * heat_factor + c * float(e[cfg.traffic_col])
    return travel_s * mult, travel_s


def _solve_shortest_path(
    edges: list[dict[str, Any]],
    shade_map: dict[int, tuple[Any, ...]],
    restrictions: list[dict[str, Any]],
    start_vid: int,
    end_vid: int,
    mode: Mode,
    weights: tuple[float, float, float],
    clear_sky: float,
    heat_factor: float,
    sun_stress: float | None = None,
) -> tuple[dict[str, Any], list[list[float]]]:
    cfg = MODE_CONFIGS[mode]
    eff_sun_stress = clear_sky if sun_stress is None else sun_stress
    banned = {tuple(r["path"]) for r in restrictions if r.get("mode_scope") in ("motor", "all")} if cfg.use_turn_restrictions else set()

    if not banned:
        best_pair: dict[tuple[int, int], tuple[float, dict[str, Any], bool, float]] = {}
        nodes_set: set[int] = set()
        for e in edges:
            u, v = e["source"], e["target"]
            if not (e[cfg.fwd_col] or e[cfg.rev_col]):
                continue
            nodes_set.update((u, v))
            cost, travel_s = _edge_cost(e, shade_map[e["id"]], mode, weights, eff_sun_stress, heat_factor)
            if e[cfg.fwd_col]:
                prev = best_pair.get((u, v))
                if prev is None or cost < prev[0]:
                    best_pair[(u, v)] = (cost, e, True, travel_s)
            if e[cfg.rev_col]:
                prev = best_pair.get((v, u))
                if prev is None or cost < prev[0]:
                    best_pair[(v, u)] = (cost, e, False, travel_s)

        if start_vid not in nodes_set or end_vid not in nodes_set:
            raise ValueError(f"No legal route found for mode '{mode}'.")
        v_list = sorted(nodes_set)
        v_to_idx = {v: i for i, v in enumerate(v_list)}
        rows, cols, vals = [], [], []
        for (u, v), (cost, _, _, _) in best_pair.items():
            rows.append(v_to_idx[u])
            cols.append(v_to_idx[v])
            vals.append(cost)
        mat = csr_matrix((vals, (rows, cols)), shape=(len(v_list), len(v_list)))
        dist, preds = dijkstra(mat, directed=True, indices=v_to_idx[start_vid], return_predecessors=True)
        target_i = v_to_idx[end_vid]
        if not np.isfinite(dist[target_i]):
            raise ValueError(f"No legal route found for mode '{mode}'.")

        step_pairs: list[tuple[int, int]] = []
        cur = target_i
        start_i = v_to_idx[start_vid]
        while cur != start_i:
            prev_i = int(preds[cur])
            if prev_i < 0:
                raise ValueError(f"No legal route found for mode '{mode}'.")
            step_pairs.append((v_list[prev_i], v_list[cur]))
            cur = prev_i
        step_pairs.reverse()
        traversed = [(best_pair[p][1], best_pair[p][2], best_pair[p][3]) for p in step_pairs]
    else:
        # Turn-restricted Dijkstra on (vertex, prev_edge_id) state
        adj: dict[int, list[tuple[int, dict[str, Any], bool, float, float]]] = {}
        for e in edges:
            cost, travel_s = _edge_cost(e, shade_map[e["id"]], mode, weights, eff_sun_stress, heat_factor)
            if e[cfg.fwd_col]:
                adj.setdefault(e["source"], []).append((e["target"], e, True, cost, travel_s))
            if e[cfg.rev_col]:
                adj.setdefault(e["target"], []).append((e["source"], e, False, cost, travel_s))
        pq: list[tuple[float, int, int | None]] = [(0.0, start_vid, None)]
        best_cost: dict[tuple[int, int | None], float] = {(start_vid, None): 0.0}
        parent: dict[tuple[int, int | None], tuple[tuple[int, int | None], dict[str, Any], bool, float]] = {}
        end_state: tuple[int, int | None] | None = None
        while pq:
            d, u, prev_eid = heapq.heappop(pq)
            if d > best_cost.get((u, prev_eid), float("inf")):
                continue
            if u == end_vid:
                end_state = (u, prev_eid)
                break
            for v, e, is_fwd, w_cost, travel_s in adj.get(u, ()):
                if prev_eid is not None and (prev_eid, e["id"]) in banned:
                    continue
                st = (v, e["id"])
                nd = d + w_cost
                if nd < best_cost.get(st, float("inf")):
                    best_cost[st] = nd
                    parent[st] = ((u, prev_eid), e, is_fwd, travel_s)
                    heapq.heappush(pq, (nd, v, e["id"]))
        if end_state is None:
            raise ValueError(f"No legal route found for mode '{mode}'.")
        traversed = []
        st = end_state
        while st in parent:
            pst, e, is_fwd, travel_s = parent[st]
            traversed.append((e, is_fwd, travel_s))
            st = pst
        traversed.reverse()

    ordered_rows: list[dict[str, Any]] = []
    coords: list[list[float]] = []
    for e, is_fwd, travel_s in traversed:
        sh = shade_map[e["id"]]
        sun_c, sun_l, sun_r = sh[0], sh[1], sh[2]
        bldg_s = float(sh[3]) if len(sh) > 3 else 0.0
        tree_s = float(sh[4]) if len(sh) > 4 else 0.0
        ordered_rows.append({
            "id": e["id"],
            "length_m": float(e["length_m"]),
            "travel_s": travel_s,
            "heat_score": float(e["heat_score"]),
            "traffic_score": float(e[cfg.traffic_col]),
            "sun_exposure": sun_c,
            "sun_left": sun_l,
            "sun_right": sun_r,
            "bldg_shade": bldg_s,
            "tree_shade": tree_s,
        })
        seg = e["coords"] if is_fwd else [e["coords"][1], e["coords"][0]]
        if coords and coords[-1] == seg[0]:
            coords.extend(seg[1:])
        else:
            coords.extend(seg)

    return summarize_route(ordered_rows, clear_sky=clear_sky, use_curb_shade=cfg.use_curb_shade), coords


def _build_corridor_heat_geojson(edges: list[dict[str, Any]], bbox: BBox) -> dict[str, Any]:
    min_lon, min_lat, max_lon, max_lat = bbox
    nx, ny = 10, 10
    dlon, dlat = (max_lon - min_lon) / nx, (max_lat - min_lat) / ny
    buckets: dict[tuple[int, int], list[float]] = {}
    for e in edges:
        mx = (e["coords"][0][0] + e["coords"][1][0]) / 2.0
        my = (e["coords"][0][1] + e["coords"][1][1]) / 2.0
        ix = min(nx - 1, max(0, int((mx - min_lon) / max(dlon, 1e-9))))
        iy = min(ny - 1, max(0, int((my - min_lat) / max(dlat, 1e-9))))
        buckets.setdefault((ix, iy), []).append(float(e["heat_score"]))

    features = []
    for (ix, iy), vals in buckets.items():
        x0, y0 = min_lon + ix * dlon, min_lat + iy * dlat
        x1, y1 = x0 + dlon, y0 + dlat
        features.append({
            "type": "Feature",
            "properties": {"heat_score": round(sum(vals) / len(vals), 2)},
            "geometry": {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]},
        })
    return {"type": "FeatureCollection", "features": features}


def run_corridor_pipeline(
    origin: tuple[float, float],
    dest: tuple[float, float],
    mode: Mode,
    preset: Preset,
    dt: datetime,
    clear_sky: float,
    heat_factor: float,
    weather: dict[str, Any],
    cache_dir: Path,
    max_trip_km: float = 8.0,
    detour_cap_ratio: float = 1.35,
    on_progress: ProgressCb | None = None,
) -> dict[str, Any]:
    """Execute the 5-step on-demand A->B corridor pipeline."""
    emit = on_progress or (lambda _s, _t, _m: None)

    emit(1, 5, "Validating trip distance (max 8 km) and building corridor sector...")
    bbox, trip_km = compute_corridor_bbox(origin, dest, max_trip_km=max_trip_km)

    emit(2, 5, "Loading OpenStreetMap streets & turn rules for corridor...")
    edges, restrictions, osm_cached = get_corridor_network(bbox, cache_dir)

    emit(3, 5, "Fetching Meta/WRI CHMv2 trees & Google Open Buildings 2.5D heights...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_chm = pool.submit(get_corridor_chm, bbox, cache_dir)
        f_dsm = pool.submit(get_corridor_dsm, bbox, cache_dir)
        chm_tif = f_chm.result()
        dsm_tif, building_source = f_dsm.result()

    emit(4, 5, "Ray-marching building + tree shadows & apparent heat...")
    shade_map, elev, azim = score_single_slot(edges, bbox, chm_tif, dsm_tif, dt, mode)

    emit(5, 5, f"Computing Fastest vs Most Comfortable {mode} routes...")
    start_cands = _snap_candidates(edges, origin, mode, "Start point")
    end_cands = _snap_candidates(edges, dest, mode, "Destination")

    sun_stress = compute_sun_stress(clear_sky, heat_factor)
    start_vid = end_vid = None
    fast_sum = fast_coords = None
    last_err: Exception | None = None
    for sv in start_cands:
        for ev in end_cands:
            if sv == ev:
                continue
            try:
                fast_sum, fast_coords = _solve_shortest_path(
                    edges, shade_map, restrictions, sv, ev, mode, (0.0, 0.0, 0.0), clear_sky, heat_factor, sun_stress
                )
                start_vid, end_vid = sv, ev
                break
            except ValueError as exc:
                last_err = exc
        if start_vid is not None:
            break
    if fast_sum is None or fast_coords is None or start_vid is None or end_vid is None:
        if start_cands[0] == end_cands[0]:
            raise ValueError("Start and destination snap to the same intersection — pick two points further apart.")
        raise (last_err or ValueError(f"No legal route found for mode '{mode}'."))

    # Adaptive Pareto search across weight scales [1.0, 0.65, 0.35] within 1.35x time budget.
    candidates: list[tuple[dict[str, Any], list[list[float]]]] = []
    for scale in (1.0, 0.65, 0.35):
        w = preset_weights(mode, preset, scale=scale)
        c_sum, c_coords = _solve_shortest_path(
            edges, shade_map, restrictions, start_vid, end_vid, mode, w, clear_sky, heat_factor, sun_stress
        )
        candidates.append((c_sum, c_coords))
        if fast_sum["duration_s"] <= 0 or c_sum["duration_s"] <= fast_sum["duration_s"] * detour_cap_ratio:
            break

    chosen_sum, same_route, cap_triggered = select_comfortable_route(
        fast_sum, [c[0] for c in candidates], cap_ratio=detour_cap_ratio, enforce_benefit=True
    )
    if same_route:
        chosen_coords = fast_coords
    else:
        chosen_coords = next((c[1] for c in candidates if c[0]["edge_ids"] == chosen_sum["edge_ids"]), candidates[0][1])

    explanation = build_route_explanation(fast_sum, chosen_sum, building_source, same_route, cap_triggered)

    shade_features = [
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": e["coords"]},
            "properties": {
                "sun_exposure": shade_map[e["id"]][0],
                "bldg_shade": shade_map[e["id"]][3],
                "tree_shade": shade_map[e["id"]][4],
            },
        }
        for e in edges
    ]

    return {
        "mode": mode,
        "preset": preset,
        "departure_time": dt.isoformat(),
        "trip_straight_km": round(trip_km, 2),
        "corridor_bbox": list(bbox),
        "corridor_edges": len(edges),
        "osm_from_cache": osm_cached,
        "building_source": building_source,
        "solar_elevation_deg": round(elev, 1),
        "solar_azimuth_deg": round(azim, 1),
        "clear_sky_factor": round(clear_sky, 2),
        "heat_factor": round(heat_factor, 2),
        "weather": weather,
        "same_route": same_route,
        "detour_cap_triggered": cap_triggered,
        "explanation": explanation,
        "fastest": {**fast_sum, "geometry": {"type": "LineString", "coordinates": fast_coords}},
        "comfortable": {**chosen_sum, "geometry": {"type": "LineString", "coordinates": chosen_coords}},
        "shade_geojson": {"type": "FeatureCollection", "features": shade_features},
        "heat_geojson": _build_corridor_heat_geojson(edges, bbox),
    }
