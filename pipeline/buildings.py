"""Stream & cache Google Open Buildings 2.5D Temporal V1 (2023) heights (CC BY 4.0 / ODbL v1.0)."""

from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import from_bounds as window_from_bounds

GCS_LIST_URL = "https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o"
GCS_BASE_URL = "https://storage.googleapis.com/open-buildings-temporal-data/"
BBox = tuple[float, float, float, float]


def utm_epsg_for_point(lon: float, lat: float) -> int:
    zone = int((lon + 180.0) // 6.0) + 1
    return (32600 if lat >= 0.0 else 32700) + zone


def _load_utm_2023_tiles(epsg: int, cache_dir: Path) -> list[dict[str, Any]]:
    """Fetch and cache 2023 COG tile spatial index for a UTM zone from public GCS manifests."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    idx_path = cache_dir / f"ob25d_EPSG_{epsg}_2023.json"
    if idx_path.exists():
        return json.loads(idx_path.read_text(encoding="utf-8"))

    manifest_names: list[str] = []
    page_token: str | None = None
    marker = f"EPSG_{epsg}_2023_"
    while True:
        params: dict[str, Any] = {"prefix": "v1/manifests/", "maxResults": 1000}
        if page_token:
            params["pageToken"] = page_token
        resp = requests.get(GCS_LIST_URL, params=params, timeout=15)
        resp.raise_for_status()
        payload = resp.json()
        manifest_names.extend(item["name"] for item in payload.get("items", []) if marker in item["name"])
        page_token = payload.get('nextPageToken')
        if not page_token:
            break

    tiles: list[dict[str, Any]] = []
    for name in manifest_names:
        m = requests.get(GCS_BASE_URL + name, timeout=20).json()
        uri_prefix = str(m.get("uriPrefix", "")).replace("gs://open-buildings-temporal-data/", GCS_BASE_URL)
        for src in m.get("tilesets", [{}])[0].get("sources", []):
            tf = src["affineTransform"]
            dim = src["dimensions"]
            x0, y1 = float(tf["translateX"]), float(tf["translateY"])
            x1 = x0 + float(dim["width"]) * float(tf["scaleX"])
            y0 = y1 + float(dim["height"]) * float(tf["scaleY"])
            for rel_uri in src.get("uris", []):
                tiles.append({
                    "url": uri_prefix + rel_uri,
                    "bounds": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)],
                })

    idx_path.write_text(json.dumps(tiles), encoding="utf-8")
    return tiles


def _round_outward(bbox: BBox, step: float = 0.005) -> BBox:
    return (
        round(math.floor(bbox[0] / step) * step, 4),
        round(math.floor(bbox[1] / step) * step, 4),
        round(math.ceil(bbox[2] / step) * step, 4),
        round(math.ceil(bbox[3] / step) * step, 4),
    )


def _find_cached_dsm(bbox: BBox, cache_dir: Path, pad_deg: float = 0.002) -> Path | None:
    need = (bbox[0] - pad_deg, bbox[1] - pad_deg, bbox[2] + pad_deg, bbox[3] + pad_deg)
    for path in cache_dir.glob("dsm_*.tif"):
        try:
            with rasterio.open(path) as src:
                wgs = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
            if wgs[0] <= need[0] and wgs[1] <= need[1] and wgs[2] >= need[2] and wgs[3] >= need[3]:
                return path
        except Exception:
            continue
    return None


def _read_single_ob_tile(url: str, tile_bounds: list[float], ub: tuple[float, float, float, float]) -> tuple[np.ndarray, Any, Any] | None:
    """Read only the overlapping ~4 m overview window (8x downsample of 0.5 m COG) over HTTP."""
    clip_b = (max(ub[0], tile_bounds[0]), max(ub[1], tile_bounds[1]), min(ub[2], tile_bounds[2]), min(ub[3], tile_bounds[3]))
    if clip_b[0] >= clip_b[2] or clip_b[1] >= clip_b[3]:
        return None
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", VSI_CACHE=True, VSI_CACHE_SIZE=67108864):
        with rasterio.open("/vsicurl/" + url) as src:
            win = window_from_bounds(*clip_b, transform=src.transform).round_offsets().round_lengths()
            # Effective resolution of Open Buildings 2.5D is 4 m; 8x overview (4 m) cuts HTTP bytes 64x vs 0.5 m.
            oh = max(1, int(round(win.height / 8.0)))
            ow = max(1, int(round(win.width / 8.0)))
            arr = src.read([2, 3], window=win, out_shape=(2, oh, ow), resampling=Resampling.bilinear)
            src_tf = src.window_transform(win) * src.transform.scale(win.width / ow, win.height / oh)
            return arr, src_tf, src.crs


def get_corridor_dsm(
    bbox: BBox,
    cache_dir: Path,
    target_crs: str = "EPSG:3857",
    pad_deg: float = 0.0025,
) -> tuple[Path | None, str]:
    """
    Fetch (or reuse cached) Google Open Buildings 2.5D (2023) height + presence raster
    aligned to target_crs at ~2.5 m resolution. Returns (path, source_tag).
    """
    cached = _find_cached_dsm(bbox, cache_dir, pad_deg=0.002)
    if cached:
        return cached, "open_buildings_2.5d_2023"

    mid_lon = (bbox[0] + bbox[2]) / 2.0
    mid_lat = (bbox[1] + bbox[3]) / 2.0
    epsg = utm_epsg_for_point(mid_lon, mid_lat)
    try:
        tiles = _load_utm_2023_tiles(epsg, cache_dir)
    except Exception:
        return None, "none"
    if not tiles:
        return None, "none"

    fetch_box = _round_outward(bbox, step=0.005)
    min_lon = fetch_box[0] - pad_deg
    min_lat = fetch_box[1] - pad_deg
    max_lon = fetch_box[2] + pad_deg
    max_lat = fetch_box[3] + pad_deg

    utm_crs = f"EPSG:{epsg}"
    ub = transform_bounds("EPSG:4326", utm_crs, min_lon, min_lat, max_lon, max_lat)
    matching = [
        t for t in tiles
        if t["bounds"][2] >= ub[0] and t["bounds"][0] <= ub[2]
        and t["bounds"][3] >= ub[1] and t["bounds"][1] <= ub[3]
    ]
    if not matching:
        return None, "none"

    with ThreadPoolExecutor(max_workers=min(4, len(matching))) as pool:
        parts = [p for p in pool.map(lambda t: _read_single_ob_tile(t["url"], t["bounds"], ub), matching) if p is not None]
    if not parts:
        return None, "none"

    dst_b = transform_bounds("EPSG:4326", target_crs, min_lon, min_lat, max_lon, max_lat)
    dst_res = 2.5
    dst_w = max(1, int(math.ceil((dst_b[2] - dst_b[0]) / dst_res)))
    dst_h = max(1, int(math.ceil((dst_b[3] - dst_b[1]) / dst_res)))
    dst_tf = from_bounds(dst_b[0], dst_b[1], dst_b[2], dst_b[3], dst_w, dst_h)
    dst_arr = np.zeros((2, dst_h, dst_w), dtype=np.float32)

    for arr, src_tf, src_crs in parts:
        arr = np.where((arr == -99.0) | (~np.isfinite(arr)), 0.0, arr).astype(np.float32)
        for b_idx in range(2):
            tmp = np.zeros((dst_h, dst_w), dtype=np.float32)
            reproject(
                source=arr[b_idx],
                destination=tmp,
                src_transform=src_tf,
                src_crs=src_crs,
                dst_transform=dst_tf,
                dst_crs=target_crs,
                resampling=Resampling.bilinear,
            )
            dst_arr[b_idx] = np.maximum(dst_arr[b_idx], tmp)

    out_tif = cache_dir / f"dsm_{fetch_box[0]}_{fetch_box[1]}_{fetch_box[2]}_{fetch_box[3]}.tif"
    with rasterio.open(
        out_tif, "w",
        driver="GTiff", height=dst_h, width=dst_w, count=2, dtype="float32",
        crs=target_crs, transform=dst_tf, compress="lzw", nodata=0.0,
    ) as dst:
        dst.write(dst_arr)
    return out_tif, "open_buildings_2.5d_2023"


def read_dsm_aligned(dsm_tif: Path, target_crs: Any, target_tf: Any, target_h: int, target_w: int) -> tuple[np.ndarray, np.ndarray]:
    """Read (height_m, presence) from cached DSM TIFF reprojected onto the target corridor window."""
    height = np.zeros((target_h, target_w), dtype=np.float32)
    presence = np.zeros((target_h, target_w), dtype=np.float32)
    with rasterio.open(dsm_tif) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=height,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=target_tf,
            dst_crs=target_crs,
            resampling=Resampling.bilinear,
        )
        reproject(
            source=rasterio.band(src, 2),
            destination=presence,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=target_tf,
            dst_crs=target_crs,
            resampling=Resampling.bilinear,
        )
    height = np.where(np.isfinite(height), np.maximum(0.0, height), 0.0)
    presence = np.where(np.isfinite(presence), np.clip(presence, 0.0, 1.0), 0.0)
    return height, presence
