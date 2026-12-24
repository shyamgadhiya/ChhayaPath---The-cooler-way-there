"""Precompute edge sun exposure (0-100) from DSM + building-masked CHM (or external SOLWEIG raster)."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from solar import GROUP_REPRESENTATIVE_DATE, sun_positions_for_group


def _sample_points_on_line(coords: Sequence[Sequence[float]], n: int = 5, offset_m: float = 0.0) -> np.ndarray:
    """Return (n, 2) array of (x, y) sample points along a 2-point or polyline segment in projected meters."""
    p0 = np.array(coords[0], dtype=np.float64)
    p1 = np.array(coords[-1], dtype=np.float64)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    ts = np.linspace(0.1, 0.9, n)[:, None]
    pts = p0 + ts * vec
    if offset_m != 0.0 and length > 0.0:
        normal = np.array([-vec[1] / length, vec[0] / length])
        pts = pts + offset_m * normal
    return pts


def compute_sun_exposure_grid(
    pts_xy: np.ndarray,
    dsm: np.ndarray,
    chm: np.ndarray | None,
    origin_x: float,
    origin_y: float,
    px_size: float,
    elevation_deg: float,
    azimuth_deg: float,
    max_dist_m: float = 250.0,
    step_m: float = 2.0,
    tree_transmissivity: float = 0.25,
    trunk_ratio: float = 0.35,
    eye_height_m: float = 1.5,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized 2.5D ray-march along sun direction for sample points (M, 2).
    origin_x/origin_y = top-left pixel corner; north-up raster (row decreases as y increases).
    Returns sun_exposure in [0.0, 1.0] per point (0 = solid shade, 1 = full sun),
    or (exposure, bldg_shaded, tree_shaded) when return_components=True.
    """
    if elevation_deg <= 0.0:
        zeros = np.zeros(len(pts_xy), dtype=np.float32)
        if return_components:
            false_arr = np.zeros(len(pts_xy), dtype=bool)
            return zeros, false_arr, false_arr
        return zeros

    az_rad = math.radians(azimuth_deg)
    # Meteorological/pvlib azimuth: 0 = North, 90 = East (clockwise). Step toward the sun.
    dx = np.float32(math.sin(az_rad))
    dy = np.float32(math.cos(az_rad))
    tan_el = np.float32(math.tan(math.radians(elevation_deg)))
    dists = np.arange(step_m, max_dist_m + step_m * 0.5, step_m, dtype=np.float32)

    rows_h, cols_w = dsm.shape
    inv_px = np.float32(1.0 / px_size)
    pts32 = pts_xy.astype(np.float32, copy=False)
    rx = pts32[:, 0:1] + dists[None, :] * dx
    ry = pts32[:, 1:2] + dists[None, :] * dy
    cols = np.floor((rx - np.float32(origin_x)) * inv_px).astype(np.int32)
    rows = np.floor((np.float32(origin_y) - ry) * inv_px).astype(np.int32)
    inside = (rows >= 0) & (rows < rows_h) & (cols >= 0) & (cols < cols_w)
    safe_r = np.clip(rows, 0, rows_h - 1)
    safe_c = np.clip(cols, 0, cols_w - 1)

    # Ray height relative to ground at each sample point (DSM heights assumed relative to ground).
    ray_z = np.float32(eye_height_m) + dists[None, :] * tan_el
    bldg_shaded = (inside & (dsm[safe_r, safe_c] >= ray_z)).any(axis=1)
    exposure = np.where(bldg_shaded, 0.0, 1.0).astype(np.float32)

    tree_shaded = np.zeros(len(pts_xy), dtype=bool)
    if chm is not None:
        canopy_top = chm[safe_r, safe_c]
        canopy_base = canopy_top * trunk_ratio
        # Partial attenuation only when ray intersects crown above trunk clearance.
        tree_hit = (inside & (canopy_top > 0.5) & (ray_z >= canopy_base) & (ray_z <= canopy_top)).any(axis=1)
        tree_shaded = (~bldg_shaded) & tree_hit
        exposure = np.where(tree_hit, exposure * tree_transmissivity, exposure)

    if return_components:
        return exposure, bldg_shaded, tree_shaded
    return exposure


def _load_raster(path: str) -> tuple[np.ndarray, float, float, float]:
    import rasterio

    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        arr = np.where(np.isfinite(arr), arr, 0.0)
        return arr, float(src.transform.c), float(src.transform.f), abs(float(src.transform.a))


def score_from_rasters(
    edges_geojson: str,
    dsm_path: str,
    chm_path: str | None,
    buildings_mask_path: str | None,
    tz_name: str,
    out_csv: str,
    tree_transmissivity: float = 0.25,
) -> None:
    dsm, ox, oy, px = _load_raster(dsm_path)
    chm = None
    if chm_path:
        chm, _, _, _ = _load_raster(chm_path)
        if chm.shape != dsm.shape:
            raise ValueError("CHM raster must match DSM shape and grid alignment")
        if buildings_mask_path:
            bmask, _, _, _ = _load_raster(buildings_mask_path)
            if bmask.shape != dsm.shape:
                raise ValueError("buildings mask must match DSM shape")
            # Zero out CHM over buildings to remove DINOv3 rooftop/edge artifacts.
            chm = np.where(bmask > 0, 0.0, chm)

    fc = json.loads(Path(edges_geojson).read_text(encoding="utf-8"))
    features = fc["features"]
    if not features:
        raise ValueError("No edge features found")

    all_pts = []
    meta = []
    for feat in features:
        props = feat["properties"]
        coords = feat["geometry"]["coordinates"]
        center_pts = _sample_points_on_line(coords, n=5)
        start_c = len(all_pts)
        all_pts.extend(center_pts)
        width = float(props.get("width_m") or ((props.get("lanes") or 0) * 3.2))
        has_lr = width >= 12.0
        start_l = start_r = None
        if has_lr:
            start_l = len(all_pts)
            all_pts.extend(_sample_points_on_line(coords, n=5, offset_m=width / 2.0))
            start_r = len(all_pts)
            all_pts.extend(_sample_points_on_line(coords, n=5, offset_m=-width / 2.0))
        meta.append((props["id"], start_c, start_l, start_r))

    pts_arr = np.array(all_pts, dtype=np.float64)
    mid_x = float(pts_arr[:, 0].mean())
    mid_y = float(pts_arr[:, 1].mean())
    # Expects projected meters CRS matching DSM; if values look like lon/lat, fail loudly.
    if abs(mid_x) <= 180 and abs(mid_y) <= 90:
        raise ValueError("score_shade expects edges_geojson reprojected to the same metric CRS (UTM) as the DSM.")

    # Convert raster center back to lat/lon for pvlib solar position.
    import rasterio
    from rasterio.warp import transform as warp_transform

    with rasterio.open(dsm_path) as src:
        lons, lats = warp_transform(src.crs, "EPSG:4326", [mid_x], [mid_y])
    lat, lon = float(lats[0]), float(lons[0])

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["edge_id", "month_group", "slot_idx", "sun_exposure", "sun_left", "sun_right"])
        for mg in sorted(GROUP_REPRESENTATIVE_DATE):
            for slot_idx, elev, azim in sun_positions_for_group(lat, lon, tz_name, mg):
                exp = compute_sun_exposure_grid(
                    pts_arr,
                    dsm,
                    chm,
                    origin_x=ox,
                    origin_y=oy,
                    px_size=px,
                    elevation_deg=elev,
                    azimuth_deg=azim,
                    tree_transmissivity=tree_transmissivity,
                )
                for eid, sc, sl, sr in meta:
                    center_pct = int(round(100 * float(exp[sc : sc + 5].mean())))
                    left_pct = "" if sl is None else int(round(100 * float(exp[sl : sl + 5].mean())))
                    right_pct = "" if sr is None else int(round(100 * float(exp[sr : sr + 5].mean())))
                    writer.writerow([eid, mg, slot_idx, center_pct, left_pct, right_pct])


def main() -> None:
    parser = argparse.ArgumentParser(description="Score precomputed edge shade across 7 solstice-symmetric month groups")
    parser.add_argument("--edges", required=True, help="Projected (UTM) edges GeoJSON matching DSM CRS")
    parser.add_argument("--dsm", required=True, help="Building DSM GeoTIFF (heights above ground, meters)")
    parser.add_argument("--chm", help="Meta/WRI CHMv2 GeoTIFF aligned to DSM")
    parser.add_argument("--buildings-mask", help="Optional binary building footprint mask aligned to DSM")
    parser.add_argument("--tz", default="Asia/Kolkata")
    parser.add_argument("--tree-transmissivity", type=float, default=0.25)
    parser.add_argument("--out", default="data/edge_shade.csv")
    args = parser.parse_args()

    score_from_rasters(
        edges_geojson=args.edges,
        dsm_path=args.dsm,
        chm_path=args.chm,
        buildings_mask_path=args.buildings_mask,
        tz_name=args.tz,
        out_csv=args.out,
        tree_transmissivity=args.tree_transmissivity,
    )
    print(f"Wrote shade scores to {args.out}")


if __name__ == "__main__":
    main()
