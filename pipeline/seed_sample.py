"""Seed a deterministic 600 m x 600 m sample neighborhood into PostGIS for instant E2E testing."""

from __future__ import annotations

import argparse
import math
from typing import Any

from solar import GROUP_REPRESENTATIVE_DATE

# Sample 5x5 street grid anchored at 72.5700, 23.0200 (150 m blocks => 600 m x 600 m)
BASE_LON = 72.5700
BASE_LAT = 23.0200
STEP_M = 150.0
M_PER_DEG_LAT = 111320.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(BASE_LAT))


def _xy_to_lonlat(x_m: float, y_m: float) -> tuple[float, float]:
    return (round(BASE_LON + x_m / M_PER_DEG_LON, 7), round(BASE_LAT + y_m / M_PER_DEG_LAT, 7))


def build_sample_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[int, int, int, int, int | None, int | None]], list[dict[str, Any]]]:
    """Generate edges, turn restrictions, shade rows, and heat_grid cells in memory."""
    edges: list[dict[str, Any]] = []
    node_id = lambda gx, gy: gy * 5 + gx + 1  # 1..25
    edge_lookup: dict[tuple[str, int, int], int] = {}
    eid = 1

    # Horizontal streets (gy = 0..4), Vertical streets (gx = 0..4)
    # gy=0: exposed south arterial; gy=2: tree-lined shady avenue; gx=0: west shaded canyon; gx=4: east arterial
    # gx=2: one-way northbound for cars with bike contraflow
    for gy in range(5):
        for gx in range(4):
            s, t = node_id(gx, gy), node_id(gx + 1, gy)
            x0, y0 = gx * STEP_M, gy * STEP_M
            x1, y1 = (gx + 1) * STEP_M, gy * STEP_M
            is_arterial = gy in (0, 4)
            is_tree_ave = gy == 2
            edges.append({
                "id": eid,
                "osm_way_id": 100 + gy,
                "seq_idx": gx,
                "name": "South Arterial" if gy == 0 else "North Arterial" if gy == 4 else "Canopy Avenue" if is_tree_ave else f"Cross St {gy}",
                "highway": "primary" if is_arterial else "residential",
                "source": s,
                "target": t,
                "length_m": STEP_M,
                "lanes": 4 if is_arterial else 2,
                "width_m": 16.0 if is_arterial else 7.0,
                "maxspeed_kmh": 50.0 if is_arterial else 25.0,
                "sidewalk": "both" if is_arterial else None,
                "cycleway": "track" if is_tree_ave else None,
                "allow_ped": True,
                "allow_bike_fwd": True,
                "allow_bike_rev": True,
                "allow_car_fwd": True,
                "allow_car_rev": True,
                "allow_2w_fwd": True,
                "allow_2w_rev": True,
                "speed_ped_mps": 1.35,
                "speed_bike_mps": 4.4 if is_tree_ave else 4.0,
                "speed_car_mps": 11.0 if is_arterial else 6.0,
                "speed_2w_mps": 9.5 if is_arterial else 6.0,
                "heat_score": 0.90 if is_arterial else 0.20 if is_tree_ave else 0.50,
                "traffic_ped": 0.85 if is_arterial else 0.10 if is_tree_ave else 0.30,
                "traffic_bike": 0.85 if is_arterial else 0.08 if is_tree_ave else 0.25,
                "traffic_motor": 0.80 if is_arterial else 0.20 if is_tree_ave else 0.30,
                "coords": [_xy_to_lonlat(x0, y0), _xy_to_lonlat(x1, y1)],
                "_kind": "arterial" if is_arterial else "tree" if is_tree_ave else "mixed",
                "_orient": "h",
            })
            edge_lookup[("h", gx, gy)] = eid
            eid += 1

    for gx in range(5):
        for gy in range(4):
            s, t = node_id(gx, gy), node_id(gx, gy + 1)
            x0, y0 = gx * STEP_M, gy * STEP_M
            x1, y1 = gx * STEP_M, (gy + 1) * STEP_M
            is_arterial = gx == 4
            is_canyon = gx == 0
            is_oneway = gx == 2
            is_tree_link = gx == 1
            edges.append({
                "id": eid,
                "osm_way_id": 200 + gx,
                "seq_idx": gy,
                "name": "East Ring Rd" if is_arterial else "West Canyon St" if is_canyon else "One-Way Market" if is_oneway else "Green Lane" if is_tree_link else f"Link St {gx}",
                "highway": "primary" if is_arterial else "residential",
                "source": s,
                "target": t,
                "length_m": STEP_M,
                "lanes": 4 if is_arterial else 2,
                "width_m": 16.0 if is_arterial else 6.0,
                "maxspeed_kmh": 50.0 if is_arterial else 25.0,
                "sidewalk": "both" if is_arterial else None,
                "cycleway": "track" if is_tree_link else "opposite_lane" if is_oneway else None,
                "allow_ped": True,
                "allow_bike_fwd": True,
                "allow_bike_rev": True,
                "allow_car_fwd": True,
                "allow_car_rev": not is_oneway,
                "allow_2w_fwd": True,
                "allow_2w_rev": not is_oneway,
                "speed_ped_mps": 1.35,
                "speed_bike_mps": 4.2,
                "speed_car_mps": 11.0 if is_arterial else 6.0,
                "speed_2w_mps": 9.5 if is_arterial else 6.0,
                "heat_score": 0.90 if is_arterial else 0.25 if (is_tree_link or is_canyon) else 0.55,
                "traffic_ped": 0.85 if is_arterial else 0.12 if is_tree_link else 0.35,
                "traffic_bike": 0.85 if is_arterial else 0.10 if is_tree_link else 0.35,
                "traffic_motor": 0.80 if is_arterial else 0.25 if is_tree_link else 0.40,
                "coords": [_xy_to_lonlat(x0, y0), _xy_to_lonlat(x1, y1)],
                "_kind": "arterial" if is_arterial else "tree" if is_tree_link else "canyon" if is_canyon else "mixed",
                "_orient": "v",
            })
            edge_lookup[("v", gx, gy)] = eid
            eid += 1

    # No left turn for motor vehicles from South Arterial (h,0,0) onto Green Lane (v,1,0)
    restrictions = [{
        "mode_scope": "motor",
        "path": [edge_lookup[("h", 0, 0)], edge_lookup[("v", 1, 0)]],
        "cost": 1_000_000_000.0,
        "note": "sample:no_left_turn_arterial_to_green_lane",
    }]

    # Precomputed daylight shade slots (06:00-19:00 => slot_idx 12..38) for all 7 month groups
    shade_rows: list[tuple[int, int, int, int, int | None, int | None]] = []
    for mg in sorted(GROUP_REPRESENTATIVE_DATE):
        # Slightly harsher midday sun in summer months (4,5,6)
        summer_bump = 10 if mg in (4, 5, 6) else 0
        for slot_idx in range(12, 39):
            hour = slot_idx / 2.0
            # Diurnal bell peaking at 12:30
            sun_height = max(0.0, math.sin(math.pi * (hour - 6.0) / 13.0))
            for e in edges:
                kind = e["_kind"]
                if kind == "tree":
                    sun = int(round(15 + 18 * sun_height + summer_bump * 0.4))
                    sl = sr = None
                elif kind == "canyon":
                    # Tall buildings shade west street strongly in morning & afternoon, partial leak at solar noon
                    sun = int(round(12 + 45 * (sun_height ** 3)))
                    sl = sr = None
                elif kind == "arterial":
                    sun = int(round(75 + 20 * sun_height))
                    # Wide arterial: one curb stays cooler in morning vs afternoon
                    if hour < 12.0:
                        sl, sr = max(25, sun - 40), min(100, sun + 5)
                    elif hour > 13.5:
                        sl, sr = min(100, sun + 5), max(25, sun - 40)
                    else:
                        sl = sr = sun
                else:
                    sun = int(round(45 + 35 * sun_height + summer_bump * 0.5))
                    sl = sr = None
                shade_rows.append((e["id"], mg, slot_idx, min(100, max(0, sun)), sl, sr))

    # 4x4 heat_grid cells matching neighborhood thermal zones
    heat_cells: list[dict[str, Any]] = []
    for cy in range(4):
        for cx in range(4):
            x0, y0 = cx * STEP_M, cy * STEP_M
            x1, y1 = (cx + 1) * STEP_M, (cy + 1) * STEP_M
            score = 0.85 if (cx == 3 or cy in (0, 3)) else 0.25 if (cx == 1 or cy == 2) else 0.45
            heat_cells.append({
                "season": "summer",
                "heat_score": score,
                "source": "sample_synthetic",
                "ring": [
                    _xy_to_lonlat(x0, y0),
                    _xy_to_lonlat(x1, y0),
                    _xy_to_lonlat(x1, y1),
                    _xy_to_lonlat(x0, y1),
                    _xy_to_lonlat(x0, y0),
                ],
            })

    return edges, restrictions, shade_rows, heat_cells


def seed_postgres(database_url: str) -> None:
    import psycopg

    edges, restrictions, shade_rows, heat_cells = build_sample_data()
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE edge_shade, turn_restrictions, traffic_observations, heat_grid, edges RESTART IDENTITY CASCADE")
            for e in edges:
                (x0, y0), (x1, y1) = e["coords"]
                wkt = f"LINESTRING({x0} {y0}, {x1} {y1})"
                cur.execute(
                    """
                    INSERT INTO edges (
                        id, osm_way_id, seq_idx, name, highway, source, target, length_m,
                        lanes, width_m, maxspeed_kmh, sidewalk, cycleway,
                        allow_ped, allow_bike_fwd, allow_bike_rev,
                        allow_car_fwd, allow_car_rev, allow_2w_fwd, allow_2w_rev,
                        speed_ped_mps, speed_bike_mps, speed_car_mps, speed_2w_mps,
                        heat_score, traffic_ped, traffic_bike, traffic_motor, geom
                    ) VALUES (
                        %s,%s,%s,%s,%s,%s,%s,%s,
                        %s,%s,%s,%s,%s,
                        %s,%s,%s,
                        %s,%s,%s,%s,
                        %s,%s,%s,%s,
                        %s,%s,%s,%s, ST_GeomFromText(%s, 4326)
                    )
                    """,
                    (
                        e["id"], e["osm_way_id"], e["seq_idx"], e["name"], e["highway"],
                        e["source"], e["target"], e["length_m"],
                        e["lanes"], e["width_m"], e["maxspeed_kmh"], e["sidewalk"], e["cycleway"],
                        e["allow_ped"], e["allow_bike_fwd"], e["allow_bike_rev"],
                        e["allow_car_fwd"], e["allow_car_rev"], e["allow_2w_fwd"], e["allow_2w_rev"],
                        e["speed_ped_mps"], e["speed_bike_mps"], e["speed_car_mps"], e["speed_2w_mps"],
                        e["heat_score"], e["traffic_ped"], e["traffic_bike"], e["traffic_motor"], wkt,
                    ),
                )
            cur.execute("SELECT setval('edges_id_seq', (SELECT MAX(id) FROM edges))")

            with cur.copy("COPY edge_shade (edge_id, month_group, slot_idx, sun_exposure, sun_left, sun_right) FROM STDIN") as copy:
                for row in shade_rows:
                    copy.write_row(row)

            for r in restrictions:
                cur.execute(
                    "INSERT INTO turn_restrictions (mode_scope, path, cost, note) VALUES (%s, %s, %s, %s)",
                    (r["mode_scope"], r["path"], r["cost"], r["note"]),
                )

            for h in heat_cells:
                ring_wkt = ", ".join(f"{x} {y}" for x, y in h["ring"])
                cur.execute(
                    "INSERT INTO heat_grid (season, heat_score, source, geom) VALUES (%s, %s, %s, ST_GeomFromText(%s, 4326))",
                    (h["season"], h["heat_score"], h["source"], f"POLYGON(({ring_wkt}))"),
                )
        conn.commit()
    print(f"Seeded {len(edges)} edges, {len(shade_rows)} shade rows, {len(restrictions)} turn restrictions, {len(heat_cells)} heat cells.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic sample neighborhood into PostGIS")
    parser.add_argument("--database-url", default="postgresql://postgres:postgres@localhost:5432/route_planner")
    args = parser.parse_args()
    seed_postgres(args.database_url)


if __name__ == "__main__":
    main()
