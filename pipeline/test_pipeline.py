"""Unit checks for pipeline solar symmetry, OSM splitting/remapping, shade ray-marching, and sample data."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "api"))

try:
    import numpy as np
except ImportError:
    np = None

from audit_area import audit_osm
from buildings import utm_epsg_for_point
from corridor import _slice_osm_to_bbox, _solve_shortest_path, compute_corridor_bbox
from osm_to_edges import _keep_main_components, convert_osm
from seed_sample import build_sample_data
from solar import month_to_group, slot_idx_from_time


class TestPipeline(unittest.TestCase):
    def test_solstice_symmetry(self) -> None:
        self.assertEqual(month_to_group(1), month_to_group(11))
        self.assertEqual(month_to_group(2), month_to_group(10))
        self.assertEqual(month_to_group(3), month_to_group(9))
        self.assertEqual(month_to_group(4), month_to_group(8))
        self.assertEqual(month_to_group(5), month_to_group(7))
        self.assertEqual(len({month_to_group(m) for m in range(1, 13)}), 7)
        self.assertEqual(slot_idx_from_time(14, 35), 29)
        self.assertEqual(slot_idx_from_time(0, 0), 0)

    def test_osm_split_and_restriction_remap(self) -> None:
        osm = {
            "elements": [
                {"type": "node", "id": 1, "lon": 72.5700, "lat": 23.0200},
                {"type": "node", "id": 2, "lon": 72.5710, "lat": 23.0200},
                {"type": "node", "id": 3, "lon": 72.5710, "lat": 23.0210},
                {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "residential", "oneway": "yes", "oneway:bicycle": "no"}},
                {"type": "way", "id": 20, "nodes": [2, 3], "tags": {"highway": "primary", "sidewalk": "both"}},
                {
                    "type": "relation",
                    "id": 99,
                    "tags": {"type": "restriction", "restriction": "no_left_turn"},
                    "members": [
                        {"type": "way", "ref": 10, "role": "from"},
                        {"type": "node", "ref": 2, "role": "via"},
                        {"type": "way", "ref": 20, "role": "to"},
                    ],
                },
            ]
        }
        edges, restrictions = convert_osm(osm, max_len_m=25.0)
        self.assertGreater(len(edges), 4)
        way10 = [e for e in edges if e["osm_way_id"] == 10]
        self.assertTrue(all(e["allow_car_fwd"] and not e["allow_car_rev"] for e in way10))
        self.assertTrue(all(e["allow_bike_fwd"] and e["allow_bike_rev"] for e in way10))
        # Restriction must point to the split edge ending at node 2 and the split edge starting at node 2
        self.assertEqual(len(restrictions), 1)
        e_from_id, e_to_id = restrictions[0]["path"]
        e_from = next(e for e in edges if e["id"] == e_from_id)
        e_to = next(e for e in edges if e["id"] == e_to_id)
        self.assertEqual(e_from["osm_way_id"], 10)
        self.assertEqual(e_to["osm_way_id"], 20)
        self.assertEqual(e_from["target"], e_to["source"])

    def test_osm_prunes_islands_and_skips_construction(self) -> None:
        osm = {
            "elements": [
                {"type": "node", "id": 1, "lon": 72.5500, "lat": 23.0100},
                {"type": "node", "id": 2, "lon": 72.5504, "lat": 23.0100},
                {"type": "node", "id": 3, "lon": 72.5508, "lat": 23.0100},
                {"type": "node", "id": 4, "lon": 72.5600, "lat": 23.0200},
                {"type": "node", "id": 5, "lon": 72.5602, "lat": 23.0200},
                {"type": "way", "id": 1, "nodes": [1, 2, 3], "tags": {"highway": "primary_link"}},
                {"type": "way", "id": 2, "nodes": [4, 5], "tags": {"highway": "footway"}},  # tiny disconnected island
                {"type": "way", "id": 3, "nodes": [2, 3], "tags": {"highway": "construction"}},
            ]
        }
        edges, _ = convert_osm(osm, max_len_m=30.0)
        self.assertTrue(any(e["osm_way_id"] == 1 and e["allow_car_fwd"] for e in edges))
        self.assertFalse(any(e["osm_way_id"] == 3 for e in edges))
        self.assertTrue(all(not e["allow_ped"] for e in edges if e["osm_way_id"] == 2))

    def test_audit_flags_missing_crossings(self) -> None:
        osm = {
            "elements": [
                {"type": "way", "id": 1, "nodes": [1, 2], "tags": {"highway": "primary"}},
                {"type": "way", "id": 2, "nodes": [3, 4], "tags": {"building": "yes"}},
            ]
        }
        report = audit_osm(osm, (72.57, 23.02, 72.58, 23.03))
        self.assertTrue(report["likely_open_buildings_25d_region"])
        self.assertEqual(report["crossings"], 0)
        self.assertTrue(any("crossings" in w.lower() for w in report["warnings"]))

    @unittest.skipUnless(np is not None, "numpy not installed in this environment")
    def test_shade_ray_march_building_and_tree_trunk(self) -> None:
        from score_shade import compute_sun_exposure_grid
        # 50x50 raster, 1 m pixels, north-up (origin x=0, y=50)
        dsm = np.zeros((50, 50), dtype=np.float32)
        chm = np.zeros((50, 50), dtype=np.float32)
        # 15 m building directly east of point (10, 25) at x=20..25
        dsm[20:30, 20:25] = 15.0
        # 10 m tree directly south of point (10, 10) at y=0..4? Wait: put at row 35..38 (y=12..15)
        # Actually place point at (30, 10) and tree 8 m east at x=38..40 (row 38..41, col 38..40)
        chm[38:42, 38:41] = 10.0

        pts = np.array([
            [10.0, 25.0],  # shaded by 15 m building at 10 m east when sun is east at 30 deg
            [10.0, 5.0],   # clear sky (open)
            [30.0, 10.0],  # 8 m east tree top=10 m, base=3.5 m; at 30 deg ray_z at 8 m = 1.5 + 8*0.577 = 6.1 m -> hits crown
        ])
        exp = compute_sun_exposure_grid(
            pts,
            dsm,
            chm,
            origin_x=0.0,
            origin_y=50.0,
            px_size=1.0,
            elevation_deg=30.0,
            azimuth_deg=90.0,  # due East
            max_dist_m=30.0,
            step_m=1.0,
            tree_transmissivity=0.25,
            trunk_ratio=0.35,
            eye_height_m=1.5,
        )
        self.assertEqual(float(exp[0]), 0.0)
        self.assertEqual(float(exp[1]), 1.0)
        self.assertAlmostEqual(float(exp[2]), 0.25, places=4)

        exp2, b_hit, t_hit = compute_sun_exposure_grid(
            pts, dsm, chm, origin_x=0.0, origin_y=50.0, px_size=1.0,
            elevation_deg=30.0, azimuth_deg=90.0, max_dist_m=30.0, step_m=1.0,
            tree_transmissivity=0.25, trunk_ratio=0.35, eye_height_m=1.5, return_components=True,
        )
        self.assertEqual(list(b_hit), [True, False, False])
        self.assertEqual(list(t_hit), [False, False, True])
        self.assertEqual(utm_epsg_for_point(72.56, 23.02), 32643)

    def test_sample_seed_invariants(self) -> None:
        edges, restrictions, shade_rows, heat_cells = build_sample_data()
        self.assertEqual(len(edges), 40)
        self.assertEqual(len(restrictions), 1)
        self.assertEqual(len(heat_cells), 16)
        # 7 month groups * 27 half-hour slots (12..38) * 40 edges
        self.assertEqual(len(shade_rows), 7 * 27 * 40)

    def test_corridor_bbox_limits(self) -> None:
        with self.assertRaises(ValueError):
            compute_corridor_bbox((72.56, 23.02), (72.5601, 23.0201), max_trip_km=8.0)  # < 50 m
        with self.assertRaises(ValueError):
            compute_corridor_bbox((72.50, 23.00), (72.62, 23.05), max_trip_km=8.0)     # > 8 km
        bbox, km = compute_corridor_bbox((72.555, 23.012), (72.572, 23.027), max_trip_km=8.0)
        self.assertLess(km, 8.0)
        self.assertLess(bbox[0], 72.555)
        self.assertGreater(bbox[2], 72.572)

    def test_inmemory_solver_parallel_edges_and_turn_ban(self) -> None:
        edges = [
            {
                "id": 1, "source": 1, "target": 2, "length_m": 100.0,
                "allow_ped": True, "allow_bike_fwd": True, "allow_bike_rev": True,
                "allow_car_fwd": True, "allow_car_rev": True, "allow_2w_fwd": True, "allow_2w_rev": True,
                "speed_ped_mps": 1.35, "speed_car_mps": 10.0, "heat_score": 0.9,
                "traffic_ped": 0.8, "traffic_motor": 0.8, "coords": [[72.55, 23.01], [72.551, 23.01]],
            },
            {
                "id": 2, "source": 1, "target": 2, "length_m": 110.0,  # parallel shaded path between same nodes 1->2
                "allow_ped": True, "allow_bike_fwd": False, "allow_bike_rev": False,
                "allow_car_fwd": False, "allow_car_rev": False, "allow_2w_fwd": False, "allow_2w_rev": False,
                "speed_ped_mps": 1.35, "speed_car_mps": 10.0, "heat_score": 0.1,
                "traffic_ped": 0.1, "traffic_motor": 0.1, "coords": [[72.55, 23.01], [72.551, 23.01]],
            },
            {
                "id": 3, "source": 2, "target": 3, "length_m": 100.0,
                "allow_ped": True, "allow_bike_fwd": True, "allow_bike_rev": True,
                "allow_car_fwd": True, "allow_car_rev": True, "allow_2w_fwd": True, "allow_2w_rev": True,
                "speed_ped_mps": 1.35, "speed_car_mps": 10.0, "heat_score": 0.2,
                "traffic_ped": 0.2, "traffic_motor": 0.2, "coords": [[72.551, 23.01], [72.551, 23.011]],
            },
        ]
        shade_map = {1: (100, None, None), 2: (0, None, None), 3: (0, None, None)}
        fast, _ = _solve_shortest_path(edges, shade_map, [], 1, 3, "pedestrian", (0.0, 0.0, 0.0), 1.0, 1.0)
        comf, _ = _solve_shortest_path(edges, shade_map, [], 1, 3, "pedestrian", (1.2, 0.8, 0.6), 1.0, 1.0)
        self.assertEqual(fast["edge_ids"], [1, 3])
        self.assertEqual(comf["edge_ids"], [2, 3])

        # Turn ban on 1 -> 3 must block car route 1 -> 3
        ban = [{"mode_scope": "motor", "path": [1, 3], "cost": 1e9}]
        with self.assertRaises(ValueError):
            _solve_shortest_path(edges, shade_map, ban, 1, 3, "car", (0.0, 0.0, 0.0), 1.0, 1.0)

    def test_slice_osm_to_bbox(self) -> None:
        index = {
            "nodes": {
                1: {"type": "node", "id": 1, "lon": 72.50, "lat": 23.00},
                2: {"type": "node", "id": 2, "lon": 72.51, "lat": 23.01},
                3: {"type": "node", "id": 3, "lon": 72.90, "lat": 23.50},
                4: {"type": "node", "id": 4, "lon": 72.91, "lat": 23.51},
            },
            "ways": [
                ((72.50, 23.00, 72.51, 23.01), {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "residential"}}),
                ((72.90, 23.50, 72.91, 23.51), {"type": "way", "id": 20, "nodes": [3, 4], "tags": {"highway": "primary"}}),
            ],
            "rels": [],
        }
        sliced = _slice_osm_to_bbox(index, (72.49, 22.99, 72.52, 23.02), pad_deg=0.0)
        way_ids = [e["id"] for e in sliced["elements"] if e["type"] == "way"]
        self.assertEqual(way_ids, [10])

    def test_oneway_dead_end_scc_pruned_for_directed_modes(self) -> None:
        def make_edge(eid: int, u: int, v: int, oneway: bool) -> dict:
            return {
                "id": eid, "source": u, "target": v, "length_m": 50.0,
                "allow_ped": True,
                "allow_bike_fwd": True, "allow_bike_rev": not oneway,
                "allow_car_fwd": True, "allow_car_rev": not oneway,
                "allow_2w_fwd": True, "allow_2w_rev": not oneway,
            }

        # Bidirectional 12-vertex ring (SCC of size 12) plus one-way sink/source stubs
        edges = [make_edge(i, i, (i % 12) + 1, oneway=False) for i in range(1, 13)]
        stub_out_1 = make_edge(13, 1, 13, oneway=True)
        stub_out_2 = make_edge(14, 13, 14, oneway=True)
        stub_in = make_edge(15, 15, 2, oneway=True)
        edges.extend([stub_out_1, stub_out_2, stub_in])

        _keep_main_components(edges)

        for main_e in edges[:12]:
            self.assertTrue(main_e["allow_ped"])
            self.assertTrue(main_e["allow_car_fwd"])
            self.assertTrue(main_e["allow_2w_fwd"])
            self.assertTrue(main_e["allow_bike_fwd"])

        for stub in (stub_out_1, stub_out_2, stub_in):
            self.assertTrue(stub["allow_ped"])
            for flag in ("allow_bike_fwd", "allow_bike_rev", "allow_car_fwd", "allow_car_rev", "allow_2w_fwd", "allow_2w_rev"):
                self.assertFalse(stub[flag], f"{flag} should be pruned on trapped stub edge {stub['id']}")


if __name__ == "__main__":
    unittest.main()
