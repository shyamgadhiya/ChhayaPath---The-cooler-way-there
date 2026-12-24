"""Unit tests for routing math, weather scaling, SQL construction, detour cap, and curb shade."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from main import merge_geocode_hits, parse_nominatim_results, parse_photon_results
from poi_index import _tile_is_fresh, ingest_overpass_elements, search_pois
from routing import (
    apply_detour_cap,
    build_edges_sql,
    build_route_explanation,
    compute_apparent_temp_c,
    compute_clear_sky,
    compute_heat_factor,
    compute_sun_stress,
    month_to_group,
    select_comfortable_route,
    slot_idx_from_time,
    summarize_route,
)


class TestRouting(unittest.TestCase):
    def test_clear_sky_and_heat_factor(self) -> None:
        self.assertEqual(compute_clear_sky(0.0, 0.0), 0.0)       # night
        self.assertEqual(compute_clear_sky(0.0, 200.0), 0.0)     # pure diffuse overcast
        self.assertAlmostEqual(compute_clear_sky(600.0, 200.0), 0.75)
        self.assertEqual(compute_heat_factor(18.0), 0.0)
        self.assertEqual(compute_heat_factor(42.0), 1.0)
        self.assertAlmostEqual(compute_heat_factor(31.0), 0.5)
        # Apparent temp increases with humidity and decreases with wind
        self.assertGreater(compute_apparent_temp_c(34.0, 75.0, 1.0), compute_apparent_temp_c(34.0, 25.0, 4.0))
        self.assertGreater(compute_sun_stress(0.8, 0.9), compute_sun_stress(0.8, 0.1))

    def test_sql_uses_curb_shade_only_for_pedestrians(self) -> None:
        ped_sql = build_edges_sql("pedestrian", 5, 28, (0.8, 0.5, 0.6), 0.9, 0.8)
        car_sql = build_edges_sql("car", 5, 28, (0.05, 0.15, 0.9), 0.9, 0.8)
        self.assertIn("LEAST(COALESCE(s.sun_exposure", ped_sql)
        self.assertIn("allow_ped", ped_sql)
        self.assertNotIn("sun_left", car_sql)
        self.assertIn("allow_car_fwd", car_sql)
        self.assertIn("allow_car_rev", car_sql)
        self.assertIn("month_group = 5 AND s.slot_idx = 28", car_sql)

    def test_detour_cap_and_deduplication(self) -> None:
        fast = {"duration_s": 100.0, "edge_ids": [1, 2]}
        too_long = {"duration_s": 180.0, "edge_ids": [3, 4, 5, 6]}
        half_ok = {"duration_s": 125.0, "edge_ids": [3, 7]}

        chosen, same, capped = apply_detour_cap(fast, too_long, half_ok, cap_ratio=1.35)
        self.assertEqual(chosen["edge_ids"], [3, 7])
        self.assertFalse(same)
        self.assertTrue(capped)

        # If even half-weight exceeds cap, fall back to fastest and flag same_route
        half_bad = {"duration_s": 150.0, "edge_ids": [3, 7, 8]}
        chosen2, same2, capped2 = apply_detour_cap(fast, too_long, half_bad, cap_ratio=1.35)
        self.assertEqual(chosen2["edge_ids"], [1, 2])
        self.assertTrue(same2)
        self.assertTrue(capped2)

    def test_adaptive_pareto_and_explanation(self) -> None:
        fast = {"duration_s": 600.0, "sun_minutes": 9.0, "shaded_pct": 10.0, "avg_heat": 0.7, "avg_traffic": 0.6, "edge_ids": [1]}
        too_slow = {"duration_s": 900.0, "sun_minutes": 2.0, "shaded_pct": 75.0, "avg_heat": 0.3, "avg_traffic": 0.2, "edge_ids": [2]}
        mid_ok = {"duration_s": 720.0, "sun_minutes": 4.5, "shaded_pct": 50.0, "avg_heat": 0.4, "avg_traffic": 0.3, "edge_ids": [3]}
        chosen, same, capped = select_comfortable_route(fast, [too_slow, mid_ok], cap_ratio=1.35)
        self.assertEqual(chosen["edge_ids"], [3])
        self.assertFalse(same)
        self.assertTrue(capped)

        # Reject trivial detour >60s slower that barely saves any sun/heat/traffic
        pointless = {"duration_s": 680.0, "sun_minutes": 8.9, "shaded_pct": 11.0, "avg_heat": 0.69, "avg_traffic": 0.59, "edge_ids": [4]}
        chosen2, same2, _ = select_comfortable_route(fast, [pointless], cap_ratio=1.35)
        self.assertTrue(same2)

        exp = build_route_explanation(fast, mid_ok, "open_buildings_2.5d_2023", False, True)
        self.assertEqual(exp["sun_minutes_saved"], 4.5)
        self.assertIn("Google Open Buildings 2.5D 2023", " ".join(exp["data_sources"]))

    def test_summarize_curb_shade_picks_cooler_side(self) -> None:
        rows = [{
            "id": 1,
            "length_m": 150.0,
            "travel_s": 100.0,
            "heat_score": 0.8,
            "traffic_score": 0.7,
            "sun_exposure": 90,
            "sun_left": 30,
            "sun_right": 95,
        }]
        ped = summarize_route(rows, clear_sky=1.0, use_curb_shade=True)
        bike = summarize_route(rows, clear_sky=1.0, use_curb_shade=False)
        self.assertEqual(ped["shaded_pct"], 70.0)
        self.assertEqual(bike["shaded_pct"], 10.0)

    def test_month_slot_mapping_matches_pipeline(self) -> None:
        self.assertEqual(month_to_group(4), month_to_group(8))
        self.assertEqual(slot_idx_from_time(14, 30), 29)

    def test_nominatim_and_photon_parsers(self) -> None:
        parsed = parse_nominatim_results([
            {"display_name": "Paldi, Ahmedabad, Gujarat", "lon": "72.5581234", "lat": "23.0129876"},
            {"display_name": "bad", "lon": "not-a-float", "lat": "23.0"},
        ])
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "Paldi")
        self.assertEqual(parsed[0]["lon"], 72.558123)

        photon = parse_photon_results([
            {"geometry": {"coordinates": [72.531396, 23.024285]}, "properties": {"name": "Shivranjani", "district": "Panjrapole", "state": "Gujarat"}},
            {"geometry": {"coordinates": [72.531295, 23.024304]}, "properties": {"name": "Shivranjani", "district": "Panjrapole", "state": "Gujarat"}},
            {"geometry": {"coordinates": [43.913943, 36.689429]}, "properties": {"name": "Far Match", "state": "Iraq"}},
            {"geometry": {"coordinates": [72.530234, 23.024373]}, "properties": {"name": "Shivranjani Cross Roads", "district": "Panjrapole", "state": "Gujarat"}},
        ], near_lon=72.562, near_lat=23.02)
        self.assertEqual(len(photon), 2)  # deduplicated near-identical platform and filtered distant match
        self.assertEqual(photon[0]["title"], "Shivranjani")
        self.assertIn("Panjrapole", photon[0]["subtitle"])

    def test_poi_index_store_category_and_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            els = [
                {
                    "type": "node", "id": 1, "lon": 72.55, "lat": 23.02,
                    "tags": {"name": "D Mart", "shop": "supermarket", "addr:street": "132 Ft. Ring Road"},
                },
                {
                    "type": "node", "id": 2, "lon": 72.58, "lat": 23.04,
                    "tags": {"name": "Bharat Kirana Stores", "shop": "convenience", "addr:suburb": "Madhupura"},
                },
                {
                    "type": "way", "id": 3, "center": {"lon": 72.56, "lat": 23.021},
                    "tags": {"name": "Medilink Medical Store", "amenity": "pharmacy", "addr:suburb": "Paldi"},
                },
                {
                    "type": "node", "id": 4, "lon": 72.559, "lat": 23.025,
                    "tags": {"name": "Tea Post", "amenity": "cafe", "addr:street": "CG Road"},
                },
            ]
            count = ingest_overpass_elements(cache, els, tile_key="test_tile", bbox=(72.5, 23.0, 72.6, 23.1))
            self.assertEqual(count, 4)
            self.assertTrue(_tile_is_fresh(cache, 72.56, 23.02))
            self.assertFalse(_tile_is_fresh(cache, 72.90, 23.50))

            # Compact alias without space matches "D Mart"
            dmart = search_pois(cache, "dmart", near_lon=72.56, near_lat=23.02)
            self.assertEqual(dmart[0]["title"], "D Mart")
            self.assertEqual(dmart[0]["category"], "Supermarket")

            # Generic category queries match local Indian shops
            grocery = search_pois(cache, "grocery", near_lon=72.56, near_lat=23.02)
            self.assertTrue(any(x["title"] == "Bharat Kirana Stores" for x in grocery))
            self.assertEqual(search_pois(cache, "pharmacy", near_lon=72.56, near_lat=23.02)[0]["title"], "Medilink Medical Store")
            self.assertEqual(search_pois(cache, "coffee", near_lon=72.56, near_lat=23.02)[0]["title"], "Tea Post")

            # Malformed FTS5 punctuation must never raise sqlite errors
            self.assertEqual(search_pois(cache, '""" (test*) -- OR ;', near_lon=72.56, near_lat=23.02), [])

    def test_merge_geocode_hits_dedup_and_ranking(self) -> None:
        local = [
            {"title": "Apollo Pharmacy", "subtitle": "CG Road", "category": "Pharmacy", "label": "Apollo Pharmacy, CG Road", "lon": 72.560, "lat": 23.025, "source": "local_osm"},
            {"title": "Paldi Tea Stall", "subtitle": "Paldi", "category": "Cafe", "label": "Paldi Tea Stall", "lon": 72.562, "lat": 23.015, "source": "local_osm"},
        ]
        remote = [
            {"title": "Apollo Pharmacy", "subtitle": "Navrangpura", "category": None, "label": "Apollo Pharmacy", "lon": 72.5603, "lat": 23.0252, "source": "photon"},
            {"title": "Paldi", "subtitle": "Ahmedabad", "category": None, "label": "Paldi, Ahmedabad", "lon": 72.563, "lat": 23.014, "source": "photon"},
        ]
        merged = merge_geocode_hits("Paldi", local, remote, near_lon=72.56, near_lat=23.02, limit=6)
        self.assertEqual(merged[0]["title"], "Paldi")
        self.assertEqual(sum(1 for m in merged if m["title"] == "Apollo Pharmacy"), 1)


if __name__ == "__main__":
    unittest.main()
