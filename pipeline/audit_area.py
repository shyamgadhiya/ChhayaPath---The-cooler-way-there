"""Phase 1 pilot-area data audit: OSM completeness + dataset readiness checks."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

OVERPASS_URLS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
]
ARTERIAL_CLASSES = {"motorway", "trunk", "primary", "secondary", "tertiary"}


def parse_bbox(raw: str) -> tuple[float, float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 4:
        raise ValueError("bbox must be min_lon,min_lat,max_lon,max_lat")
    min_lon, min_lat, max_lon, max_lat = parts
    if not (min_lon < max_lon and min_lat < max_lat):
        raise ValueError("invalid bbox ordering")
    return min_lon, min_lat, max_lon, max_lat


def _post_overpass(query: str, timeout: int = 25) -> dict[str, Any]:
    import time
    import requests

    last_err: Exception | None = None
    for url in OVERPASS_URLS:
        for attempt in range(2):
            try:
                resp = requests.post(
                    url,
                    data={"data": query},
                    headers={"Accept": "application/json", "User-Agent": "ShadeRoutePilot/0.3 (research pilot)"},
                    timeout=timeout + 5,
                )
                if resp.status_code in (429, 502, 503, 504) and attempt == 0:
                    time.sleep(1.5)
                    continue
                resp.raise_for_status()
                payload = resp.json()
                if "elements" not in payload:
                    raise ValueError(payload.get("remark", "Missing elements in Overpass response"))
                return payload
            except Exception as exc:
                last_err = exc
                break
    assert last_err is not None
    raise last_err


def fetch_osm(bbox: tuple[float, float, float, float], timeout: int = 90) -> dict[str, Any]:
    min_lon, min_lat, max_lon, max_lat = bbox
    road_query = f"""
    [out:json][timeout:{timeout}];
    (
      way["highway"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["highway"="crossing"]({min_lat},{min_lon},{max_lat},{max_lon});
      node["natural"="tree"]({min_lat},{min_lon},{max_lat},{max_lon});
      way["leisure"="park"]({min_lat},{min_lon},{max_lat},{max_lon});
      relation["type"="restriction"]({min_lat},{min_lon},{max_lat},{max_lon});
    );
    out body;
    >;
    out skel qt;
    """
    bldg_query = f"""
    [out:json][timeout:{timeout}];
    way["building"]({min_lat},{min_lon},{max_lat},{max_lon});
    out geom;
    """
    roads = _post_overpass(road_query, timeout)
    try:
        bldgs = _post_overpass(bldg_query, timeout)
        roads["elements"].extend(bldgs.get("elements", []))
    except Exception:
        pass  # Buildings are optional in OSM audit when Open Buildings 2.5D supplies them
    return roads


def audit_osm(data: dict[str, Any], bbox: tuple[float, float, float, float]) -> dict[str, Any]:
    elements = data.get("elements", [])
    highway_counts: Counter[str] = Counter()
    buildings = 0
    buildings_with_height = 0
    crossings = 0
    restrictions = 0
    arterials = 0
    arterials_with_sidewalk = 0
    oneway_bike_exceptions = 0

    for el in elements:
        etype = el.get("type")
        tags = el.get("tags", {})
        if etype == "node" and tags.get("highway") == "crossing":
            crossings += 1
        elif etype == "relation" and tags.get("type") == "restriction":
            restrictions += 1
        elif etype == "way":
            hw = tags.get("highway")
            if hw:
                highway_counts[hw] += 1
                if hw in ARTERIAL_CLASSES:
                    arterials += 1
                    sw = tags.get("sidewalk", "")
                    if sw and sw not in {"no", "none"}:
                        arterials_with_sidewalk += 1
                if tags.get("oneway:bicycle") == "no" or tags.get("cycleway") in {"opposite", "opposite_lane"}:
                    oneway_bike_exceptions += 1
            if tags.get("building"):
                buildings += 1
                if tags.get("height") or tags.get("building:levels"):
                    buildings_with_height += 1

    min_lon, min_lat, max_lon, max_lat = bbox
    mid_lat = (min_lat + max_lat) / 2
    # Rough Global South latitude check; always confirm exact polygon in Google Earth Engine.
    likely_open_buildings_25d = -56.0 <= mid_lat <= 37.0 and (
        (-120.0 <= min_lon <= -30.0) or (-20.0 <= min_lon <= 145.0)
    )
    height_tag_pct = round(100.0 * buildings_with_height / max(buildings, 1), 1)
    sidewalk_pct = round(100.0 * arterials_with_sidewalk / max(arterials, 1), 1)

    warnings: list[str] = []
    if sum(highway_counts.values()) < 20:
        warnings.append("Very few OSM highway ways — check bbox or Overpass output.")
    if arterials > 0 and sidewalk_pct < 25 and highway_counts.get("footway", 0) < 5:
        warnings.append("Low sidewalk/footway mapping — plan manual audit or pedestrian offset rules.")
    if crossings == 0 and arterials > 0:
        warnings.append("Zero OSM crossings mapped on arterials — check pedestrian route legality.")
    if not likely_open_buildings_25d:
        warnings.append("Bbox may sit outside Google Open Buildings 2.5D Global South coverage — check Overture/LiDAR.")
    if buildings > 0 and height_tag_pct < 20:
        warnings.append("Under 20% of OSM buildings carry height/levels — Open Buildings 2.5D or local DSM required.")

    return {
        "bbox": bbox,
        "highway_counts": dict(highway_counts.most_common()),
        "arterials": arterials,
        "arterial_sidewalk_tag_pct": sidewalk_pct,
        "crossings": crossings,
        "oneway_bike_exceptions": oneway_bike_exceptions,
        "turn_restrictions": restrictions,
        "osm_buildings": buildings,
        "osm_buildings_with_height_pct": height_tag_pct,
        "likely_open_buildings_25d_region": likely_open_buildings_25d,
        "external_checks_required": [
            "Open Buildings 2.5D (2023 layer): GOOGLE/Research/open-buildings-temporal/v1 (add +250 m shadow buffer)",
            "Meta/WRI CHMv2: s3://dataforgood-fb-data/forests/v2/global/dinov3_global_chm_v2_ml3/ (clip bbox + check tile date metadata)",
            "NASA ECOSTRESS: composite clear-sky afternoon (12:00-17:00) LST passes",
        ],
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit pilot bbox data readiness (Phase 1)")
    parser.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat")
    parser.add_argument("--input", help="Optional local Overpass JSON instead of live fetch")
    parser.add_argument("--out", default="data/audit", help="Output directory")
    args = parser.parse_args()

    bbox = parse_bbox(args.bbox)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.input:
        data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        data = fetch_osm(bbox)
        (out_dir / "osm_raw.json").write_text(json.dumps(data), encoding="utf-8")

    report = audit_osm(data, bbox)
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
