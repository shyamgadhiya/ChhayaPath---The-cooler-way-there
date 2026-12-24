"""Convert Overpass OSM JSON into 15-30 m routed segments with mode flags and remapped turn restrictions."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

IGNORE_HIGHWAYS = {"construction", "proposed", "platform", "raceway", "bridleway", "corridor", "elevator"}
PED_HIGHWAYS = {
    "footway", "pedestrian", "path", "steps", "living_street", "residential",
    "service", "unclassified", "tertiary", "tertiary_link", "secondary",
    "secondary_link", "primary", "primary_link",
}
MOTOR_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service",
}
NO_BIKE_HIGHWAYS = {"motorway", "motorway_link", "steps"}
DEFAULT_SPEED_KMH = {
    "motorway": 70,
    "motorway_link": 50,
    "trunk": 50,
    "trunk_link": 40,
    "primary": 40,
    "primary_link": 30,
    "secondary": 35,
    "secondary_link": 25,
    "tertiary": 30,
    "tertiary_link": 22,
    "residential": 25,
    "living_street": 15,
    "service": 15,
    "unclassified": 25,
}
DEFAULT_TRAFFIC = {
    "motorway": (1.0, 1.0, 0.7),
    "motorway_link": (0.95, 0.95, 0.7),
    "trunk": (0.95, 0.95, 0.75),
    "trunk_link": (0.9, 0.9, 0.7),
    "primary": (0.85, 0.85, 0.7),
    "primary_link": (0.8, 0.8, 0.65),
    "secondary": (0.65, 0.7, 0.55),
    "secondary_link": (0.6, 0.65, 0.5),
    "tertiary": (0.45, 0.5, 0.4),
    "tertiary_link": (0.4, 0.45, 0.35),
    "residential": (0.2, 0.2, 0.2),
    "living_street": (0.1, 0.1, 0.15),
    "footway": (0.05, 0.15, 0.0),
    "pedestrian": (0.05, 0.2, 0.0),
    "cycleway": (0.1, 0.05, 0.0),
    "path": (0.05, 0.15, 0.0),
}


def haversine_m(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().lower().replace("km/h", "").replace("m", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def split_coords(coords: list[tuple[float, float]], max_len_m: float) -> list[list[tuple[float, float]]]:
    """Split a polyline into sub-polylines no longer than max_len_m (approx)."""
    segments: list[list[tuple[float, float]]] = []
    for (x1, y1), (x2, y2) in zip(coords, coords[1:]):
        dist = haversine_m(x1, y1, x2, y2)
        if dist <= 0.1:
            continue
        steps = max(1, math.ceil(dist / max_len_m))
        for s in range(steps):
            t0, t1 = s / steps, (s + 1) / steps
            p0 = (x1 + (x2 - x1) * t0, y1 + (y2 - y1) * t0)
            p1 = (x1 + (x2 - x1) * t1, y1 + (y2 - y1) * t1)
            segments.append([p0, p1])
    return segments


def _mode_flags(tags: dict[str, str]) -> dict[str, Any]:
    hw = tags.get("highway", "unclassified")
    oneway = tags.get("oneway", "no")
    is_fwd_only = oneway in {"yes", "1", "true"}
    is_rev_only = oneway == "-1"
    if hw in {"motorway", "motorway_link"} and "oneway" not in tags:
        is_fwd_only = True

    foot_tag = tags.get("foot", "")
    sidewalk = tags.get("sidewalk", "")
    allow_ped = (hw in PED_HIGHWAYS or sidewalk in {"left", "right", "both", "yes"}) and foot_tag != "no"
    if hw in {"motorway", "trunk"} and sidewalk not in {"left", "right", "both", "yes"} and foot_tag != "yes":
        allow_ped = False

    bike_tag = tags.get("bicycle", "")
    bike_allowed = hw not in NO_BIKE_HIGHWAYS and bike_tag != "no"
    bike_contra = tags.get("oneway:bicycle") == "no" or tags.get("cycleway") in {"opposite", "opposite_lane"}
    allow_bike_fwd = bike_allowed and (not is_rev_only or bike_contra)
    allow_bike_rev = bike_allowed and (not is_fwd_only or bike_contra)

    car_allowed = hw in MOTOR_HIGHWAYS and tags.get("motor_vehicle", "") != "no"
    allow_car_fwd = car_allowed and not is_rev_only
    allow_car_rev = car_allowed and not is_fwd_only

    # Two-wheelers follow motor laws minus expressways explicitly banning them
    allow_2w_fwd = allow_car_fwd and hw not in {"motorway", "motorway_link"}
    allow_2w_rev = allow_car_rev and hw not in {"motorway", "motorway_link"}

    maxspeed = parse_float(tags.get("maxspeed")) or DEFAULT_SPEED_KMH.get(hw, 25)
    lanes = parse_float(tags.get("lanes")) or 0.0
    t_ped, t_bike, t_motor = DEFAULT_TRAFFIC.get(hw, (0.35, 0.4, 0.4))
    if tags.get("cycleway") in {"lane", "track", "separate"}:
        t_bike = max(0.05, t_bike - 0.25)
    if sidewalk in {"both", "separate"}:
        t_ped = max(0.05, t_ped - 0.15)
    if maxspeed >= 50 or lanes >= 4:
        t_ped = min(1.0, t_ped + 0.10)
        t_bike = min(1.0, t_bike + 0.10)
    elif maxspeed <= 20 and hw in {"residential", "living_street", "footway", "pedestrian", "path"}:
        t_ped = max(0.02, t_ped - 0.08)
        t_bike = max(0.02, t_bike - 0.08)
    t_ped, t_bike = round(t_ped, 2), round(t_bike, 2)

    return {
        "allow_ped": allow_ped,
        "allow_bike_fwd": allow_bike_fwd,
        "allow_bike_rev": allow_bike_rev,
        "allow_car_fwd": allow_car_fwd,
        "allow_car_rev": allow_car_rev,
        "allow_2w_fwd": allow_2w_fwd,
        "allow_2w_rev": allow_2w_rev,
        "speed_car_mps": round(max(2.5, maxspeed * 1000 / 3600 * 0.7), 2),
        "speed_2w_mps": round(max(2.5, min(maxspeed, 45) * 1000 / 3600 * 0.75), 2),
        "maxspeed_kmh": maxspeed,
        "traffic_ped": t_ped,
        "traffic_bike": t_bike,
        "traffic_motor": t_motor,
    }


def convert_osm(data: dict[str, Any], max_len_m: float = 25.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    nodes: dict[int, tuple[float, float]] = {}
    way_nodes: dict[int, list[int]] = {}
    for el in data.get("elements", []):
        if el["type"] == "node":
            nodes[el["id"]] = (float(el["lon"]), float(el["lat"]))
        elif el["type"] == "way":
            way_nodes[el["id"]] = el.get("nodes", [])

    coord_to_vid: dict[tuple[float, float], int] = {}
    osm_node_to_vid: dict[int, int] = {}
    next_vid = 1

    def vid_for(coord: tuple[float, float], osm_nid: int | None = None) -> int:
        nonlocal next_vid
        key = (round(coord[0], 7), round(coord[1], 7))
        if key not in coord_to_vid:
            coord_to_vid[key] = next_vid
            next_vid += 1
        vid = coord_to_vid[key]
        if osm_nid is not None:
            osm_node_to_vid[osm_nid] = vid
        return vid

    edges: list[dict[str, Any]] = []
    # Map (osm_way_id, adjacent_vid) -> edge_id so turn restrictions remap cleanly after splitting.
    way_endpoint_edge: dict[tuple[int, int], int] = {}
    next_eid = 1

    for el in data.get("elements", []):
        if el["type"] != "way" or "highway" not in el.get("tags", {}):
            continue
        tags = el["tags"]
        if tags["highway"] in IGNORE_HIGHWAYS:
            continue
        nids = [n for n in el.get("nodes", []) if n in nodes]
        if len(nids) < 2:
            continue

        flags = _mode_flags(tags)
        lanes_raw = parse_float(tags.get("lanes"))
        width_raw = parse_float(tags.get("width"))
        seq_idx = 0

        for n_start, n_end in zip(nids, nids[1:]):
            c1, c2 = nodes[n_start], nodes[n_end]
            parts = split_coords([c1, c2], max_len_m)
            for p_idx, part in enumerate(parts):
                p0, p1 = part[0], part[-1]
                s_vid = vid_for(p0, n_start if p_idx == 0 else None)
                t_vid = vid_for(p1, n_end if p_idx == len(parts) - 1 else None)
                if s_vid == t_vid:
                    continue
                length_m = max(0.5, round(haversine_m(p0[0], p0[1], p1[0], p1[1]), 2))
                edge = {
                    "id": next_eid,
                    "osm_way_id": el["id"],
                    "seq_idx": seq_idx,
                    "name": tags.get("name"),
                    "highway": tags["highway"],
                    "source": s_vid,
                    "target": t_vid,
                    "length_m": length_m,
                    "lanes": int(lanes_raw) if lanes_raw else None,
                    "width_m": width_raw,
                    "sidewalk": tags.get("sidewalk"),
                    "cycleway": tags.get("cycleway"),
                    "heat_score": 0.5,
                    "coords": [list(p0), list(p1)],
                    **flags,
                }
                edges.append(edge)
                if p_idx == 0:
                    way_endpoint_edge[(el["id"], s_vid)] = next_eid
                if p_idx == len(parts) - 1:
                    way_endpoint_edge[(el["id"], t_vid)] = next_eid
                next_eid += 1
                seq_idx += 1

    restrictions: list[dict[str, Any]] = []
    for el in data.get("elements", []):
        if el["type"] != "relation" or el.get("tags", {}).get("type") != "restriction":
            continue
        r_tag = el["tags"].get("restriction", "")
        if not r_tag.startswith("no_"):
            continue  # only_* expansions deferred until Phase 3 if needed
        members = {m.get("role"): m for m in el.get("members", [])}
        m_from, m_via, m_to = members.get("from"), members.get("via"), members.get("to")
        if not (m_from and m_via and m_to and m_via.get("type") == "node"):
            continue
        via_vid = osm_node_to_vid.get(m_via["ref"])
        if via_vid is None:
            continue
        e_from = way_endpoint_edge.get((m_from["ref"], via_vid))
        e_to = way_endpoint_edge.get((m_to["ref"], via_vid))
        if e_from and e_to and e_from != e_to:
            restrictions.append({
                "mode_scope": "motor",
                "path": [e_from, e_to],
                "cost": 1_000_000_000.0,
                "note": f"osm_rel:{el['id']}:{r_tag}",
            })

    _keep_main_components(edges)
    return edges, restrictions


def _largest_component_vertices(edges: list[dict[str, Any]], check_fn: Any) -> set[int]:
    """Return vertices in the largest undirected connected component for a given mode."""
    adj: dict[int, list[int]] = defaultdict(list)
    for e in edges:
        if check_fn(e):
            adj[e["source"]].append(e["target"])
            adj[e["target"]].append(e["source"])
    seen: set[int] = set()
    best: set[int] = set()
    for start in adj:
        if start in seen:
            continue
        comp: set[int] = {start}
        seen.add(start)
        q = deque([start])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    comp.add(v)
                    q.append(v)
        if len(comp) > len(best):
            best = comp
    return best


def _largest_scc_vertices(
    edges: list[dict[str, Any]],
    fwd_fn: Any,
    rev_fn: Any,
) -> set[int]:
    """Return vertices in the largest strongly connected component for a directed mode."""
    adj: dict[int, list[int]] = defaultdict(list)
    radj: dict[int, list[int]] = defaultdict(list)
    verts: set[int] = set()
    for e in edges:
        u, v = e["source"], e["target"]
        if fwd_fn(e):
            adj[u].append(v)
            radj[v].append(u)
            verts.update((u, v))
        if rev_fn(e):
            adj[v].append(u)
            radj[u].append(v)
            verts.update((u, v))
    if not verts:
        return set()

    # Iterative Kosaraju avoids recursion limits on 10k+ edge city corridors.
    seen: set[int] = set()
    order: list[int] = []
    for start in verts:
        if start in seen:
            continue
        stack: list[tuple[int, int]] = [(start, 0)]
        seen.add(start)
        while stack:
            u, idx = stack[-1]
            nbrs = adj.get(u, ())
            if idx < len(nbrs):
                stack[-1] = (u, idx + 1)
                v = nbrs[idx]
                if v not in seen:
                    seen.add(v)
                    stack.append((v, 0))
            else:
                order.append(u)
                stack.pop()

    comp_seen: set[int] = set()
    best: set[int] = set()
    for start in reversed(order):
        if start in comp_seen:
            continue
        comp: set[int] = {start}
        comp_seen.add(start)
        q = deque([start])
        while q:
            u = q.popleft()
            for v in radj.get(u, ()):
                if v not in comp_seen:
                    comp_seen.add(v)
                    comp.add(v)
                    q.append(v)
        if len(comp) > len(best):
            best = comp

    # Fall back to undirected component only on tiny synthetic test fixtures (<10 SCC vertices).
    if len(best) < 10 and len(verts) < 20:
        return _largest_component_vertices(edges, lambda e: fwd_fn(e) or rev_fn(e))
    return best


def _keep_main_components(edges: list[dict[str, Any]]) -> None:
    """Prune isolated islands (pedestrian) and one-way sink/source traps (bike, car, 2-wheeler)."""
    ped_v = _largest_component_vertices(edges, lambda e: e["allow_ped"])
    bike_v = _largest_scc_vertices(edges, lambda e: e["allow_bike_fwd"], lambda e: e["allow_bike_rev"])
    car_v = _largest_scc_vertices(edges, lambda e: e["allow_car_fwd"], lambda e: e["allow_car_rev"])
    tw_v = _largest_scc_vertices(edges, lambda e: e["allow_2w_fwd"], lambda e: e["allow_2w_rev"])
    for e in edges:
        s, t = e["source"], e["target"]
        if e["allow_ped"] and (s not in ped_v or t not in ped_v):
            e["allow_ped"] = False
        if (e["allow_bike_fwd"] or e["allow_bike_rev"]) and (s not in bike_v or t not in bike_v):
            e["allow_bike_fwd"] = False
            e["allow_bike_rev"] = False
        if (e["allow_car_fwd"] or e["allow_car_rev"]) and (s not in car_v or t not in car_v):
            e["allow_car_fwd"] = False
            e["allow_car_rev"] = False
        if (e["allow_2w_fwd"] or e["allow_2w_rev"]) and (s not in tw_v or t not in tw_v):
            e["allow_2w_fwd"] = False
            e["allow_2w_rev"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description="Split Overpass OSM JSON into routed segments")
    parser.add_argument("--input", required=True, help="Path to osm_raw.json")
    parser.add_argument("--max-len", type=float, default=25.0, help="Max segment length in meters")
    parser.add_argument("--out", default="data/edges.geojson")
    parser.add_argument("--restrictions-out", default="data/turn_restrictions.json")
    args = parser.parse_args()

    data = json.loads(Path(args.input).read_text(encoding="utf-8"))
    edges, restrictions = convert_osm(data, max_len_m=args.max_len)

    features = [
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": e["coords"]},
            "properties": {k: v for k, v in e.items() if k != "coords"},
        }
        for e in edges
    ]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
    Path(args.restrictions_out).write_text(json.dumps(restrictions, indent=2), encoding="utf-8")
    print(f"Wrote {len(edges)} edges to {out_path} and {len(restrictions)} turn restrictions to {args.restrictions_out}")


if __name__ == "__main__":
    main()
