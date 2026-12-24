"""Pure routing math, thermal comfort physics, mode rules, safe SQL builders, and detour guardrails."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

Mode = Literal["pedestrian", "cyclist", "car", "two_wheeler"]
Preset = Literal["balanced", "coolest"]

MONTH_TO_GROUP: dict[int, int] = {
    1: 1, 11: 1,
    2: 2, 10: 2,
    3: 3, 9: 3,
    4: 4, 8: 4,
    5: 5, 7: 5,
    6: 6,
    12: 7,
}


@dataclass(frozen=True)
class ModeConfig:
    fwd_col: str
    rev_col: str
    speed_col: str
    traffic_col: str
    use_turn_restrictions: bool
    use_curb_shade: bool
    weights: tuple[float, float, float]  # (a=sun, b=heat, c=traffic) for 'balanced'


MODE_CONFIGS: dict[Mode, ModeConfig] = {
    "pedestrian": ModeConfig("allow_ped", "allow_ped", "speed_ped_mps", "traffic_ped", False, True, (0.8, 0.5, 0.6)),
    "cyclist": ModeConfig("allow_bike_fwd", "allow_bike_rev", "speed_bike_mps", "traffic_bike", False, False, (0.7, 0.5, 0.9)),
    "car": ModeConfig("allow_car_fwd", "allow_car_rev", "speed_car_mps", "traffic_motor", True, False, (0.05, 0.15, 0.9)),
    "two_wheeler": ModeConfig("allow_2w_fwd", "allow_2w_rev", "speed_2w_mps", "traffic_motor", True, False, (0.7, 0.5, 0.7)),
}


def clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, val))


def month_to_group(month: int) -> int:
    if month not in MONTH_TO_GROUP:
        raise ValueError(f"month must be 1..12, got {month}")
    return MONTH_TO_GROUP[month]


def slot_idx_from_time(hour: int, minute: int = 0) -> int:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"invalid time {hour:02d}:{minute:02d}")
    return hour * 2 + (1 if minute >= 30 else 0)


def compute_clear_sky(direct_rad: float, diffuse_rad: float) -> float:
    """Scale shade relevance down on overcast days and at night."""
    total = direct_rad + diffuse_rad
    if total <= 1e-6 or direct_rad <= 0.0:
        return 0.0
    return clamp(direct_rad / total)


def compute_apparent_temp_c(air_temp_c: float, humidity_pct: float = 50.0, wind_speed_mps: float = 2.0) -> float:
    """Steadman Australian BOM apparent temperature combining air temp, vapor pressure, and wind."""
    rh = clamp(humidity_pct, 5.0, 100.0)
    ws = max(0.0, float(wind_speed_mps))
    e_hpa = (rh / 100.0) * 6.105 * math.exp((17.27 * air_temp_c) / (237.7 + air_temp_c))
    return round(air_temp_c + 0.33 * e_hpa - 0.70 * ws - 4.0, 1)


def compute_heat_factor(apparent_temp_c: float) -> float:
    """0 at <=22 C apparent temp, scaling linearly to 1 at >=40 C."""
    return clamp((apparent_temp_c - 22.0) / 18.0)


def compute_sun_stress(clear_sky: float, heat_factor: float) -> float:
    """Amplify solar exposure penalty as apparent thermal stress rises."""
    return clamp(clear_sky * (0.70 + 0.50 * clamp(heat_factor)), 0.0, 1.2)


def preset_weights(mode: Mode, preset: Preset, scale: float = 1.0) -> tuple[float, float, float]:
    a, b, c = MODE_CONFIGS[mode].weights
    mult = 1.5 if preset == "coolest" else 1.0
    return (a * mult * scale, b * mult * scale, c * scale)


def build_edges_sql(
    mode: Mode,
    month_group: int,
    slot_idx: int,
    weights: tuple[float, float, float],
    clear_sky: float,
    heat_factor: float,
) -> str:
    """Build pgRouting inner edges SQL using strictly typed constants and whitelisted columns."""
    cfg = MODE_CONFIGS[mode]
    a, b, c = (float(weights[0]), float(weights[1]), float(weights[2]))
    mg = int(month_group)
    sl = int(slot_idx)
    if not (1 <= mg <= 7 and 0 <= sl <= 47):
        raise ValueError("month_group or slot_idx out of range")
    cs = clamp(float(clear_sky), 0.0, 1.2)
    hf = clamp(float(heat_factor))

    sun_expr = (
        "LEAST(COALESCE(s.sun_exposure, 0), COALESCE(s.sun_left, s.sun_exposure, 0), COALESCE(s.sun_right, s.sun_exposure, 0))"
        if cfg.use_curb_shade
        else "COALESCE(s.sun_exposure, 0)"
    )
    mult_expr = (
        f"(1.0 + {a:.4f} * ({sun_expr} / 100.0) * {cs:.4f}"
        f" + {b:.4f} * e.heat_score * {hf:.4f}"
        f" + {c:.4f} * e.{cfg.traffic_col})"
    )
    t_expr = f"(e.length_m / GREATEST(e.{cfg.speed_col}, 0.5))"
    fwd_expr = f"CASE WHEN e.{cfg.fwd_col} THEN {t_expr} * {mult_expr} ELSE -1 END"
    rev_expr = f"CASE WHEN e.{cfg.rev_col} THEN {t_expr} * {mult_expr} ELSE -1 END"

    return (
        f"SELECT e.id, e.source, e.target, {fwd_expr} AS cost, {rev_expr} AS reverse_cost "
        f"FROM edges e "
        f"LEFT JOIN edge_shade s ON s.edge_id = e.id AND s.month_group = {mg} AND s.slot_idx = {sl}"
    )


def summarize_route(
    edge_rows: list[dict[str, Any]],
    clear_sky: float,
    use_curb_shade: bool,
) -> dict[str, Any]:
    """Aggregate distance, ETA, % shaded (with tree/building split), sun-minutes, heat, and traffic."""
    if not edge_rows:
        return {
            "distance_m": 0.0,
            "duration_s": 0.0,
            "shaded_pct": 0.0,
            "tree_shade_pct": 0.0,
            "building_shade_pct": 0.0,
            "sun_minutes": 0.0,
            "avg_heat": 0.0,
            "avg_traffic": 0.0,
            "edge_ids": [],
        }
    total_dist = sum(r["length_m"] for r in edge_rows)
    total_dur = sum(r["travel_s"] for r in edge_rows)
    sun_sec = 0.0
    tree_sec = 0.0
    bldg_sec = 0.0
    heat_weighted = 0.0
    traffic_weighted = 0.0
    sky_scale = clamp(clear_sky, 0.0, 1.0)
    for r in edge_rows:
        raw_sun = r["sun_exposure"]
        if use_curb_shade:
            raw_sun = min(v for v in (raw_sun, r.get("sun_left"), r.get("sun_right")) if v is not None)
        eff_sun = (raw_sun / 100.0) * sky_scale
        sun_sec += r["travel_s"] * eff_sun
        bldg_sec += r["travel_s"] * float(r.get("bldg_shade", 0.0))
        tree_sec += r["travel_s"] * float(r.get("tree_shade", 0.0))
        heat_weighted += r["length_m"] * r["heat_score"]
        traffic_weighted += r["length_m"] * r["traffic_score"]

    avg_sun = sun_sec / total_dur if total_dur > 0 else 0.0
    return {
        "distance_m": round(total_dist, 1),
        "duration_s": round(total_dur, 1),
        "shaded_pct": round(100.0 * (1.0 - avg_sun), 1),
        "tree_shade_pct": round(100.0 * (tree_sec / total_dur), 1) if total_dur > 0 else 0.0,
        "building_shade_pct": round(100.0 * (bldg_sec / total_dur), 1) if total_dur > 0 else 0.0,
        "sun_minutes": round(sun_sec / 60.0, 2),
        "avg_heat": round(heat_weighted / total_dist, 2) if total_dist > 0 else 0.0,
        "avg_traffic": round(traffic_weighted / total_dist, 2) if total_dist > 0 else 0.0,
        "edge_ids": [r["id"] for r in edge_rows],
    }


def apply_detour_cap(
    fastest: dict[str, Any],
    comfortable: dict[str, Any],
    half_weight_fallback: dict[str, Any] | None,
    cap_ratio: float = 1.35,
) -> tuple[dict[str, Any], bool, bool]:
    """Enforce max detour ratio relative to fastest duration."""
    return select_comfortable_route(
        fastest,
        [c for c in (comfortable, half_weight_fallback) if c is not None],
        cap_ratio=cap_ratio,
        enforce_benefit=False,
    )


def select_comfortable_route(
    fastest: dict[str, Any],
    candidates: list[dict[str, Any]],
    cap_ratio: float = 1.35,
    enforce_benefit: bool = True,
) -> tuple[dict[str, Any], bool, bool]:
    """
    Pick the highest-comfort candidate within cap_ratio * fastest_duration, rejecting trivial detours.
    Returns (chosen, same_route, cap_triggered).
    """
    if fastest["duration_s"] <= 0 or not candidates:
        return fastest, True, False

    limit = fastest["duration_s"] * cap_ratio
    cap_triggered = candidates[0]["duration_s"] > limit
    chosen = fastest
    for cand in candidates:
        if cand["duration_s"] <= limit:
            chosen = cand
            break

    if enforce_benefit and chosen["edge_ids"] != fastest["edge_ids"]:
        extra_s = chosen["duration_s"] - fastest["duration_s"]
        sun_saved = fastest.get("sun_minutes", 0.0) - chosen.get("sun_minutes", 0.0)
        heat_saved = fastest.get("avg_heat", 0.0) - chosen.get("avg_heat", 0.0)
        traffic_saved = fastest.get("avg_traffic", 0.0) - chosen.get("avg_traffic", 0.0)
        # Skip clumsy detours (>1 min slower) that fail to save meaningful sun, heat, or traffic.
        if extra_s > 60.0 and sun_saved < 0.25 and heat_saved < 0.03 and traffic_saved < 0.05:
            chosen = fastest

    same_route = fastest["edge_ids"] == chosen["edge_ids"]
    return chosen, same_route, cap_triggered


def build_route_explanation(
    fastest: dict[str, Any],
    comfortable: dict[str, Any],
    building_source: str,
    same_route: bool,
    cap_triggered: bool,
) -> dict[str, Any]:
    """Build transparent, user-facing route deltas and data provenance."""
    sun_saved = round(fastest.get("sun_minutes", 0.0) - comfortable.get("sun_minutes", 0.0), 2)
    shade_gain = round(comfortable.get("shaded_pct", 0.0) - fastest.get("shaded_pct", 0.0), 1)
    extra_min = round((comfortable.get("duration_s", 0.0) - fastest.get("duration_s", 0.0)) / 60.0, 1)

    if same_route:
        reason = "Fastest path already balances shade, heat, and traffic within your detour budget."
    else:
        parts = []
        if shade_gain > 0:
            parts.append(f"+{shade_gain}% shade")
        if sun_saved > 0:
            parts.append(f"-{sun_saved} min direct sun")
        if comfortable.get("avg_traffic", 0) < fastest.get("avg_traffic", 0):
            parts.append("calmer streets")
        detail = ", ".join(parts) if parts else "lower heat & traffic"
        time_note = f"+{extra_min} min" if extra_min > 0 else "no extra time"
        reason = f"Gives {detail} ({time_note})."
        if cap_triggered:
            reason += " Detour cap kept trip <=1.35x fastest."

    sources = [
        "OpenStreetMap (ODbL)",
        "Meta/WRI CHMv2 Trees (CC BY 4.0)",
        "Open-Meteo Weather (CC BY 4.0)",
    ]
    if building_source != "none":
        sources.insert(2, "Google Open Buildings 2.5D 2023 (CC BY 4.0/ODbL)")

    return {
        "sun_minutes_saved": sun_saved,
        "shade_gain_pct": shade_gain,
        "extra_minutes": extra_min,
        "reason": reason,
        "building_source": building_source,
        "data_sources": sources,
    }
