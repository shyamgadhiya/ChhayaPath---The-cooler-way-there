"""Solstice-symmetric month grouping and pvlib daylight slot helpers."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

# Solar declination repeats around the solstices, cutting shadow geometry compute from 12 -> 7 runs.
# Heat and cloud cover remain month-specific at query time.
MONTH_TO_GROUP: dict[int, int] = {
    1: 1,
    11: 1,
    2: 2,
    10: 2,
    3: 3,
    9: 3,
    4: 4,
    8: 4,
    5: 5,
    7: 5,
    6: 6,
    12: 7,
}

GROUP_REPRESENTATIVE_DATE: dict[int, tuple[int, int, int]] = {
    1: (2027, 1, 21),
    2: (2027, 2, 21),
    3: (2027, 3, 21),
    4: (2027, 4, 21),
    5: (2027, 5, 21),
    6: (2027, 6, 21),
    7: (2027, 12, 21),
}

GROUP_LABELS: dict[int, str] = {
    1: "Jan/Nov",
    2: "Feb/Oct",
    3: "Mar/Sep",
    4: "Apr/Aug",
    5: "May/Jul",
    6: "Jun (Summer Solstice)",
    7: "Dec (Winter Solstice)",
}


def month_to_group(month: int) -> int:
    if month not in MONTH_TO_GROUP:
        raise ValueError(f"month must be 1..12, got {month}")
    return MONTH_TO_GROUP[month]


def slot_idx_from_time(hour: int, minute: int = 0) -> int:
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"invalid time {hour:02d}:{minute:02d}")
    return hour * 2 + (1 if minute >= 30 else 0)


def sun_positions_for_group(
    lat: float,
    lon: float,
    tz_name: str,
    month_group: int,
    min_elevation_deg: float = 10.0,
) -> list[tuple[int, float, float]]:
    """Return [(slot_idx, elevation_deg, azimuth_deg)] for half-hour daylight slots."""
    import pvlib  # lazy import so pure helpers work without pvlib installed

    year, month, day = GROUP_REPRESENTATIVE_DATE[month_group]
    tz = ZoneInfo(tz_name)
    start = datetime(year, month, day, 0, 0, tzinfo=tz)
    times = [start + timedelta(minutes=30 * i) for i in range(48)]
    solpos = pvlib.solarposition.get_solarposition(times, lat, lon)

    slots: list[tuple[int, float, float]] = []
    for idx, (_, row) in enumerate(solpos.iterrows()):
        elev = float(row["apparent_elevation"])
        azim = float(row["azimuth"])
        if elev >= min_elevation_deg:
            slots.append((idx, elev, azim))
    return slots


def sun_position_at(lat: float, lon: float, dt: datetime) -> tuple[float, float]:
    """Return (elevation_deg, azimuth_deg) for a single timezone-aware datetime."""
    import pvlib

    if dt.tzinfo is None:
        raise ValueError("dt must be timezone-aware")
    solpos = pvlib.solarposition.get_solarposition([dt], lat, lon)
    row = solpos.iloc[0]
    return float(row["apparent_elevation"]), float(row["azimuth"])
