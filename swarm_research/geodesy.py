"""Small geodetic helpers shared by site configs and MAVLink handling."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import math

from .geometry import Vec2

EARTH_RADIUS_M = 6371000.0


def lat_lon_to_ned(
    origin_lat_deg: float,
    origin_lon_deg: float,
    lat_deg: float,
    lon_deg: float,
) -> Vec2:
    north = math.radians(lat_deg - origin_lat_deg) * EARTH_RADIUS_M
    east = (
        math.radians(lon_deg - origin_lon_deg)
        * EARTH_RADIUS_M
        * math.cos(math.radians(origin_lat_deg))
    )
    return Vec2(north, east)
