"""QGC-style north-up map helpers for run plots."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

from collections.abc import Sequence

from .config import SwarmConfig
from .geometry import OBB, Vec2

MapPoint = tuple[float, float]


def to_map_xy(point: Vec2 | Sequence[float]) -> MapPoint:
    if isinstance(point, Vec2):
        return (point.y, point.x)
    return (float(point[1]), float(point[0]))


def obstacle_polygon(obstacle: OBB) -> list[MapPoint]:
    return [to_map_xy(corner) for corner in obstacle.corners()]


def map_bounds(
    config: SwarmConfig,
    margin_m: float = 30.0,
) -> tuple[float, float, float, float]:
    inflated = config.obstacle_local.inflated(config.planner_inflation_m)
    points: list[Vec2 | Sequence[float]] = [
        Vec2(0.0, 0.0),
        config.goal_local,
        *inflated.corners(),
    ]
    mapped = [to_map_xy(point) for point in points]
    east = [point[0] for point in mapped]
    north = [point[1] for point in mapped]
    return (
        min(east) - margin_m,
        max(east) + margin_m,
        min(north) - margin_m,
        max(north) + margin_m,
    )
