# AP_FLAKE8_CLEAN

from pathlib import Path

import pytest

from swarm_research.config import load_config
from swarm_research.geometry import Vec2
from swarm_research.map_view import map_bounds, obstacle_polygon, to_map_xy

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "cmac_v_obstacle.json"


def test_to_map_xy_uses_east_north():
    assert to_map_xy(Vec2(10.0, 20.0)) == (20.0, 10.0)
    assert to_map_xy([10.0, 20.0]) == (20.0, 10.0)


def test_obstacle_polygon_uses_map_axes():
    config = load_config(CONFIG_PATH)
    mapped = obstacle_polygon(config.obstacle_local)
    corners = config.obstacle_local.corners()
    assert len(mapped) == len(corners)
    for point, corner in zip(mapped, corners, strict=True):
        assert point[0] == pytest.approx(corner.y)
        assert point[1] == pytest.approx(corner.x)


def test_map_bounds_include_route_and_inflated_obstacle():
    config = load_config(CONFIG_PATH)
    east_min, east_max, north_min, north_max = map_bounds(config)
    points = [Vec2(0.0, 0.0), config.goal_local]
    points.extend(config.obstacle_local.inflated(config.planner_inflation_m).corners())
    for point in points:
        east, north = to_map_xy(point)
        assert east_min <= east <= east_max
        assert north_min <= north <= north_max
