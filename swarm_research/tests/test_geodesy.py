# AP_FLAKE8_CLEAN
import pytest

from swarm_research.geodesy import lat_lon_to_ned
from swarm_research.geometry import Vec2


def test_lat_lon_to_ned_matches_home_scenario():
    origin_lat_deg = 51.61641429850802
    origin_lon_deg = 39.165123653486404
    goal = lat_lon_to_ned(
        origin_lat_deg,
        origin_lon_deg,
        51.615084272343715,
        39.17529176974066,
    )
    obstacle = lat_lon_to_ned(
        origin_lat_deg,
        origin_lon_deg,
        51.615608463779616,
        39.17117160367481,
    )
    assert goal.x == pytest.approx(-147.89216177511466, abs=1e-6)
    assert goal.y == pytest.approx(702.0424776528452, abs=1e-6)
    assert obstacle.x == pytest.approx(-89.60473351245997, abs=1e-6)
    assert obstacle.y == pytest.approx(417.5717339197729, abs=1e-6)


def test_lat_lon_to_ned_origin_is_zero():
    result = lat_lon_to_ned(51.6, 39.1, 51.6, 39.1)
    assert result == Vec2(0.0, 0.0)
