# AP_FLAKE8_CLEAN
import pytest

from swarm_research.geometry import Vec2
from swarm_research.mavlink_io import LocalFrame


def test_local_frame_round_trip():
    frame = LocalFrame(
        origin_lat_deg=-35.363261,
        origin_lon_deg=149.165230,
        origin_alt_m=584.0,
    )
    target = Vec2(300.0, -50.0)
    lat_deg, lon_deg = frame.to_global(target)
    local = frame.to_local(lat_deg, lon_deg)
    assert local.x == pytest.approx(target.x, abs=1e-6)
    assert local.y == pytest.approx(target.y, abs=1e-6)


def test_local_frame_origin_is_zero():
    frame = LocalFrame(
        origin_lat_deg=-35.363261,
        origin_lon_deg=149.165230,
        origin_alt_m=584.0,
    )
    local = frame.to_local(frame.origin_lat_deg, frame.origin_lon_deg)
    assert local.x == 0.0
    assert local.y == 0.0
