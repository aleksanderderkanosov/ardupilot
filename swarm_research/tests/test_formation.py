# AP_FLAKE8_CLEAN
import math

import pytest

from swarm_research.formation import FollowerOffset, Formation
from swarm_research.geometry import Vec2


def make_formation() -> Formation:
    return Formation(
        leader_sysid=1,
        followers=(
            FollowerOffset(2, Vec2(-15.0, -15.0)),
            FollowerOffset(3, Vec2(-15.0, 15.0)),
        ),
        r_safe_m=5.0,
        e_track_m=3.0,
    )


def test_formation_targets_and_envelope():
    formation = make_formation()
    leader = Vec2(100.0, 50.0)
    targets = formation.targets(leader)
    assert targets[2] == Vec2(85.0, 35.0)
    assert targets[3] == Vec2(85.0, 65.0)
    assert formation.max_offset_distance_m == pytest.approx(math.sqrt(450.0))
    assert formation.envelope_margin_m == pytest.approx(math.sqrt(450.0) + 8.0)


def test_formation_error():
    formation = make_formation()
    leader = Vec2(0.0, 0.0)
    positions = {2: Vec2(-13.0, -15.0), 3: Vec2(-15.0, 18.0)}
    errors = formation.errors(leader, positions)
    assert errors[2] == pytest.approx(2.0)
    assert errors[3] == pytest.approx(3.0)
    assert formation.max_error(leader, positions) == pytest.approx(3.0)
    assert formation.is_formed(leader, positions, 3.0)
    assert not formation.is_formed(leader, positions, 2.5)


def test_formation_rejects_duplicate_sysids():
    with pytest.raises(ValueError):
        Formation(
            leader_sysid=1,
            followers=(FollowerOffset(1, Vec2(0.0, 0.0)),),
            r_safe_m=5.0,
            e_track_m=3.0,
        )
