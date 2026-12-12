# AP_FLAKE8_CLEAN
from swarm_research.detector import ObstacleWorld
from swarm_research.geometry import OBB, Vec2


def make_world() -> ObstacleWorld:
    obstacle = OBB(
        center=Vec2(100.0, 0.0),
        length=10.0,
        width=10.0,
        bottom=0.0,
        top=30.0,
    )
    return ObstacleWorld(
        obstacles=(obstacle,),
        detect_distance_m=20.0,
        vertical_margin_m=1.0,
    )


def test_detector_triggers_at_surface_distance():
    world = make_world()
    assert world.update(Vec2(74.0, 0.0), 20.0) == []
    events = world.update(Vec2(75.0, 0.0), 20.0)
    assert len(events) == 1
    assert events[0].lateral_distance_m == 20.0
    assert world.detected
    assert world.known_obstacles == world.obstacles


def test_detector_does_not_duplicate_events():
    world = make_world()
    world.update(Vec2(80.0, 0.0), 20.0)
    assert world.update(Vec2(80.0, 0.0), 20.0) == []
    assert len(world.known_obstacles) == 1


def test_detector_skips_when_above_obstacle():
    world = make_world()
    assert world.update(Vec2(80.0, 0.0), 32.0) == []
    assert not world.detected
    assert world.update(Vec2(80.0, 0.0), 30.5) != []


def test_detector_reset():
    world = make_world()
    world.update(Vec2(80.0, 0.0), 20.0)
    world.reset()
    assert not world.detected
    assert world.update(Vec2(80.0, 0.0), 20.0) != []
