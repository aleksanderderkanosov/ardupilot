# AP_FLAKE8_CLEAN
import pytest

from swarm_research.geometry import OBB, Vec2
from swarm_research.planner import PlanningError, VisibilityGraphPlanner


def assert_path_clear(plan_points, inflated_obstacle):
    for start, end in zip(plan_points, plan_points[1:]):
        assert not inflated_obstacle.segment_enters_interior(start, end)


def test_direct_path_without_obstacles():
    planner = VisibilityGraphPlanner(5.0)
    plan = planner.plan(Vec2(0.0, 0.0), Vec2(10.0, 0.0), [])
    assert plan.points == (Vec2(0.0, 0.0), Vec2(10.0, 0.0))
    assert plan.corners == ()
    assert plan.length_m == pytest.approx(10.0)
    assert plan.side is None


def test_rectangle_path_has_two_corners():
    planner = VisibilityGraphPlanner(5.0)
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    plan = planner.plan(Vec2(-50.0, 0.0), Vec2(50.0, 0.0), [obstacle])
    assert len(plan.corners) == 2
    assert plan.points[0] == Vec2(-50.0, 0.0)
    assert plan.points[-1] == Vec2(50.0, 0.0)
    assert plan.length_m == pytest.approx(101.215762, rel=1e-6)
    assert plan.side == "left"
    assert_path_clear(plan.points, obstacle.inflated(5.0))


def test_straight_replan_after_second_corner_is_direct():
    planner = VisibilityGraphPlanner(5.0)
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    first_plan = planner.plan(Vec2(-50.0, 0.0), Vec2(50.0, 0.0), [obstacle])
    corner = first_plan.corners[0]
    second_plan = planner.plan(corner, Vec2(50.0, 0.0), [obstacle], [corner])
    assert second_plan.corners
    last_corner = second_plan.corners[-1]
    final_plan = planner.plan(
        last_corner,
        Vec2(50.0, 0.0),
        [obstacle],
        [corner, last_corner],
    )
    assert final_plan.corners == ()
    assert final_plan.points[-1] == Vec2(50.0, 0.0)


def test_slanted_scenario_uses_two_corners():
    planner = VisibilityGraphPlanner(29.3132)
    obstacle = OBB(
        center=Vec2(150.0, -25.0),
        length=20.0,
        width=20.0,
        yaw_deg=30.0,
        bottom=0.0,
        top=30.0,
    )
    start = Vec2(0.0, 0.0)
    goal = Vec2(300.0, -50.0)
    plan = planner.plan(start, goal, [obstacle])
    assert 1 <= len(plan.corners) <= 2
    assert plan.length_m > start.distance_to(goal)
    assert_path_clear(plan.points, obstacle.inflated(29.3132))
    inflated_corners = set(obstacle.inflated(29.3132).corners())
    assert all(
        any(corner.almost_equal(inflated_corner) for inflated_corner in inflated_corners)
        for corner in plan.corners
    )


def test_planner_rejects_start_inside_inflated_obstacle():
    planner = VisibilityGraphPlanner(5.0)
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    with pytest.raises(PlanningError):
        planner.plan(Vec2(0.0, 0.0), Vec2(50.0, 0.0), [obstacle])
