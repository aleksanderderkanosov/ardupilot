# AP_FLAKE8_CLEAN
import pytest

from swarm_research.formation import FollowerOffset, Formation
from swarm_research.geometry import OBB, Vec2
from swarm_research.planner import (
    PlanningError,
    VisibilityGraphPlanner,
    plan_with_formation,
)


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


def test_plan_with_formation_uses_leader_inflation_when_safe():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    # Offset keeps follower away from obstacle when leader takes the north-side path.
    formation = Formation(
        leader_sysid=1,
        followers=(FollowerOffset(2, Vec2(1.0, 0.0)),),
        r_safe_m=5.0,
    )
    result = plan_with_formation(
        Vec2(-50.0, 0.0),
        Vec2(50.0, 0.0),
        [obstacle],
        formation,
        r_safe_m=5.0,
        leader_inflation_m=5.1,
        ceiling_inflation_m=10.0,
        sample_step_m=0.5,
        inflation_step_m=1.0,
    )
    assert result.selected_inflation_m == pytest.approx(5.1)
    assert result.min_formation_clearance_m >= 5.0


def test_plan_with_formation_increases_inflation_for_follower_clearance():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    # Followers around leader: one will be toward the obstacle for any chosen side.
    formation = Formation(
        leader_sysid=1,
        followers=(
            FollowerOffset(2, Vec2(-4.0, -2.0)),
            FollowerOffset(3, Vec2(4.0, -2.0)),
            FollowerOffset(4, Vec2(-4.0, 2.0)),
            FollowerOffset(5, Vec2(4.0, 2.0)),
        ),
        r_safe_m=5.0,
    )
    result = plan_with_formation(
        Vec2(-50.0, 0.0),
        Vec2(50.0, 0.0),
        [obstacle],
        formation,
        r_safe_m=5.0,
        leader_inflation_m=5.1,
        ceiling_inflation_m=12.0,
        sample_step_m=0.5,
        inflation_step_m=1.0,
    )
    assert result.selected_inflation_m > 5.1
    assert result.selected_inflation_m <= 12.0
    assert result.min_formation_clearance_m >= 5.0 - 1e-9


def test_plan_with_formation_rejects_impossible_corridor():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    # Ring of followers: one will always fall toward the obstacle.
    offsets = [
        Vec2(20.0, 0.0), Vec2(-20.0, 0.0), Vec2(0.0, 20.0), Vec2(0.0, -20.0),
        Vec2(14.0, 14.0), Vec2(14.0, -14.0), Vec2(-14.0, 14.0), Vec2(-14.0, -14.0),
    ]
    formation = Formation(
        leader_sysid=1,
        followers=tuple(FollowerOffset(i + 2, offset) for i, offset in enumerate(offsets)),
        r_safe_m=5.0,
    )
    with pytest.raises(PlanningError, match="formation corridor"):
        plan_with_formation(
            Vec2(-50.0, 0.0),
            Vec2(50.0, 0.0),
            [obstacle],
            formation,
            r_safe_m=5.0,
            leader_inflation_m=5.1,
            ceiling_inflation_m=10.0,
            sample_step_m=0.5,
            inflation_step_m=1.0,
        )
