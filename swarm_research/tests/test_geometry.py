# AP_FLAKE8_CLEAN
import math

import pytest

from swarm_research.geometry import OBB, Vec2, segment_distance


def test_vec2_operations():
    first = Vec2(3.0, 4.0)
    second = Vec2(-1.0, 2.0)
    assert first.length() == pytest.approx(5.0)
    assert (first + second) == Vec2(2.0, 6.0)
    assert (first - second) == Vec2(4.0, 2.0)
    assert first.dot(second) == pytest.approx(5.0)
    assert first.cross(second) == pytest.approx(10.0)
    assert first.heading_deg() == pytest.approx(53.13010235)


def test_obb_corners_and_contains():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0, yaw_deg=0.0)
    corners = obstacle.corners()
    assert len(corners) == 4
    assert min(corner.x for corner in corners) == pytest.approx(-5.0)
    assert max(corner.y for corner in corners) == pytest.approx(2.0)
    assert obstacle.contains_point(Vec2(0.0, 0.0))
    assert obstacle.contains_point(Vec2(5.0, 2.0))
    assert not obstacle.contains_point(Vec2(5.1, 0.0))


def test_obb_strict_contains_excludes_boundary():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    assert obstacle.contains_point_strict(Vec2(0.0, 0.0))
    assert not obstacle.contains_point_strict(Vec2(5.0, 0.0))
    assert not obstacle.contains_point_strict(Vec2(5.0, 2.0))


def test_obb_distance_to_point_and_segment():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    assert obstacle.distance_to_point(Vec2(0.0, 0.0)) == 0.0
    assert obstacle.distance_to_point(Vec2(10.0, 0.0)) == pytest.approx(5.0)
    assert obstacle.distance_to_point(Vec2(0.0, 6.0)) == pytest.approx(4.0)
    assert obstacle.distance_to_segment(Vec2(-20.0, 0.0), Vec2(20.0, 0.0)) == 0.0
    assert obstacle.distance_to_segment(Vec2(-20.0, 10.0), Vec2(20.0, 10.0)) == pytest.approx(8.0)


def test_segment_interior_detection_allows_boundary_touching():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    assert obstacle.segment_enters_interior(Vec2(-20.0, 0.0), Vec2(20.0, 0.0))
    assert obstacle.segment_enters_interior(Vec2(-20.0, -2.0), Vec2(20.0, 2.0))
    assert not obstacle.segment_enters_interior(Vec2(-20.0, 4.0), Vec2(20.0, 4.0))
    assert not obstacle.segment_enters_interior(Vec2(-5.0, 2.0), Vec2(5.0, 2.0))
    assert not obstacle.segment_enters_interior(Vec2(-6.0, 4.0), Vec2(-5.0, 2.0))
    assert not obstacle.segment_enters_interior(Vec2(-6.0, 2.0), Vec2(6.0, 2.0))


def test_inflated_obb_blocks_path_near_edge():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=4.0)
    inflated = obstacle.inflated(2.0)
    assert inflated.length == pytest.approx(14.0)
    assert inflated.width == pytest.approx(8.0)
    assert not inflated.segment_enters_interior(Vec2(-20.0, 6.0), Vec2(20.0, 6.0))
    assert inflated.segment_enters_interior(Vec2(-20.0, 3.0), Vec2(20.0, 3.0))


def test_segment_distance_crossing_edges():
    assert segment_distance(
        Vec2(0.0, 0.0),
        Vec2(10.0, 10.0),
        Vec2(0.0, 10.0),
        Vec2(10.0, 0.0),
    ) == 0.0
    assert segment_distance(
        Vec2(0.0, 0.0),
        Vec2(1.0, 0.0),
        Vec2(0.0, 1.0),
        Vec2(1.0, 1.0),
    ) == pytest.approx(1.0)


def test_obb_translation_and_rotation():
    obstacle = OBB(center=Vec2(0.0, 0.0), length=10.0, width=2.0, yaw_deg=90.0)
    assert obstacle.contains_point(Vec2(0.0, 4.0))
    assert not obstacle.contains_point(Vec2(4.0, 0.0))
    moved = obstacle.translated(Vec2(10.0, 20.0))
    assert moved.center == Vec2(10.0, 20.0)
    assert moved.contains_point(Vec2(10.0, 24.0))
    assert math.isclose(moved.length, 10.0)
