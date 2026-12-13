"""Planar NED geometry used by the swarm planner."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

EPS = 1e-9
INTERIOR_EPS = 1e-6


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vec2":
        return Vec2(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> "Vec2":
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> "Vec2":
        if abs(scalar) < EPS:
            raise ZeroDivisionError("Vec2 division by zero")
        return Vec2(self.x / scalar, self.y / scalar)

    def __neg__(self) -> "Vec2":
        return Vec2(-self.x, -self.y)

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def length_squared(self) -> float:
        return self.x * self.x + self.y * self.y

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    def cross(self, other: "Vec2") -> float:
        return self.x * other.y - self.y * other.x

    def normalized(self) -> "Vec2":
        length = self.length()
        if length < EPS:
            return Vec2(0.0, 0.0)
        return self / length

    def heading_deg(self) -> float:
        return math.degrees(math.atan2(self.y, self.x)) % 360.0

    def distance_to(self, other: "Vec2") -> float:
        return (self - other).length()

    def rotated_cw_deg(self, angle_deg: float) -> "Vec2":
        angle = math.radians(angle_deg)
        c = math.cos(angle)
        s = math.sin(angle)
        return Vec2(self.x * c - self.y * s, self.x * s + self.y * c)

    def almost_equal(self, other: "Vec2", tolerance: float = 1e-6) -> bool:
        return self.distance_to(other) <= tolerance

    def as_tuple(self) -> tuple[float, float]:
        return (self.x, self.y)


def point_segment_distance(point: Vec2, start: Vec2, end: Vec2) -> float:
    segment = end - start
    length_squared = segment.length_squared()
    if length_squared < EPS:
        return point.distance_to(start)
    t = (point - start).dot(segment) / length_squared
    t = max(0.0, min(1.0, t))
    projection = start + segment * t
    return point.distance_to(projection)


def segment_distance(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> float:
    if segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(
        point_segment_distance(a0, b0, b1),
        point_segment_distance(a1, b0, b1),
        point_segment_distance(b0, a0, a1),
        point_segment_distance(b1, a0, a1),
    )


def _orientation(a: Vec2, b: Vec2, c: Vec2) -> float:
    return (b - a).cross(c - a)


def segments_intersect(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool:
    o1 = _orientation(a0, a1, b0)
    o2 = _orientation(a0, a1, b1)
    o3 = _orientation(b0, b1, a0)
    o4 = _orientation(b0, b1, a1)
    if (o1 > EPS and o2 < -EPS or o1 < -EPS and o2 > EPS) and (
        o3 > EPS and o4 < -EPS or o3 < -EPS and o4 > EPS
    ):
        return True
    if abs(o1) <= EPS and point_segment_distance(b0, a0, a1) <= EPS:
        return True
    if abs(o2) <= EPS and point_segment_distance(b1, a0, a1) <= EPS:
        return True
    if abs(o3) <= EPS and point_segment_distance(a0, b0, b1) <= EPS:
        return True
    if abs(o4) <= EPS and point_segment_distance(a1, b0, b1) <= EPS:
        return True
    return False


@dataclass(frozen=True)
class OBB:
    center: Vec2
    length: float
    width: float
    yaw_deg: float = 0.0
    bottom: float = 0.0
    top: float = 0.0

    def __post_init__(self) -> None:
        if self.length <= 0.0 or self.width <= 0.0:
            raise ValueError("OBB length and width must be positive")
        if self.top < self.bottom:
            raise ValueError("OBB top must not be below bottom")

    @property
    def axes(self) -> tuple[Vec2, Vec2]:
        angle = math.radians(self.yaw_deg)
        c = math.cos(angle)
        s = math.sin(angle)
        return Vec2(c, s), Vec2(-s, c)

    def local_to_global(self, local: Vec2) -> Vec2:
        forward, right = self.axes
        return self.center + forward * local.x + right * local.y

    def global_to_local(self, point: Vec2) -> Vec2:
        forward, right = self.axes
        delta = point - self.center
        return Vec2(delta.dot(forward), delta.dot(right))

    def corners(self) -> list[Vec2]:
        half_length = self.length * 0.5
        half_width = self.width * 0.5
        local_corners = (
            Vec2(-half_length, -half_width),
            Vec2(half_length, -half_width),
            Vec2(half_length, half_width),
            Vec2(-half_length, half_width),
        )
        return [self.local_to_global(corner) for corner in local_corners]

    def contains_point(self, point: Vec2, margin: float = 0.0) -> bool:
        local = self.global_to_local(point)
        return abs(local.x) <= self.length * 0.5 + margin and abs(local.y) <= self.width * 0.5 + margin

    def contains_point_strict(self, point: Vec2, margin: float = INTERIOR_EPS) -> bool:
        local = self.global_to_local(point)
        return abs(local.x) < self.length * 0.5 - margin and abs(local.y) < self.width * 0.5 - margin

    def distance_to_point(self, point: Vec2) -> float:
        local = self.global_to_local(point)
        half_length = self.length * 0.5
        half_width = self.width * 0.5
        clamped = Vec2(
            max(-half_length, min(half_length, local.x)),
            max(-half_width, min(half_width, local.y)),
        )
        return local.distance_to(clamped)

    def segment_enters_interior(self, start: Vec2, end: Vec2) -> bool:
        local_start = self.global_to_local(start)
        local_end = self.global_to_local(end)
        half_length = self.length * 0.5 - INTERIOR_EPS
        half_width = self.width * 0.5 - INTERIOR_EPS
        if half_length <= 0.0 or half_width <= 0.0:
            return False
        if abs(local_start.x) < half_length and abs(local_start.y) < half_width:
            return True
        direction = local_end - local_start
        t_enter = 0.0
        t_exit = 1.0
        for origin, delta, half_extent in (
            (local_start.x, direction.x, half_length),
            (local_start.y, direction.y, half_width),
        ):
            if abs(delta) < EPS:
                if not (-half_extent < origin < half_extent):
                    return False
                continue
            t1 = (-half_extent - origin) / delta
            t2 = (half_extent - origin) / delta
            if t1 > t2:
                t1, t2 = t2, t1
            t_enter = max(t_enter, t1)
            t_exit = min(t_exit, t2)
            if t_enter >= t_exit:
                return False
        return t_exit - t_enter > EPS

    def distance_to_segment(self, start: Vec2, end: Vec2) -> float:
        if self.segment_enters_interior(start, end):
            return 0.0
        distance = min(self.distance_to_point(start), self.distance_to_point(end))
        corners = self.corners()
        for index, corner in enumerate(corners):
            next_corner = corners[(index + 1) % len(corners)]
            distance = min(distance, segment_distance(start, end, corner, next_corner))
        return distance

    def inflated(self, margin: float) -> "OBB":
        if margin < 0.0:
            raise ValueError("OBB inflation margin must be non-negative")
        return OBB(
            center=self.center,
            length=self.length + 2.0 * margin,
            width=self.width + 2.0 * margin,
            yaw_deg=self.yaw_deg,
            bottom=self.bottom,
            top=self.top,
        )

    def translated(self, offset: Vec2) -> "OBB":
        return OBB(
            center=self.center + offset,
            length=self.length,
            width=self.width,
            yaw_deg=self.yaw_deg,
            bottom=self.bottom,
            top=self.top,
        )


def path_length(points: Sequence[Vec2]) -> float:
    return sum(points[index].distance_to(points[index - 1]) for index in range(1, len(points)))


def segment_visible(start: Vec2, end: Vec2, obstacles: Iterable[OBB]) -> bool:
    return not any(obstacle.segment_enters_interior(start, end) for obstacle in obstacles)


def minimum_clearance(position: Vec2, obstacles: Iterable[OBB]) -> float:
    return min((obstacle.distance_to_point(position) for obstacle in obstacles), default=math.inf)
