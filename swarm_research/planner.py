"""Visibility-graph planner around inflated convex obstacles."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Iterable, Sequence

from .formation import Formation
from .geometry import OBB, Vec2, path_length


class PlanningError(RuntimeError):
    pass


@dataclass(frozen=True)
class PathPlan:
    points: tuple[Vec2, ...]
    corners: tuple[Vec2, ...]
    length_m: float
    side: str | None

    @property
    def destination(self) -> Vec2:
        return self.points[-1]


@dataclass(frozen=True)
class FormationPathCheck:
    ok: bool
    min_clearance_m: float
    worst_sysid: int | None
    worst_point: Vec2 | None


@dataclass(frozen=True)
class FormationPlan:
    plan: PathPlan
    selected_inflation_m: float
    min_formation_clearance_m: float
    worst_sysid: int | None
    worst_point: Vec2 | None
    alternatives: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class _CornerNode:
    point: Vec2
    obstacle_index: int
    corner_index: int


def _sample_polyline(points: Sequence[Vec2], step_m: float) -> list[Vec2]:
    if not points:
        return []
    if len(points) == 1:
        return [points[0]]
    if step_m <= 0.0:
        raise ValueError("step_m must be positive")
    samples: list[Vec2] = [points[0]]
    for start, end in zip(points, points[1:]):
        segment = end - start
        length = segment.length()
        if length <= 1e-9:
            if not samples[-1].almost_equal(end):
                samples.append(end)
            continue
        distance = step_m
        while distance < length - 1e-9:
            samples.append(start + segment * (distance / length))
            distance += step_m
        if not samples[-1].almost_equal(end):
            samples.append(end)
    return samples


def check_formation_path(
    points: Sequence[Vec2],
    obstacles: Sequence[OBB],
    formation: Formation,
    r_safe_m: float,
    sample_step_m: float = 1.0,
) -> FormationPathCheck:
    offset_frame = getattr(formation, "offset_frame", None)
    frame_value = getattr(offset_frame, "value", offset_frame)
    if frame_value not in (None, "ned"):
        raise ValueError("formation corridor check currently supports NED only")
    samples = _sample_polyline(points, sample_step_m)
    min_clearance = math.inf
    worst_sysid: int | None = None
    worst_point: Vec2 | None = None
    for point in samples:
        positions = [(formation.leader_sysid, point)]
        for follower in formation.followers:
            positions.append((follower.sysid, point + follower.offset))
        for sysid, position in positions:
            clearance = min(
                (obstacle.distance_to_point(position) for obstacle in obstacles),
                default=math.inf,
            )
            if clearance < min_clearance:
                min_clearance = clearance
                worst_sysid = sysid
                worst_point = position
    ok = min_clearance >= r_safe_m - 1e-9
    return FormationPathCheck(
        ok=ok,
        min_clearance_m=min_clearance,
        worst_sysid=worst_sysid,
        worst_point=worst_point,
    )


def plan_with_formation(
    start: Vec2,
    goal: Vec2,
    obstacles: Sequence[OBB],
    formation: Formation,
    *,
    r_safe_m: float,
    leader_inflation_m: float,
    ceiling_inflation_m: float,
    sample_step_m: float = 1.0,
    inflation_step_m: float = 1.0,
    excluded_corners: Sequence[Vec2] = (),
    prefer_two_corners: bool = True,
) -> FormationPlan:
    if inflation_step_m <= 0.0:
        raise ValueError("inflation_step_m must be positive")
    if ceiling_inflation_m < leader_inflation_m:
        ceiling_inflation_m = leader_inflation_m

    inflation = leader_inflation_m
    last_check: FormationPathCheck | None = None
    last_planning_error: PlanningError | None = None
    while True:
        planner = VisibilityGraphPlanner(inflation, prefer_two_corners=prefer_two_corners)
        try:
            plan = planner.plan(start, goal, obstacles, excluded_corners=excluded_corners)
        except PlanningError as exc:
            last_planning_error = exc
            if inflation >= ceiling_inflation_m - 1e-9:
                break
            inflation = min(ceiling_inflation_m, inflation + inflation_step_m)
            continue
        check = check_formation_path(
            plan.points,
            obstacles,
            formation,
            r_safe_m,
            sample_step_m=sample_step_m,
        )
        last_check = check
        if check.ok:
            alternatives: list[dict[str, object]] = []
            if len(obstacles) == 1:
                for candidate in planner.edge_plans(start, goal, obstacles):
                    candidate_check = check_formation_path(
                        candidate.points,
                        obstacles,
                        formation,
                        r_safe_m,
                        sample_step_m=sample_step_m,
                    )
                    alternatives.append(
                        {
                            "length_m": candidate.length_m,
                            "points": [point.as_tuple() for point in candidate.points],
                            "corners": [point.as_tuple() for point in candidate.corners],
                            "min_formation_clearance_m": candidate_check.min_clearance_m,
                            "feasible_for_formation": candidate_check.ok,
                            "selected": candidate.points == plan.points,
                        }
                    )
                if alternatives and not any(item["selected"] for item in alternatives):
                    alternatives.insert(
                        0,
                        {
                            "length_m": plan.length_m,
                            "points": [point.as_tuple() for point in plan.points],
                            "corners": [point.as_tuple() for point in plan.corners],
                            "min_formation_clearance_m": check.min_clearance_m,
                            "feasible_for_formation": check.ok,
                            "selected": True,
                        },
                    )
            return FormationPlan(
                plan=plan,
                selected_inflation_m=inflation,
                min_formation_clearance_m=check.min_clearance_m,
                worst_sysid=check.worst_sysid,
                worst_point=check.worst_point,
                alternatives=tuple(alternatives),
            )
        if inflation >= ceiling_inflation_m - 1e-9:
            break
        inflation = min(ceiling_inflation_m, inflation + inflation_step_m)

    if last_check is not None:
        raise PlanningError(
            "formation corridor is not safe: "
            f"min_clearance={last_check.min_clearance_m:.2f} m "
            f"(r_safe={r_safe_m:.2f} m, sysid={last_check.worst_sysid}, "
            f"inflation={inflation:.2f} m)"
        )
    if last_planning_error is not None:
        raise PlanningError(
            f"no plannable leader path within inflation ceiling: {last_planning_error}"
        ) from last_planning_error
    raise PlanningError("formation planning failed")


class VisibilityGraphPlanner:
    def __init__(self, inflation_m: float, prefer_two_corners: bool = True) -> None:
        if inflation_m < 0.0:
            raise ValueError("inflation_m must be non-negative")
        self.inflation_m = inflation_m
        self.prefer_two_corners = prefer_two_corners

    def plan(
        self,
        start: Vec2,
        goal: Vec2,
        obstacles: Iterable[OBB],
        excluded_corners: Sequence[Vec2] = (),
    ) -> PathPlan:
        obstacle_list = list(obstacles)
        if not obstacle_list:
            return PathPlan(
                points=(start, goal),
                corners=(),
                length_m=start.distance_to(goal),
                side=None,
            )
        if start.almost_equal(goal):
            return PathPlan(points=(start,), corners=(), length_m=0.0, side=None)

        inflated = [obstacle.inflated(self.inflation_m) for obstacle in obstacle_list]
        for index, obstacle in enumerate(inflated):
            if obstacle.contains_point_strict(start):
                raise PlanningError(f"start is inside inflated obstacle {index}")
            if obstacle.contains_point_strict(goal):
                raise PlanningError(f"goal is inside inflated obstacle {index}")

        direct_visible = not any(
            obstacle.segment_enters_interior(start, goal) for obstacle in inflated
        )
        if direct_visible:
            return PathPlan(
                points=(start, goal),
                corners=(),
                length_m=start.distance_to(goal),
                side=None,
            )
        if self.prefer_two_corners and len(inflated) == 1 and not excluded_corners:
            side_plan = self._plan_along_edge(start, goal, inflated[0], obstacle_list[0])
            if side_plan is not None:
                return side_plan

        corners: list[_CornerNode] = []
        for obstacle_index, obstacle in enumerate(inflated):
            for corner_index, point in enumerate(obstacle.corners()):
                if any(point.distance_to(excluded) <= 1e-4 for excluded in excluded_corners):
                    continue
                if any(
                    other_index != obstacle_index
                    and other.contains_point_strict(point)
                    for other_index, other in enumerate(inflated)
                ):
                    continue
                if any(point.distance_to(existing.point) <= 1e-6 for existing in corners):
                    continue
                corners.append(
                    _CornerNode(
                        point=point,
                        obstacle_index=obstacle_index,
                        corner_index=corner_index,
                    )
                )

        nodes = [start, goal] + [corner.point for corner in corners]
        count = len(nodes)
        visible = [[False] * count for _ in range(count)]
        for left in range(count):
            visible[left][left] = True
            for right in range(left + 1, count):
                is_visible = not any(
                    obstacle.segment_enters_interior(nodes[left], nodes[right])
                    for obstacle in inflated
                )
                visible[left][right] = is_visible
                visible[right][left] = is_visible

        distances = [math.inf] * count
        previous: list[int | None] = [None] * count
        distances[0] = 0.0
        queue: list[tuple[float, int]] = [(0.0, 0)]
        visited: set[int] = set()
        while queue:
            distance, node = heapq.heappop(queue)
            if node in visited:
                continue
            visited.add(node)
            if node == 1:
                break
            for candidate in range(count):
                if candidate in visited or not visible[node][candidate]:
                    continue
                candidate_distance = distance + nodes[node].distance_to(nodes[candidate])
                if candidate_distance + 1e-9 < distances[candidate]:
                    distances[candidate] = candidate_distance
                    previous[candidate] = node
                    heapq.heappush(queue, (candidate_distance, candidate))

        if not math.isfinite(distances[1]):
            raise PlanningError("no visibility-graph path to goal")

        node_path: list[int] = []
        cursor: int | None = 1
        while cursor is not None:
            node_path.append(cursor)
            cursor = previous[cursor]
        node_path.reverse()
        points = tuple(nodes[index] for index in node_path)
        path_corners = tuple(
            nodes[index]
            for index in node_path
            if index >= 2
        )
        side = self._side_for_first_corner(node_path, corners, obstacle_list)
        return PathPlan(
            points=points,
            corners=path_corners,
            length_m=path_length(points),
            side=side,
        )

    def edge_plans(
        self,
        start: Vec2,
        goal: Vec2,
        obstacles: Sequence[OBB],
        *,
        include_blocked: bool = False,
    ) -> list[PathPlan]:
        if len(obstacles) != 1:
            return []
        inflated_obstacle = obstacles[0].inflated(self.inflation_m)
        candidates = self._edge_plans(
            start,
            goal,
            inflated_obstacle,
            obstacles[0],
            include_blocked=include_blocked,
        )
        return sorted(candidates, key=lambda plan: plan.length_m)

    @staticmethod
    def _edge_plans(
        start: Vec2,
        goal: Vec2,
        inflated_obstacle: OBB,
        original_obstacle: OBB,
        *,
        include_blocked: bool = False,
    ) -> list[PathPlan]:
        corners = inflated_obstacle.corners()
        plans: list[PathPlan] = []
        for index in range(len(corners)):
            first = corners[index]
            second = corners[(index + 1) % len(corners)]
            for entry, exit_corner in ((first, second), (second, first)):
                points = (start, entry, exit_corner, goal)
                blocked = any(
                    inflated_obstacle.segment_enters_interior(a, b)
                    for a, b in zip(points, points[1:])
                )
                if blocked and not include_blocked:
                    continue
                length = path_length(points)
                local = original_obstacle.global_to_local(entry)
                side = "left" if local.y < 0.0 else "right"
                plans.append(
                    PathPlan(
                        points=points,
                        corners=(entry, exit_corner),
                        length_m=length,
                        side=side,
                    )
                )
        return plans

    @classmethod
    def _plan_along_edge(
        cls,
        start: Vec2,
        goal: Vec2,
        inflated_obstacle: OBB,
        original_obstacle: OBB,
    ) -> PathPlan | None:
        plans = cls._edge_plans(start, goal, inflated_obstacle, original_obstacle)
        if not plans:
            return None
        return min(plans, key=lambda plan: plan.length_m)

    @staticmethod
    def _side_for_first_corner(
        node_path: Sequence[int],
        corners: Sequence[_CornerNode],
        obstacles: Sequence[OBB],
    ) -> str | None:
        first_corner = next((index for index in node_path if index >= 2), None)
        if first_corner is None:
            return None
        corner = corners[first_corner - 2]
        local = obstacles[corner.obstacle_index].global_to_local(corner.point)
        return "left" if local.y < 0.0 else "right"
