"""Dry-run and SITL entry point for the swarm experiment."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import SwarmConfig, load_config
from .detector import ObstacleWorld
from .formation import Formation
from .geometry import OBB, Vec2
from .logging_utils import RunLogger
from .mission import MissionState
from .planner import (
    PathPlan,
    PlanningError,
    plan_with_formation,
)


@dataclass
class _LeaderState:
    position: Vec2
    velocity: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))

    def stop(self) -> None:
        self.velocity = Vec2(0.0, 0.0)

    def update(
        self,
        target: Vec2,
        stop_radius_m: float,
        max_speed_mps: float,
        accel_mps2: float,
        dt_s: float,
    ) -> float:
        delta = target - self.position
        distance = delta.length()
        if distance <= stop_radius_m:
            self.stop()
            return 0.0
        remaining = max(0.0, distance - stop_radius_m)
        desired_speed = min(max_speed_mps, math.sqrt(2.0 * accel_mps2 * remaining))
        desired_velocity = delta.normalized() * desired_speed
        change = desired_velocity - self.velocity
        max_change = accel_mps2 * dt_s
        if change.length() > max_change:
            change = change.normalized() * max_change
        self.velocity = self.velocity + change
        if self.velocity.length() > max_speed_mps:
            self.velocity = self.velocity.normalized() * max_speed_mps
        previous = self.position
        self.position = self.position + self.velocity * dt_s
        return self.position.distance_to(previous)


@dataclass
class _FollowerState:
    position: Vec2
    velocity: Vec2 = field(default_factory=lambda: Vec2(0.0, 0.0))

    def update(
        self,
        target: Vec2,
        tau_s: float,
        max_speed_mps: float,
        dt_s: float,
    ) -> float:
        desired_velocity = (target - self.position) / tau_s
        if desired_velocity.length() > max_speed_mps:
            desired_velocity = desired_velocity.normalized() * max_speed_mps
        self.velocity = desired_velocity
        previous = self.position
        self.position = self.position + self.velocity * dt_s
        return self.position.distance_to(previous)


class DryRunSimulator:
    def __init__(
        self,
        config: SwarmConfig,
        logger: RunLogger,
    ) -> None:
        self.config = config
        self.logger = logger
        self.formation: Formation = config.formation
        self.obstacle: OBB = config.obstacle_local
        self.world = ObstacleWorld(
            obstacles=(self.obstacle,),
            detect_distance_m=config.mission.detect_distance_m,
            vertical_margin_m=config.mission.detect_vertical_margin_m,
        )
        self.selected_inflation_m = config.leader_inflation_m
        self.min_formation_corridor_clearance_m = math.inf
        self.last_plan_alternatives: list[dict[str, object]] = []
        self.leader = _LeaderState(position=Vec2(0.0, 0.0))
        self.followers = {
            sysid: _FollowerState(
                position=Vec2(0.0, 0.0) + self.formation.offset_for(sysid),
            )
            for sysid in config.follower_sysids
        }
        self.state = MissionState.WAIT_FORMATION
        self.state_enter_t = 0.0
        self.t = 0.0
        self.current_target: Vec2 | None = None
        self.last_reached_corner: Vec2 | None = None
        self.visited_corners: list[Vec2] = []
        self.plans: list[PathPlan] = []
        self.detection_t_s: float | None = None
        self.detection_distance_m: float | None = None
        self.leader_path_length_m = 0.0
        self.max_formation_error_m = 0.0
        self.min_clearance_m = math.inf
        self.min_clearance_by_sysid: dict[int, float] = {
            sysid: math.inf for sysid in config.all_sysids
        }
        self.abort_reason: str | None = None
        self.last_log_t = -math.inf
        self.detection_samples: list[dict[str, Any]] = []

    @property
    def altitude_m(self) -> float:
        return self.config.mission.takeoff_altitude_m

    def _positions(self) -> dict[int, Vec2]:
        positions = {self.config.leader_sysid: self.leader.position}
        positions.update({sysid: follower.position for sysid, follower in self.followers.items()})
        return positions

    def _position_samples(self) -> dict[int, tuple[float, float, float]]:
        return {
            sysid: (position.x, position.y, self.altitude_m)
            for sysid, position in self._positions().items()
        }

    def _formation_errors(self) -> dict[int, float]:
        return self.formation.errors(self.leader.position, self._positions())

    def _max_follower_speed(self) -> float:
        return max(
            (follower.velocity.length() for follower in self.followers.values()),
            default=0.0,
        )

    def _clearances(self) -> dict[int, float]:
        return {
            sysid: self.obstacle.distance_to_point(position)
            for sysid, position in self._positions().items()
        }

    def _set_state(self, state: MissionState) -> None:
        if state == self.state:
            return
        previous = self.state
        self.logger.event(
            "state_change",
            self.t,
            previous.value,
            previous=previous.value,
            new=state.value,
        )
        self.state = state
        self.state_enter_t = self.t

    def _abort(self, reason: str) -> None:
        if self.state.terminal:
            return
        self.abort_reason = reason
        self.leader.stop()
        self.logger.event("abort", self.t, self.state.value, reason=reason)
        self._set_state(MissionState.ABORT)

    def _log_plan(
        self,
        tag: str,
        start: Vec2,
        plan: PathPlan,
        *,
        selected_inflation_m: float,
        min_formation_clearance_m: float | None = None,
        alternatives: tuple[dict[str, object], ...] = (),
    ) -> None:
        self.logger.event(
            "plan",
            self.t,
            self.state.value,
            tag=tag,
            start=start.as_tuple(),
            goal=self.config.goal_local.as_tuple(),
            points=[point.as_tuple() for point in plan.points],
            corners=[corner.as_tuple() for corner in plan.corners],
            length_m=plan.length_m,
            selected_inflation_m=selected_inflation_m,
            min_formation_clearance_m=min_formation_clearance_m,
            alternatives=list(alternatives),
        )

    def _make_plan(self, tag: str, start: Vec2, excluded: list[Vec2]) -> None:
        try:
            formation_plan = plan_with_formation(
                start,
                self.config.goal_local,
                self.world.known_obstacles,
                self.formation,
                r_safe_m=self.config.mission.r_safe_m,
                leader_inflation_m=self.config.leader_inflation_m,
                ceiling_inflation_m=self.config.formation_inflation_ceiling_m,
                sample_step_m=1.0,
                inflation_step_m=1.0,
                excluded_corners=excluded,
            )
        except PlanningError as exc:
            self._abort(f"planning failed: {exc}")
            return
        plan = formation_plan.plan
        self.selected_inflation_m = max(
            self.selected_inflation_m,
            formation_plan.selected_inflation_m,
        )
        self.min_formation_corridor_clearance_m = min(
            self.min_formation_corridor_clearance_m,
            formation_plan.min_formation_clearance_m,
        )
        if formation_plan.alternatives and not self.last_plan_alternatives:
            self.last_plan_alternatives = list(formation_plan.alternatives)
        self.plans.append(plan)
        self._log_plan(
            tag,
            start,
            plan,
            selected_inflation_m=formation_plan.selected_inflation_m,
            min_formation_clearance_m=formation_plan.min_formation_clearance_m,
            alternatives=formation_plan.alternatives,
        )
        if plan.corners:
            self.current_target = plan.corners[0]
            self._set_state(MissionState.MOVE_TO_CORNER)
        else:
            self.current_target = self.config.goal_local
            self._set_state(MissionState.MOVE_TO_GOAL)

    def _plan_after_detection(self) -> None:
        self._make_plan("detected", self.leader.position, [])

    def _recheck_after_corner(self) -> None:
        if self.last_reached_corner is None:
            self._abort("corner recheck without a reached corner")
            return
        self._make_plan("recheck", self.last_reached_corner, self.visited_corners)

    def _update_followers(self, dt_s: float) -> None:
        for sysid, follower in self.followers.items():
            target = self.formation.target_for(sysid, self.leader.position)
            follower.update(
                target,
                self.config.simulation.follower_tau_s,
                self.config.simulation.follower_max_speed_mps,
                dt_s,
            )

    def _update_detection(self) -> None:
        events = self.world.update(self.leader.position, self.altitude_m)
        for event in events:
            if self.detection_t_s is None:
                self.detection_t_s = self.t
                self.detection_distance_m = event.lateral_distance_m
            self.logger.event(
                "detected",
                self.t,
                self.state.value,
                index=event.index,
                lateral_distance_m=event.lateral_distance_m,
                obstacle_center=event.obstacle.center.as_tuple(),
            )
            self.detection_samples.append(
                {
                    "t_s": self.t,
                    "position": self.leader.position.as_tuple(),
                    "distance_m": event.lateral_distance_m,
                }
            )
        if events and self.state == MissionState.CRUISE:
            self.logger.event(
                "detection_hold",
                self.t,
                self.state.value,
                position=self.leader.position.as_tuple(),
            )
            self._set_state(MissionState.HOLD_FOR_PLAN)

    def _update_clearance_and_metrics(self) -> None:
        formation_errors = self._formation_errors()
        if formation_errors:
            self.max_formation_error_m = max(
                self.max_formation_error_m,
                max(formation_errors.values()),
            )
        clearances = self._clearances()
        for sysid, clearance in clearances.items():
            self.min_clearance_by_sysid[sysid] = min(
                self.min_clearance_by_sysid[sysid],
                clearance,
            )
            self.min_clearance_m = min(self.min_clearance_m, clearance)
            if clearance < self.config.mission.r_abort_m:
                self._abort(f"sysid {sysid} clearance {clearance:.2f} m below abort limit")
                return

    def _move_leader(self, dt_s: float) -> None:
        if (
            self.state == MissionState.WAIT_FORMATION
            or self.state == MissionState.SETTLE_AT_CORNER
            or self.state == MissionState.HOLD_FOR_PLAN
        ):
            self.leader.stop()
            return
        if self.state == MissionState.PLAN or self.state == MissionState.RECHECK:
            self.leader.stop()
            return
        if self.state not in (
            MissionState.CRUISE,
            MissionState.MOVE_TO_CORNER,
            MissionState.MOVE_TO_GOAL,
        ):
            self.leader.stop()
            return
        if self.state == MissionState.CRUISE:
            target = self.config.goal_local
            stop_radius = self.config.mission.goal_radius_m
        elif self.state == MissionState.MOVE_TO_CORNER:
            if self.current_target is None:
                self._abort("corner state without target")
                return
            target = self.current_target
            stop_radius = self.config.mission.corner_reach_radius_m
        else:
            target = self.config.goal_local
            stop_radius = self.config.mission.goal_radius_m
        moved = self.leader.update(
            target,
            stop_radius,
            self.config.mission.cruise_speed_mps,
            self.config.simulation.leader_accel_mps2,
            dt_s,
        )
        self.leader_path_length_m += moved
        distance = self.leader.position.distance_to(target)
        if self.state == MissionState.MOVE_TO_CORNER and distance <= stop_radius + 1e-6:
            self.leader.stop()
            self.last_reached_corner = target
            self.visited_corners.append(target)
            self.logger.event(
                "corner_reached",
                self.t,
                self.state.value,
                corner=target.as_tuple(),
                remaining_distance_m=distance,
            )
            self._set_state(MissionState.SETTLE_AT_CORNER)
        elif self.state in (MissionState.CRUISE, MissionState.MOVE_TO_GOAL) and distance <= stop_radius:
            self.leader.stop()
            self.logger.event(
                "goal_reached",
                self.t,
                self.state.value,
                position=self.leader.position.as_tuple(),
                remaining_distance_m=distance,
            )
            self._set_state(MissionState.DONE)

    def _post_state_logic(self) -> None:
        if self.state == MissionState.WAIT_FORMATION:
            elapsed = self.t - self.state_enter_t
            formed = (
                not self.config.mission.wait_for_formation
                or (
                    self.formation.is_formed(
                        self.leader.position,
                        self._positions(),
                        self.config.mission.settle_radius_m,
                    )
                    and self._max_follower_speed() <= self.config.mission.settle_speed_mps
                )
            )
            if elapsed >= 1.0 and formed:
                self.current_target = self.config.goal_local
                self._set_state(MissionState.CRUISE)
            elif elapsed > self.config.mission.formation_timeout_s:
                self._abort("formation timeout")
        elif self.state == MissionState.SETTLE_AT_CORNER:
            elapsed = self.t - self.state_enter_t
            formed = (
                not self.config.mission.wait_for_formation
                or (
                    self.formation.is_formed(
                        self.leader.position,
                        self._positions(),
                        self.config.mission.settle_radius_m,
                    )
                    and self._max_follower_speed() <= self.config.mission.settle_speed_mps
                )
            )
            if elapsed >= self.config.controller.corner_settle_time_s and formed:
                self.logger.event(
                    "corner_settled",
                    self.t,
                    self.state.value,
                    corner=self.last_reached_corner.as_tuple()
                    if self.last_reached_corner is not None
                    else None,
                )
                self._set_state(MissionState.RECHECK)
            elif elapsed > self.config.mission.settle_timeout_s:
                self._abort("corner settle timeout")
        elif self.state == MissionState.HOLD_FOR_PLAN:
            elapsed = self.t - self.state_enter_t
            formed = (
                not self.config.mission.wait_for_formation
                or (
                    self.formation.is_formed(
                        self.leader.position,
                        self._positions(),
                        self.config.mission.settle_radius_m,
                    )
                    and self._max_follower_speed() <= self.config.mission.settle_speed_mps
                )
            )
            if elapsed >= self.config.controller.corner_settle_time_s and formed:
                self.logger.event(
                    "detection_hold_complete",
                    self.t,
                    self.state.value,
                    position=self.leader.position.as_tuple(),
                )
                self._set_state(MissionState.PLAN)
            elif elapsed > self.config.mission.settle_timeout_s:
                self._abort("detection hold timeout")

    def _step(self, dt_s: float) -> None:
        if self.state == MissionState.PLAN:
            self.current_target = None
            self._plan_after_detection()
        elif self.state == MissionState.RECHECK:
            self.current_target = None
            self._recheck_after_corner()

        self._move_leader(dt_s)
        self._update_followers(dt_s)
        self._update_detection()
        self._update_clearance_and_metrics()

        if not self.state.terminal:
            self._post_state_logic()

    def _log_sample(self) -> None:
        if self.state.terminal:
            self.logger.flush()
        self.logger.sample(
            t_s=self.t,
            state=self.state.value,
            positions=self._position_samples(),
            leader_target=(
                self.current_target.as_tuple()
                if self.current_target is not None
                else None
            ),
            formation_error=self._formation_errors(),
            clearance=self._clearances(),
            leader_speed_mps=self.leader.velocity.length(),
            detected=self.world.detected,
            extra={
                "leader_north_m": round(self.leader.position.x, 6),
                "leader_east_m": round(self.leader.position.y, 6),
                "planned_paths": len(self.plans),
            },
        )
        self.last_log_t = self.t

    def run(self) -> dict[str, Any]:
        self.logger.event(
            "mission_start",
            0.0,
            self.state.value,
            goal=self.config.goal_local.as_tuple(),
            obstacle_center=self.obstacle.center.as_tuple(),
            formation_radius_m=self.formation.max_offset_distance_m,
            envelope_margin_m=self.config.envelope_margin_m,
            leader_inflation_m=self.config.leader_inflation_m,
            formation_inflation_ceiling_m=self.config.formation_inflation_ceiling_m,
            planner_inflation_m=self.config.planner_inflation_m,
        )
        self._log_sample()
        dt_s = self.config.simulation.dt_s
        log_period = 1.0 / self.config.controller.log_rate_hz
        while not self.state.terminal:
            self._step(dt_s)
            self.t += dt_s
            if self.state.terminal or self.t - self.last_log_t >= log_period - 1e-9:
                self._log_sample()
            if self.t > self.config.mission.mission_timeout_s and not self.state.terminal:
                self._abort("mission timeout")
                self._log_sample()
                break
        if not self.state.terminal:
            self._abort("simulation loop ended")
        final_positions = self._position_samples()
        summary = {
            "mode": "dry_run",
            "config_name": self.config.name,
            "success": self.state == MissionState.DONE,
            "abort_reason": self.abort_reason,
            "state": self.state.value,
            "duration_s": round(self.t, 6),
            "detected": self.world.detected,
            "detection_t_s": self.detection_t_s,
            "detection_distance_m": self.detection_distance_m,
            "detection_samples": self.detection_samples,
            "planned_paths": len(self.plans),
            "corners_reached": len(self.visited_corners),
            "corners": [corner.as_tuple() for corner in self.visited_corners],
            "leader_path_length_m": round(self.leader_path_length_m, 6),
            "max_formation_error_m": round(self.max_formation_error_m, 6),
            "min_clearance_m": round(self.min_clearance_m, 6)
            if math.isfinite(self.min_clearance_m)
            else None,
            "selected_inflation_m": round(self.selected_inflation_m, 6),
            "leader_inflation_m": round(self.config.leader_inflation_m, 6),
            "formation_inflation_ceiling_m": round(
                self.config.formation_inflation_ceiling_m, 6
            ),
            "min_formation_corridor_clearance_m": (
                round(self.min_formation_corridor_clearance_m, 6)
                if math.isfinite(self.min_formation_corridor_clearance_m)
                else None
            ),
            "plan_alternatives": self.last_plan_alternatives,
            "min_clearance_by_sysid": {
                str(sysid): round(clearance, 6)
                for sysid, clearance in self.min_clearance_by_sysid.items()
            },
            "final_positions": {
                str(sysid): [round(value, 6) for value in position]
                for sysid, position in final_positions.items()
            },
            "run_dir": str(self.logger.run_dir),
        }
        self.logger.event("mission_end", self.t, self.state.value, summary=summary)
        return summary


def _parse_args() -> argparse.Namespace:
    default_config = Path(__file__).resolve().parent / "configs" / "home_with_obstacle.json"
    default_runs = Path(__file__).resolve().parent / "runs"
    parser = argparse.ArgumentParser(description="Run the swarm obstacle-avoidance experiment")
    parser.add_argument("--config", default=str(default_config), help="scenario JSON")
    parser.add_argument("--run-root", default=str(default_runs), help="run output root")
    parser.add_argument("--live", action="store_true", help="use MAVLink instead of dry-run")
    parser.add_argument("--no-plot", action="store_true", help="do not write summary plot")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    config = load_config(args.config)
    if args.live:
        from .controller import run_live

        return run_live(config, Path(args.config), Path(args.run_root), plot=not args.no_plot)

    logger = RunLogger(args.run_root, config, args.config)
    summary: dict[str, Any] = {"aborted": True, "run_dir": str(logger.run_dir)}
    try:
        simulator = DryRunSimulator(config, logger)
        summary = simulator.run()
    finally:
        run_dir = logger.close(summary)
    print(f"run directory: {run_dir}")
    print(
        "success={success} state={state} t={duration_s:.1f}s "
        "detected={detected} corners={corners_reached} "
        "min_clearance={min_clearance_m} max_formation_error={max_formation_error_m}".format(
            **summary
        )
    )
    alternatives = summary.get("plan_alternatives") or []
    for alternative in alternatives:
        print(
            "plan option length={length_m:.2f}m "
            "formation_ok={feasible_for_formation} min_clearance={min_clearance} "
            "selected={selected}".format(
                min_clearance=alternative.get("min_formation_clearance_m"),
                **alternative,
            )
        )
    if not args.no_plot:
        from .visualize import plot_run

        plot_path = run_dir / "summary.png"
        plot_run(config, run_dir, plot_path)
        print(f"plot: {plot_path}")
    return 0 if summary.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
