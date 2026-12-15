"""MAVLink mission controller for the three-vehicle SITL experiment."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

from pymavlink import mavutil

from .config import SwarmConfig
from .detector import ObstacleWorld
from .formation import Formation
from .geometry import OBB, Vec2
from .logging_utils import RunLogger
from .mavlink_io import LocalFrame, MavlinkLink
from .mission import MissionState
from .planner import (
    PathPlan,
    PlanningError,
    plan_with_formation,
)


class SwarmController:
    def __init__(self, config: SwarmConfig, logger: RunLogger) -> None:
        self.config = config
        self.logger = logger
        self.link = MavlinkLink(config.mavlink)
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
        self.frame: LocalFrame | None = None
        self.state = MissionState.INIT
        self.state_enter_t = 0.0
        self.t = 0.0
        self.start_wall = time.monotonic()
        self.mission_start_wall: float | None = None
        self.current_target: Vec2 | None = None
        self.last_sent_target: Vec2 | None = None
        self.last_reached_corner: Vec2 | None = None
        self.visited_corners: list[Vec2] = []
        self.plans: list[PathPlan] = []
        self.detection_t_s: float | None = None
        self.detection_distance_m: float | None = None
        self.leader_path_length_m = 0.0
        self.last_leader_position: Vec2 | None = None
        self.max_formation_error_m = 0.0
        self.min_clearance_m = math.inf
        self.min_clearance_by_sysid: dict[int, float] = {
            sysid: math.inf for sysid in config.all_sysids
        }
        self.abort_reason: str | None = None
        self.unhandled_exception = False
        self.formation_ok_since: float | None = None
        self.last_log_t = -math.inf

    @property
    def altitude_m(self) -> float:
        return self.config.mission.takeoff_altitude_m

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

    def _leader_position(self) -> Vec2 | None:
        if self.frame is None:
            return None
        leader = self.link.vehicles.get(self.config.leader_sysid)
        if leader is None or not leader.has_position:
            return None
        return leader.local_position(self.frame)

    def _positions(self) -> dict[int, Vec2]:
        if self.frame is None:
            return {}
        positions: dict[int, Vec2] = {}
        for sysid in self.config.all_sysids:
            vehicle = self.link.vehicles.get(sysid)
            if vehicle is not None and vehicle.has_position:
                positions[sysid] = vehicle.local_position(self.frame)
        return positions

    def _position_samples(self) -> dict[int, tuple[float, float, float]]:
        samples: dict[int, tuple[float, float, float]] = {}
        positions = self._positions()
        for sysid in self.config.all_sysids:
            vehicle = self.link.vehicles.get(sysid)
            position = positions.get(sysid)
            if position is None:
                continue
            altitude = (
                vehicle.relative_alt_m
                if vehicle is not None and vehicle.relative_alt_m is not None
                else self.altitude_m
            )
            samples[sysid] = (position.x, position.y, altitude)
        return samples

    def _follower_speed_max(self) -> float:
        speeds = [
            vehicle.speed_xy_mps
            for sysid, vehicle in self.link.vehicles.items()
            if sysid in self.config.follower_sysids
        ]
        return max(speeds, default=0.0)

    def _formation_errors(self) -> dict[int, float]:
        leader_position = self._leader_position()
        if leader_position is None:
            return {sysid: math.inf for sysid in self.config.follower_sysids}
        return self.formation.errors(leader_position, self._positions())

    def _update_tracking(self) -> None:
        self.t = time.monotonic() - self.start_wall
        leader_position = self._leader_position()
        if leader_position is not None:
            if self.last_leader_position is not None and self.state in (
                MissionState.CRUISE,
                MissionState.MOVE_TO_CORNER,
                MissionState.MOVE_TO_GOAL,
            ):
                self.leader_path_length_m += leader_position.distance_to(
                    self.last_leader_position
                )
            self.last_leader_position = leader_position

    def _update_detection(self) -> None:
        leader_position = self._leader_position()
        leader = self.link.vehicles.get(self.config.leader_sysid)
        if leader_position is None or leader is None:
            return
        altitude = leader.relative_alt_m if leader.relative_alt_m is not None else self.altitude_m
        events = self.world.update(leader_position, altitude)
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
        if events and self.state == MissionState.CRUISE:
            self._send_hold()
            self.logger.event(
                "detection_hold",
                self.t,
                self.state.value,
                position=leader_position.as_tuple(),
            )
            self._set_state(MissionState.HOLD_FOR_PLAN)

    def _update_clearance(self) -> None:
        formation_errors = self._formation_errors()
        if formation_errors and self.state not in (
            MissionState.INIT,
            MissionState.WAIT_FORMATION,
        ):
            self.max_formation_error_m = max(
                self.max_formation_error_m,
                max(formation_errors.values()),
            )
        clearances = {
            sysid: self.obstacle.distance_to_point(position)
            for sysid, position in self._positions().items()
        }
        for sysid, clearance in clearances.items():
            self.min_clearance_by_sysid[sysid] = min(
                self.min_clearance_by_sysid[sysid],
                clearance,
            )
            self.min_clearance_m = min(self.min_clearance_m, clearance)
            if clearance < self.config.mission.r_abort_m:
                self._abort(f"sysid {sysid} clearance {clearance:.2f} m below abort limit")
                return

    def _check_telemetry(self) -> None:
        now = time.monotonic()
        for sysid in self.config.all_sysids:
            vehicle = self.link.vehicles.get(sysid)
            if vehicle is None or vehicle.age_position_s(now) > self.config.controller.telemetry_timeout_s:
                self._abort(f"telemetry timeout for sysid {sysid}")
                return

    def _check_timeouts(self) -> None:
        if (
            self.mission_start_wall is not None
            and time.monotonic() - self.mission_start_wall > self.config.mission.mission_timeout_s
        ):
            self._abort("mission timeout")

    def _send_leader_target(self, target: Vec2) -> None:
        if self.last_sent_target is not None and target.distance_to(self.last_sent_target) < 0.01:
            return
        if self.frame is None:
            return
        self.link.send_position_target(
            self.config.leader_sysid,
            self.frame,
            target,
            self.altitude_m,
        )
        self.last_sent_target = target
        self.current_target = target
        self.logger.event(
            "target_sent",
            self.t,
            self.state.value,
            target=target.as_tuple(),
        )

    def _send_hold(self) -> None:
        leader_position = self._leader_position()
        if leader_position is None:
            return
        self._send_leader_target(leader_position)

    def _connected_formation_ok(self) -> bool:
        leader_position = self._leader_position()
        if leader_position is None:
            return False
        formed = self.formation.is_formed(
            leader_position,
            self._positions(),
            self.config.mission.settle_radius_m,
        )
        return formed and self._follower_speed_max() <= self.config.mission.settle_speed_mps

    def _post_state_logic(self) -> None:
        if self.state == MissionState.WAIT_FORMATION:
            if not self.config.mission.wait_for_formation:
                if self.t - self.state_enter_t >= 1.0:
                    self.mission_start_wall = time.monotonic()
                    self._set_state(MissionState.CRUISE)
                return
            if self._connected_formation_ok():
                if self.formation_ok_since is None:
                    self.formation_ok_since = self.t
                if self.t - self.formation_ok_since >= 3.0:
                    self.mission_start_wall = time.monotonic()
                    self._set_state(MissionState.CRUISE)
            else:
                self.formation_ok_since = None
            if self.t - self.state_enter_t > self.config.mission.formation_timeout_s:
                self._abort("formation timeout")
        elif self.state == MissionState.SETTLE_AT_CORNER:
            elapsed = self.t - self.state_enter_t
            formed = (
                not self.config.mission.wait_for_formation
                or self._connected_formation_ok()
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
            leader = self.link.vehicles.get(self.config.leader_sysid)
            leader_slow = leader is not None and leader.speed_xy_mps <= self.config.mission.settle_speed_mps
            formed = (
                not self.config.mission.wait_for_formation
                or (self._connected_formation_ok() and leader_slow)
            )
            if elapsed >= self.config.controller.corner_settle_time_s and formed:
                leader_position = self._leader_position()
                self.logger.event(
                    "detection_hold_complete",
                    self.t,
                    self.state.value,
                    position=leader_position.as_tuple() if leader_position is not None else None,
                )
                self._set_state(MissionState.PLAN)
            elif elapsed > self.config.mission.settle_timeout_s:
                self._abort("detection hold timeout")

    def _control_state(self) -> None:
        leader_position = self._leader_position()
        if leader_position is None:
            return
        if self.state == MissionState.WAIT_FORMATION:
            return
        if self.state == MissionState.CRUISE:
            self._send_leader_target(self.config.goal_local)
            if leader_position.distance_to(self.config.goal_local) <= self.config.mission.goal_radius_m:
                self._send_hold()
                self._set_state(MissionState.DONE)
        elif self.state == MissionState.HOLD_FOR_PLAN:
            self._send_hold()
        elif self.state == MissionState.PLAN:
            self._make_plan("detected", leader_position, [])
        elif self.state == MissionState.MOVE_TO_CORNER:
            if self.current_target is None:
                self._abort("corner state without target")
                return
            self._send_leader_target(self.current_target)
            distance = leader_position.distance_to(self.current_target)
            leader = self.link.vehicles.get(self.config.leader_sysid)
            altitude_ok = (
                leader is not None
                and leader.relative_alt_m is not None
                and abs(leader.relative_alt_m - self.altitude_m) <= 2.0
            )
            if distance <= self.config.mission.corner_reach_radius_m and altitude_ok:
                self.last_reached_corner = self.current_target
                self.visited_corners.append(self.current_target)
                self.logger.event(
                    "corner_reached",
                    self.t,
                    self.state.value,
                    corner=self.current_target.as_tuple(),
                    remaining_distance_m=distance,
                )
                self._send_hold()
                self._set_state(MissionState.SETTLE_AT_CORNER)
        elif self.state == MissionState.SETTLE_AT_CORNER:
            pass
        elif self.state == MissionState.RECHECK:
            if self.last_reached_corner is None:
                self._abort("recheck without a reached corner")
                return
            self._make_plan("recheck", self.last_reached_corner, self.visited_corners)
        elif self.state == MissionState.MOVE_TO_GOAL:
            self._send_leader_target(self.config.goal_local)
            if leader_position.distance_to(self.config.goal_local) <= self.config.mission.goal_radius_m:
                self._send_hold()
                self.logger.event(
                    "goal_reached",
                    self.t,
                    self.state.value,
                    position=leader_position.as_tuple(),
                )
                self._set_state(MissionState.DONE)

    def _log_status_texts(self) -> None:
        for text in self.link.pop_status_texts():
            self.logger.event(
                "statustext",
                self.t,
                self.state.value,
                sysid=text.sysid,
                severity=text.severity,
                text=text.text,
            )

    def _log_sample_if_due(self) -> None:
        period = 1.0 / self.config.controller.log_rate_hz
        if self.t - self.last_log_t >= period or self.state.terminal:
            self._log_sample()
            self.last_log_t = self.t

    def _log_sample(self) -> None:
        positions = self._position_samples()
        formation_errors = self._formation_errors()
        clearances = {
            sysid: self.obstacle.distance_to_point(position)
            for sysid, position in self._positions().items()
        }
        leader = self.link.vehicles.get(self.config.leader_sysid)
        self.logger.sample(
            t_s=self.t,
            state=self.state.value,
            positions=positions,
            leader_target=(
                self.current_target.as_tuple()
                if self.current_target is not None
                else None
            ),
            formation_error=formation_errors,
            clearance=clearances,
            leader_speed_mps=leader.speed_xy_mps if leader is not None else 0.0,
            detected=self.world.detected,
            extra={
                "planned_paths": len(self.plans),
                "leader_mode": leader.mode_name if leader is not None else None,
                "leader_armed": leader.armed if leader is not None else None,
            },
        )

    def _configure_params(self) -> None:
        common = {
            "WP_SPD": self.config.mission.cruise_speed_mps,
            "WP_ACC": self.config.mission.wp_accel_mps2,
            "WP_RADIUS_M": self.config.mission.wp_radius_m,
            "ATC_ANGLE_MAX": self.config.mission.angle_max_deg,
            "GUID_OPTIONS": 0.0,
            "OA_TYPE": 0.0,
            "FENCE_ENABLE": 0.0,
            "FS_GCS_ENABLE": 0.0,
        }
        echoed: dict[int, dict[str, float]] = {}
        for sysid in self.config.all_sysids:
            echoed[sysid] = {}
            for name, value in common.items():
                echoed[sysid][name] = self.link.set_param(
                    sysid,
                    name,
                    value,
                    self.config.controller.param_timeout_s,
                )
        for follower in self.formation.followers:
            params = {
                "FOLL_ENABLE": 1.0,
                "FOLL_SYSID": float(self.config.leader_sysid),
                "FOLL_OFS_TYPE": 0.0,
                "FOLL_OFS_X": follower.offset.x,
                "FOLL_OFS_Y": follower.offset.y,
                "FOLL_OFS_Z": 0.0,
                "FOLL_DIST_MAX": 0.0,
                "FOLL_YAW_BEHAVE": 2.0,
                "FOLL_ALT_TYPE": 1.0,
            }
            for name, value in params.items():
                self.link.set_param(
                    follower.sysid,
                    name,
                    value,
                    self.config.controller.param_timeout_s,
                )
        self.logger.event(
            "params_configured_values",
            self.t,
            self.state.value,
            requested=common,
            echoed=echoed,
        )

    def _startup(self) -> None:
        self.logger.event(
            "live_startup",
            self.t,
            self.state.value,
            sysids=list(self.config.all_sysids),
            connection=self.link._connection_string(),
        )
        self.link.connect(self.config.all_sysids, timeout_s=30.0)
        for sysid in self.config.all_sysids:
            vehicle = self.link.vehicle(sysid)
            self.logger.event(
                "heartbeat",
                self.t,
                self.state.value,
                sysid=sysid,
                mode=vehicle.mode_name,
            )
            self.link.request_message_interval(
                sysid,
                mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT,
                self.config.mavlink.message_interval_us,
            )
        self._configure_params()
        self.logger.event("params_configured", self.t, self.state.value)
        for sysid in self.config.all_sysids:
            self.link.set_mode(sysid, "GUIDED", self.config.controller.mode_timeout_s)
        for sysid in self.config.all_sysids:
            self.link.arm(sysid, self.config.controller.arm_timeout_s)
        self.logger.event("armed", self.t, self.state.value)
        for sysid in self.config.all_sysids:
            self.link.takeoff_command(
                sysid,
                self.config.mission.takeoff_altitude_m,
            )
        for sysid in self.config.all_sysids:
            self.link.wait_for_takeoff(
                sysid,
                self.config.mission.takeoff_altitude_m,
                self.config.mission.takeoff_timeout_s,
            )
        self.logger.event("takeoff_complete", self.t, self.state.value)
        time.sleep(2.0)
        self.link.pump(heartbeat_hz=self.config.controller.heartbeat_hz)
        leader = self.link.vehicle(self.config.leader_sysid)
        if leader.lat_deg is None or leader.lon_deg is None or leader.alt_msl_m is None:
            raise RuntimeError("leader position is not available after takeoff")
        self.frame = LocalFrame(
            origin_lat_deg=leader.lat_deg,
            origin_lon_deg=leader.lon_deg,
            origin_alt_m=leader.alt_msl_m,
        )
        self.last_leader_position = Vec2(0.0, 0.0)
        self.logger.event(
            "origin_set",
            self.t,
            self.state.value,
            origin_lat_deg=self.frame.origin_lat_deg,
            origin_lon_deg=self.frame.origin_lon_deg,
            origin_alt_msl_m=self.frame.origin_alt_m,
        )
        for sysid in self.config.follower_sysids:
            self.link.set_mode(sysid, "FOLLOW", self.config.controller.mode_timeout_s)
        self.logger.event("followers_in_follow", self.t, self.state.value)
        self._update_tracking()
        self._set_state(MissionState.WAIT_FORMATION)

    def _terminal_action(self) -> str:
        if self.state == MissionState.DONE and self.abort_reason is None:
            return "hold"
        if self.unhandled_exception:
            return "land"
        return "loiter"

    def _vehicle_modes(self) -> dict[int, str | None]:
        modes: dict[int, str | None] = {}
        for sysid in self.config.all_sysids:
            vehicle = self.link.vehicles.get(sysid)
            modes[sysid] = vehicle.mode_name if vehicle is not None else None
        return modes

    def _hold_formation(self) -> None:
        if self.link.conn is None:
            return
        self._send_hold()
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            self.link.pump(heartbeat_hz=self.config.controller.heartbeat_hz, timeout_s=0.05)
        self._update_tracking()
        self.logger.event(
            "formation_hold",
            self.t,
            self.state.value,
            modes={str(sysid): mode for sysid, mode in self._vehicle_modes().items()},
        )

    def _safe_mode(self, mode_name: str) -> None:
        if self.link.conn is None:
            return
        event_name = mode_name.lower()
        for sysid in self.config.all_sysids:
            try:
                self.link.set_mode(sysid, mode_name, timeout_s=5.0)
                self.logger.event(event_name, self.t, self.state.value, sysid=sysid)
            except Exception as exc:
                self.logger.event(
                    f"{event_name}_failed",
                    self.t,
                    self.state.value,
                    sysid=sysid,
                    error=str(exc),
                )
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            self.link.pump(heartbeat_hz=self.config.controller.heartbeat_hz, timeout_s=0.05)
        self._update_tracking()

    def _safe_loiter(self) -> None:
        self._safe_mode("LOITER")

    def _safe_land(self) -> None:
        self._safe_mode("LAND")

    def run(self) -> dict[str, Any]:
        self.logger.event(
            "live_start",
            self.t,
            self.state.value,
            goal=self.config.goal_local.as_tuple(),
            obstacle_center=self.obstacle.center.as_tuple(),
            leader_inflation_m=self.config.leader_inflation_m,
            formation_inflation_ceiling_m=self.config.formation_inflation_ceiling_m,
            planner_inflation_m=self.config.planner_inflation_m,
        )
        try:
            self._startup()
            self._log_sample()
            while not self.state.terminal:
                loop_start = time.monotonic()
                self.link.pump(heartbeat_hz=self.config.controller.heartbeat_hz)
                self._update_tracking()
                self._check_telemetry()
                if not self.state.terminal:
                    self._update_detection()
                if not self.state.terminal:
                    self._update_clearance()
                if not self.state.terminal:
                    self._post_state_logic()
                if not self.state.terminal:
                    self._control_state()
                self._log_status_texts()
                self._log_sample_if_due()
                if not self.state.terminal:
                    self._check_timeouts()
                remaining = (
                    1.0 / self.config.controller.control_rate_hz
                    - (time.monotonic() - loop_start)
                )
                if remaining > 0.0:
                    time.sleep(remaining)
        except Exception as exc:
            self._log_status_texts()
            self.abort_reason = f"{type(exc).__name__}: {exc}"
            self.unhandled_exception = True
            self.logger.event(
                "controller_exception",
                self.t,
                self.state.value,
                error=str(exc),
                exception_type=type(exc).__name__,
            )
            self._set_state(MissionState.ABORT)
        finally:
            terminal_action = self._terminal_action()
            try:
                if terminal_action == "hold":
                    self._hold_formation()
                elif terminal_action == "land":
                    self._safe_land()
                else:
                    self._safe_loiter()
            except Exception as exc:
                self.logger.event(
                    "terminal_action_failed",
                    self.t,
                    self.state.value,
                    action=terminal_action,
                    error=str(exc),
                    exception_type=type(exc).__name__,
                )
            self._update_tracking()
            self._log_sample()
            final_positions = self._position_samples()
            final_modes = self._vehicle_modes()
            summary = {
                "mode": "live",
                "config_name": self.config.name,
                "success": self.state == MissionState.DONE and self.abort_reason is None,
                "abort_reason": self.abort_reason,
                "state": self.state.value,
                "duration_s": round(self.t, 6),
                "detected": self.world.detected,
                "detection_t_s": self.detection_t_s,
                "detection_distance_m": self.detection_distance_m,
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
                "terminal_action": terminal_action,
                "final_modes": {
                    str(sysid): mode for sysid, mode in final_modes.items()
                },
                "final_positions": {
                    str(sysid): [round(value, 6) for value in position]
                    for sysid, position in final_positions.items()
                },
                "run_dir": str(self.logger.run_dir),
            }
            self.logger.event(
                "mission_end",
                self.t,
                self.state.value,
                summary=summary,
            )
            self.link.close()
        return summary


def run_live(
    config: SwarmConfig,
    config_path: Path,
    run_root: Path,
    plot: bool = True,
) -> int:
    logger = RunLogger(run_root, config, config_path)
    summary: dict[str, Any] = {"aborted": True, "run_dir": str(logger.run_dir)}
    try:
        controller = SwarmController(config, logger)
        summary = controller.run()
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
    if plot:
        from .visualize import plot_run

        plot_path = run_dir / "summary.png"
        plot_run(config, run_dir, plot_path)
        print(f"plot: {plot_path}")
    return 0 if summary.get("success") else 1
