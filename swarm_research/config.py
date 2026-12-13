"""Configuration loading and validation."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .formation import FollowerOffset, Formation
from .geodesy import lat_lon_to_ned
from .geometry import OBB, Vec2


class ConfigError(ValueError):
    pass


def _as_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if not math.isfinite(result):
        raise ConfigError(f"{name} must be finite")
    return result


def _as_positive(value: Any, name: str) -> float:
    result = _as_float(value, name)
    if result <= 0.0:
        raise ConfigError(f"{name} must be positive")
    return result


def _as_non_negative(value: Any, name: str) -> float:
    result = _as_float(value, name)
    if result < 0.0:
        raise ConfigError(f"{name} must be non-negative")
    return result


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{name} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{name} must be an integer") from exc
    if result != value:
        raise ConfigError(f"{name} must be an integer")
    return result


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "on", "1"):
            return True
        if lowered in ("false", "no", "off", "0"):
            return False
    raise ConfigError(f"{name} must be a boolean")


def _as_vec2(value: Any, name: str) -> Vec2:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{name} must be a two-element array")
    return Vec2(_as_float(value[0], f"{name}[0]"), _as_float(value[1], f"{name}[1]"))


def _as_dict(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"{name} must be an object")
    return value


def _as_lat_lon(raw: dict[str, Any], name: str) -> tuple[float, float]:
    lat_deg = _as_float(raw.get("lat_deg"), f"{name}.lat_deg")
    lon_deg = _as_float(raw.get("lon_deg"), f"{name}.lon_deg")
    if not -90.0 <= lat_deg <= 90.0:
        raise ConfigError(f"{name}.lat_deg must be between -90 and 90")
    if not -180.0 <= lon_deg <= 180.0:
        raise ConfigError(f"{name}.lon_deg must be between -180 and 180")
    return lat_deg, lon_deg


@dataclass(frozen=True)
class VehicleConfig:
    leader_sysid: int
    followers: tuple[FollowerOffset, ...]

    @property
    def follower_sysids(self) -> tuple[int, ...]:
        return tuple(follower.sysid for follower in self.followers)

    @property
    def all_sysids(self) -> tuple[int, ...]:
        return (self.leader_sysid,) + self.follower_sysids

    def formation(self, r_safe_m: float, e_track_m: float) -> Formation:
        return Formation(
            leader_sysid=self.leader_sysid,
            followers=self.followers,
            r_safe_m=r_safe_m,
            e_track_m=e_track_m,
        )


@dataclass(frozen=True)
class MissionConfig:
    takeoff_altitude_m: float
    goal_offset_ned: Vec2
    obstacle: OBB
    detect_distance_m: float
    detect_vertical_margin_m: float
    r_safe_m: float
    e_track_m: float
    path_margin_m: float
    use_envelope: bool
    cruise_speed_mps: float
    wp_accel_mps2: float
    wp_radius_m: float
    corner_reach_radius_m: float
    goal_radius_m: float
    settle_radius_m: float
    settle_speed_mps: float
    settle_timeout_s: float
    formation_timeout_s: float
    mission_timeout_s: float
    takeoff_timeout_s: float
    wait_for_formation: bool
    r_warn_m: float
    r_abort_m: float


@dataclass(frozen=True)
class SiteConfig:
    start_lat_deg: float
    start_lon_deg: float
    start_alt_msl_m: float
    start_heading_deg: float
    goal_lat_deg: float
    goal_lon_deg: float
    obstacle_lat_deg: float
    obstacle_lon_deg: float

    @property
    def goal_offset_ned(self) -> Vec2:
        return lat_lon_to_ned(
            self.start_lat_deg,
            self.start_lon_deg,
            self.goal_lat_deg,
            self.goal_lon_deg,
        )

    @property
    def obstacle_offset_ned(self) -> Vec2:
        return lat_lon_to_ned(
            self.start_lat_deg,
            self.start_lon_deg,
            self.obstacle_lat_deg,
            self.obstacle_lon_deg,
        )


@dataclass(frozen=True)
class ControllerConfig:
    control_rate_hz: float
    telemetry_rate_hz: float
    log_rate_hz: float
    heartbeat_hz: float
    corner_settle_time_s: float
    mode_timeout_s: float
    arm_timeout_s: float
    param_timeout_s: float
    telemetry_timeout_s: float


@dataclass(frozen=True)
class MavlinkConfig:
    connection: str
    mcast_group: str
    mcast_port: int
    source_system: int
    source_component: int
    target_component: int
    message_interval_us: int


@dataclass(frozen=True)
class SimulationConfig:
    dt_s: float
    follower_tau_s: float
    follower_max_speed_mps: float
    leader_accel_mps2: float


@dataclass(frozen=True)
class SwarmConfig:
    name: str
    vehicles: VehicleConfig
    mission: MissionConfig
    controller: ControllerConfig
    mavlink: MavlinkConfig
    simulation: SimulationConfig
    site: SiteConfig | None = None

    @property
    def leader_sysid(self) -> int:
        return self.vehicles.leader_sysid

    @property
    def follower_sysids(self) -> tuple[int, ...]:
        return self.vehicles.follower_sysids

    @property
    def all_sysids(self) -> tuple[int, ...]:
        return self.vehicles.all_sysids

    @property
    def formation(self) -> Formation:
        return self.vehicles.formation(self.mission.r_safe_m, self.mission.e_track_m)

    @property
    def goal_local(self) -> Vec2:
        return self.mission.goal_offset_ned

    @property
    def obstacle_local(self) -> OBB:
        return self.mission.obstacle

    @property
    def envelope_margin_m(self) -> float:
        return self.formation.envelope_margin_m

    @property
    def planner_inflation_m(self) -> float:
        if self.mission.use_envelope:
            return self.envelope_margin_m + self.mission.path_margin_m
        return self.mission.r_safe_m + self.mission.e_track_m + self.mission.path_margin_m


def _parse_vehicles(raw: dict[str, Any]) -> VehicleConfig:
    leader_sysid = _as_int(raw.get("leader_sysid", 1), "vehicles.leader_sysid")
    follower_data = raw.get(
        "followers",
        [
            {"sysid": 2, "offset_ned": [-15.0, -15.0]},
            {"sysid": 3, "offset_ned": [-15.0, 15.0]},
        ],
    )
    if not isinstance(follower_data, list) or not follower_data:
        raise ConfigError("vehicles.followers must be a non-empty array")
    followers: list[FollowerOffset] = []
    for index, item in enumerate(follower_data):
        if not isinstance(item, dict):
            raise ConfigError(f"vehicles.followers[{index}] must be an object")
        sysid = _as_int(item.get("sysid"), f"vehicles.followers[{index}].sysid")
        offset = _as_vec2(
            item.get("offset_ned"),
            f"vehicles.followers[{index}].offset_ned",
        )
        followers.append(FollowerOffset(sysid=sysid, offset=offset))
    all_sysids = [leader_sysid] + [follower.sysid for follower in followers]
    if len(all_sysids) != len(set(all_sysids)):
        raise ConfigError("Vehicle sysids must be unique")
    return VehicleConfig(leader_sysid=leader_sysid, followers=tuple(followers))


def _parse_site(raw: dict[str, Any]) -> SiteConfig:
    start = _as_dict(raw.get("start"), "site.start")
    goal = _as_dict(raw.get("goal"), "site.goal")
    obstacle = _as_dict(raw.get("obstacle"), "site.obstacle")
    start_lat_deg, start_lon_deg = _as_lat_lon(start, "site.start")
    goal_lat_deg, goal_lon_deg = _as_lat_lon(goal, "site.goal")
    obstacle_lat_deg, obstacle_lon_deg = _as_lat_lon(obstacle, "site.obstacle")
    return SiteConfig(
        start_lat_deg=start_lat_deg,
        start_lon_deg=start_lon_deg,
        start_alt_msl_m=_as_float(
            start.get("alt_msl_m", 0.0),
            "site.start.alt_msl_m",
        ),
        start_heading_deg=_as_float(
            start.get("heading_deg", 0.0),
            "site.start.heading_deg",
        ),
        goal_lat_deg=goal_lat_deg,
        goal_lon_deg=goal_lon_deg,
        obstacle_lat_deg=obstacle_lat_deg,
        obstacle_lon_deg=obstacle_lon_deg,
    )


def _parse_mission(
    raw: dict[str, Any],
    site: SiteConfig | None = None,
) -> MissionConfig:
    obstacle_raw = _as_dict(raw.get("obstacle"), "mission.obstacle")
    if site is None:
        center = _as_vec2(
            obstacle_raw.get("center_offset_ned", [0.0, 0.0]),
            "mission.obstacle.center_offset_ned",
        )
    else:
        if "center_offset_ned" in obstacle_raw:
            raise ConfigError(
                "mission.obstacle.center_offset_ned cannot be combined with site"
            )
        center = site.obstacle_offset_ned
    if site is None:
        goal_offset_ned = _as_vec2(
            raw.get("goal_offset_ned"),
            "mission.goal_offset_ned",
        )
    else:
        if "goal_offset_ned" in raw:
            raise ConfigError("mission.goal_offset_ned cannot be combined with site")
        goal_offset_ned = site.goal_offset_ned
    obstacle = OBB(
        center=center,
        length=_as_positive(obstacle_raw.get("length_m"), "mission.obstacle.length_m"),
        width=_as_positive(obstacle_raw.get("width_m"), "mission.obstacle.width_m"),
        yaw_deg=_as_float(obstacle_raw.get("yaw_deg", 0.0), "mission.obstacle.yaw_deg"),
        bottom=_as_float(obstacle_raw.get("bottom_m", 0.0), "mission.obstacle.bottom_m"),
        top=_as_float(obstacle_raw.get("top_m", 30.0), "mission.obstacle.top_m"),
    )
    mission = MissionConfig(
        takeoff_altitude_m=_as_positive(
            raw.get("takeoff_altitude_m", 20.0),
            "mission.takeoff_altitude_m",
        ),
        goal_offset_ned=goal_offset_ned,
        obstacle=obstacle,
        detect_distance_m=_as_positive(
            raw.get("detect_distance_m", 100.0),
            "mission.detect_distance_m",
        ),
        detect_vertical_margin_m=_as_non_negative(
            raw.get("detect_vertical_margin_m", 1.0),
            "mission.detect_vertical_margin_m",
        ),
        r_safe_m=_as_non_negative(raw.get("r_safe_m", 5.0), "mission.r_safe_m"),
        e_track_m=_as_non_negative(raw.get("e_track_m", 3.0), "mission.e_track_m"),
        path_margin_m=_as_non_negative(
            raw.get("path_margin_m", 0.1),
            "mission.path_margin_m",
        ),
        use_envelope=_as_bool(raw.get("use_envelope", True), "mission.use_envelope"),
        cruise_speed_mps=_as_positive(
            raw.get("cruise_speed_mps", 5.0),
            "mission.cruise_speed_mps",
        ),
        wp_accel_mps2=_as_positive(
            raw.get("wp_accel_mps2", 2.5),
            "mission.wp_accel_mps2",
        ),
        wp_radius_m=_as_positive(raw.get("wp_radius_m", 1.5), "mission.wp_radius_m"),
        corner_reach_radius_m=_as_positive(
            raw.get("corner_reach_radius_m", 4.0),
            "mission.corner_reach_radius_m",
        ),
        goal_radius_m=_as_positive(raw.get("goal_radius_m", 5.0), "mission.goal_radius_m"),
        settle_radius_m=_as_positive(
            raw.get("settle_radius_m", 5.0),
            "mission.settle_radius_m",
        ),
        settle_speed_mps=_as_non_negative(
            raw.get("settle_speed_mps", 1.0),
            "mission.settle_speed_mps",
        ),
        settle_timeout_s=_as_positive(
            raw.get("settle_timeout_s", 20.0),
            "mission.settle_timeout_s",
        ),
        formation_timeout_s=_as_positive(
            raw.get("formation_timeout_s", 60.0),
            "mission.formation_timeout_s",
        ),
        mission_timeout_s=_as_positive(
            raw.get("mission_timeout_s", 300.0),
            "mission.mission_timeout_s",
        ),
        takeoff_timeout_s=_as_positive(
            raw.get("takeoff_timeout_s", 60.0),
            "mission.takeoff_timeout_s",
        ),
        wait_for_formation=_as_bool(
            raw.get("wait_for_formation", True),
            "mission.wait_for_formation",
        ),
        r_warn_m=_as_non_negative(raw.get("r_warn_m", 3.0), "mission.r_warn_m"),
        r_abort_m=_as_non_negative(raw.get("r_abort_m", 1.0), "mission.r_abort_m"),
    )
    if mission.r_abort_m > mission.r_warn_m:
        raise ConfigError("mission.r_abort_m must not exceed mission.r_warn_m")
    return mission


def _parse_controller(raw: dict[str, Any]) -> ControllerConfig:
    return ControllerConfig(
        control_rate_hz=_as_positive(
            raw.get("control_rate_hz", 10.0),
            "controller.control_rate_hz",
        ),
        telemetry_rate_hz=_as_positive(
            raw.get("telemetry_rate_hz", 10.0),
            "controller.telemetry_rate_hz",
        ),
        log_rate_hz=_as_positive(raw.get("log_rate_hz", 10.0), "controller.log_rate_hz"),
        heartbeat_hz=_as_positive(raw.get("heartbeat_hz", 1.0), "controller.heartbeat_hz"),
        corner_settle_time_s=_as_non_negative(
            raw.get("corner_settle_time_s", 1.0),
            "controller.corner_settle_time_s",
        ),
        mode_timeout_s=_as_positive(raw.get("mode_timeout_s", 10.0), "controller.mode_timeout_s"),
        arm_timeout_s=_as_positive(raw.get("arm_timeout_s", 30.0), "controller.arm_timeout_s"),
        param_timeout_s=_as_positive(
            raw.get("param_timeout_s", 5.0),
            "controller.param_timeout_s",
        ),
        telemetry_timeout_s=_as_positive(
            raw.get("telemetry_timeout_s", 2.0),
            "controller.telemetry_timeout_s",
        ),
    )


def _parse_mavlink(raw: dict[str, Any]) -> MavlinkConfig:
    return MavlinkConfig(
        connection=str(raw.get("connection", "mcast:")),
        mcast_group=str(raw.get("mcast_group", "239.255.145.50")),
        mcast_port=_as_int(raw.get("mcast_port", 14550), "mavlink.mcast_port"),
        source_system=_as_int(raw.get("source_system", 250), "mavlink.source_system"),
        source_component=_as_int(
            raw.get("source_component", 191),
            "mavlink.source_component",
        ),
        target_component=_as_int(
            raw.get("target_component", 1),
            "mavlink.target_component",
        ),
        message_interval_us=_as_int(
            raw.get("message_interval_us", 100000),
            "mavlink.message_interval_us",
        ),
    )


def _parse_simulation(raw: dict[str, Any]) -> SimulationConfig:
    return SimulationConfig(
        dt_s=_as_positive(raw.get("dt_s", 0.05), "simulation.dt_s"),
        follower_tau_s=_as_positive(
            raw.get("follower_tau_s", 0.7),
            "simulation.follower_tau_s",
        ),
        follower_max_speed_mps=_as_positive(
            raw.get("follower_max_speed_mps", 8.0),
            "simulation.follower_max_speed_mps",
        ),
        leader_accel_mps2=_as_positive(
            raw.get("leader_accel_mps2", 2.5),
            "simulation.leader_accel_mps2",
        ),
    )


def config_from_dict(raw: dict[str, Any]) -> SwarmConfig:
    if not isinstance(raw, dict):
        raise ConfigError("configuration root must be an object")
    site_raw = raw.get("site")
    site = None if site_raw is None else _parse_site(_as_dict(site_raw, "site"))
    vehicles = _parse_vehicles(_as_dict(raw.get("vehicles"), "vehicles"))
    mission = _parse_mission(_as_dict(raw.get("mission"), "mission"), site)
    controller = _parse_controller(_as_dict(raw.get("controller"), "controller"))
    mavlink = _parse_mavlink(_as_dict(raw.get("mavlink"), "mavlink"))
    simulation = _parse_simulation(_as_dict(raw.get("simulation"), "simulation"))
    return SwarmConfig(
        name=str(raw.get("name", "swarm_research")),
        vehicles=vehicles,
        mission=mission,
        controller=controller,
        mavlink=mavlink,
        simulation=simulation,
        site=site,
    )


def load_config(path: str | Path) -> SwarmConfig:
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except OSError as exc:
        raise ConfigError(f"cannot read config {config_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {config_path}: {exc}") from exc
    return config_from_dict(raw)
