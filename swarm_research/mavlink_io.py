"""Small MAVLink adapter for the three-vehicle SITL experiment."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

from pymavlink import mavutil

from .config import MavlinkConfig
from .geometry import Vec2

EARTH_RADIUS_M = 6371000.0
MODE_NAME_TO_NUMBER = {name: number for number, name in mavutil.mode_mapping_acm.items()}


@dataclass(frozen=True)
class LocalFrame:
    origin_lat_deg: float
    origin_lon_deg: float
    origin_alt_m: float

    def to_local(self, lat_deg: float, lon_deg: float) -> Vec2:
        north = math.radians(lat_deg - self.origin_lat_deg) * EARTH_RADIUS_M
        east = (
            math.radians(lon_deg - self.origin_lon_deg)
            * EARTH_RADIUS_M
            * math.cos(math.radians(self.origin_lat_deg))
        )
        return Vec2(north, east)

    def to_global(self, local: Vec2) -> tuple[float, float]:
        lat_deg = self.origin_lat_deg + math.degrees(local.x / EARTH_RADIUS_M)
        lon_deg = self.origin_lon_deg + math.degrees(
            local.y / (EARTH_RADIUS_M * math.cos(math.radians(self.origin_lat_deg)))
        )
        return lat_deg, lon_deg


@dataclass
class VehicleData:
    sysid: int
    mode_number: int | None = None
    mode_name: str = "UNKNOWN"
    armed: bool = False
    lat_deg: float | None = None
    lon_deg: float | None = None
    alt_msl_m: float | None = None
    relative_alt_m: float | None = None
    vx_mps: float = 0.0
    vy_mps: float = 0.0
    vz_mps: float = 0.0
    heading_deg: float | None = None
    last_heartbeat_wall: float | None = None
    last_position_wall: float | None = None

    @property
    def has_position(self) -> bool:
        return self.lat_deg is not None and self.lon_deg is not None

    @property
    def speed_xy_mps(self) -> float:
        return math.hypot(self.vx_mps, self.vy_mps)

    def local_position(self, frame: LocalFrame) -> Vec2:
        if self.lat_deg is None or self.lon_deg is None:
            raise RuntimeError(f"sysid {self.sysid} has no position")
        return frame.to_local(self.lat_deg, self.lon_deg)

    def age_position_s(self, now: float | None = None) -> float:
        if self.last_position_wall is None:
            return math.inf
        return (time.monotonic() if now is None else now) - self.last_position_wall


@dataclass
class StatusText:
    sysid: int
    severity: int
    text: str
    wall_time: float = field(default_factory=time.monotonic)


class MavlinkLink:
    def __init__(self, config: MavlinkConfig) -> None:
        self.config = config
        self.conn = None
        self.vehicles: dict[int, VehicleData] = {}
        self.acks: dict[tuple[int, int], tuple[int, float]] = {}
        self.param_values: dict[tuple[int, str], float] = {}
        self.param_wall: dict[tuple[int, str], float] = {}
        self.status_texts: list[StatusText] = []
        self._last_heartbeat_wall = 0.0

    def vehicle(self, sysid: int) -> VehicleData:
        if sysid not in self.vehicles:
            self.vehicles[sysid] = VehicleData(sysid=sysid)
        return self.vehicles[sysid]

    def _connection_string(self) -> str:
        if self.config.connection in ("mcast", "mcast:"):
            return f"mcast:{self.config.mcast_group}:{self.config.mcast_port}"
        return self.config.connection

    def connect(self, sysids: tuple[int, ...], timeout_s: float = 30.0) -> None:
        for sysid in sysids:
            self.vehicle(sysid)
        self.conn = mavutil.mavlink_connection(
            self._connection_string(),
            source_system=self.config.source_system,
            source_component=self.config.source_component,
        )
        self.wait_for(
            lambda: all(
                self.vehicles[sysid].last_heartbeat_wall is not None for sysid in sysids
            ),
            timeout_s,
            "vehicle heartbeats",
        )

    def close(self) -> None:
        if self.conn is not None:
            self.conn.close()
            self.conn = None

    def send_heartbeat(self) -> None:
        if self.conn is None:
            return
        self.conn.mav.heartbeat_send(
            mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            mavutil.mavlink.MAV_STATE_ACTIVE,
        )
        self._last_heartbeat_wall = time.monotonic()

    def _maybe_send_heartbeat(self, heartbeat_hz: float) -> None:
        if time.monotonic() - self._last_heartbeat_wall >= 1.0 / heartbeat_hz:
            self.send_heartbeat()

    def pump(self, heartbeat_hz: float = 1.0, timeout_s: float = 0.0) -> None:
        if self.conn is None:
            return
        if timeout_s > 0.0:
            message = self.conn.recv_match(blocking=True, timeout=timeout_s)
            if message is not None:
                self._handle(message)
        else:
            for _ in range(1000):
                message = self.conn.recv_match(blocking=False)
                if message is None:
                    break
                self._handle(message)
        self._maybe_send_heartbeat(heartbeat_hz)

    def wait_for(
        self,
        predicate: Callable[[], bool],
        timeout_s: float,
        description: str,
        heartbeat_hz: float = 1.0,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            self.pump(heartbeat_hz=heartbeat_hz, timeout_s=0.05)
        if not predicate():
            raise TimeoutError(f"timeout waiting for {description}")

    def _handle(self, message) -> None:
        source_sysid = message.get_srcSystem()
        if source_sysid not in self.vehicles:
            return
        now = time.monotonic()
        vehicle = self.vehicles[source_sysid]
        message_type = message.get_type()
        if message_type == "HEARTBEAT":
            vehicle.mode_number = message.custom_mode
            vehicle.mode_name = mavutil.mode_mapping_acm.get(
                message.custom_mode,
                f"MODE_{message.custom_mode}",
            )
            vehicle.armed = bool(
                message.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
            )
            vehicle.last_heartbeat_wall = now
        elif message_type == "GLOBAL_POSITION_INT":
            if message.lat == 0 and message.lon == 0:
                return
            vehicle.lat_deg = message.lat / 1e7
            vehicle.lon_deg = message.lon / 1e7
            vehicle.alt_msl_m = message.alt / 1000.0
            vehicle.relative_alt_m = message.relative_alt / 1000.0
            vehicle.vx_mps = message.vx / 100.0
            vehicle.vy_mps = message.vy / 100.0
            vehicle.vz_mps = message.vz / 100.0
            vehicle.heading_deg = (
                message.hdg / 100.0 if message.hdg != 65535 else None
            )
            vehicle.last_position_wall = now
        elif message_type == "COMMAND_ACK":
            self.acks[(source_sysid, message.command)] = (message.result, now)
        elif message_type == "PARAM_VALUE":
            param_id = message.param_id
            if isinstance(param_id, bytes):
                param_id = param_id.decode("ascii", errors="ignore")
            param_id = str(param_id).rstrip("\x00")
            key = (source_sysid, param_id)
            self.param_values[key] = message.param_value
            self.param_wall[key] = now
        elif message_type == "STATUSTEXT":
            text = message.text
            if isinstance(text, bytes):
                text = text.decode("ascii", errors="ignore")
            self.status_texts.append(
                StatusText(
                    sysid=source_sysid,
                    severity=message.severity,
                    text=str(text).rstrip("\x00"),
                )
            )

    def pop_status_texts(self) -> list[StatusText]:
        texts = self.status_texts
        self.status_texts = []
        return texts

    def send_command(
        self,
        sysid: int,
        command: int,
        param1: float = 0.0,
        param2: float = 0.0,
        param3: float = 0.0,
        param4: float = 0.0,
        param5: float = 0.0,
        param6: float = 0.0,
        param7: float = 0.0,
    ) -> None:
        if self.conn is None:
            raise RuntimeError("MAVLink is not connected")
        self.conn.mav.command_long_send(
            sysid,
            self.config.target_component,
            command,
            0,
            param1,
            param2,
            param3,
            param4,
            param5,
            param6,
            param7,
        )

    def command_with_ack(
        self,
        sysid: int,
        command: int,
        params: tuple[float, float, float, float, float, float, float],
        timeout_s: float,
        description: str,
        retry_s: float = 1.0,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            send_wall = time.monotonic()
            self.send_command(sysid, command, *params)
            next_retry = send_wall + retry_s
            while time.monotonic() < min(deadline, next_retry):
                self.pump(timeout_s=0.05)
                ack = self.acks.get((sysid, command))
                if ack is not None and ack[1] >= send_wall:
                    if ack[0] == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                        return
                    if ack[0] == mavutil.mavlink.MAV_RESULT_IN_PROGRESS:
                        continue
                    raise RuntimeError(
                        f"{description} rejected by sysid {sysid}: MAV_RESULT={ack[0]}"
                    )
        raise TimeoutError(f"timeout waiting for {description}")

    def set_param(
        self,
        sysid: int,
        name: str,
        value: float,
        timeout_s: float = 5.0,
    ) -> None:
        if self.conn is None:
            raise RuntimeError("MAVLink is not connected")
        key = (sysid, name)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            send_wall = time.monotonic()
            self.conn.mav.param_set_send(
                sysid,
                self.config.target_component,
                name.encode("ascii"),
                float(value),
                mavutil.mavlink.MAV_PARAM_TYPE_REAL32,
            )
            next_retry = send_wall + 0.5
            while time.monotonic() < min(deadline, next_retry):
                self.pump(timeout_s=0.05)
                if self.param_wall.get(key, 0.0) >= send_wall:
                    received = self.param_values[key]
                    if abs(received - value) <= max(1e-4, abs(value) * 1e-5):
                        return
        raise TimeoutError(f"timeout setting {name} on sysid {sysid}")

    def set_mode(self, sysid: int, mode_name: str, timeout_s: float = 10.0) -> None:
        mode_number = MODE_NAME_TO_NUMBER[mode_name.upper()]
        vehicle = self.vehicle(sysid)
        if vehicle.mode_number == mode_number:
            return
        self.command_with_ack(
            sysid,
            mavutil.mavlink.MAV_CMD_DO_SET_MODE,
            (
                float(mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED),
                float(mode_number),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            timeout_s,
            f"mode {mode_name} for sysid {sysid}",
        )

    def arm(self, sysid: int, timeout_s: float = 30.0) -> None:
        vehicle = self.vehicle(sysid)
        if vehicle.armed:
            return
        deadline = time.monotonic() + timeout_s
        last_result: int | None = None
        while time.monotonic() < deadline:
            send_wall = time.monotonic()
            self.send_command(
                sysid,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                1.0,
            )
            next_retry = send_wall + 1.0
            while time.monotonic() < min(deadline, next_retry):
                self.pump(timeout_s=0.05)
                if self.vehicle(sysid).armed:
                    return
                ack = self.acks.get((sysid, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM))
                if ack is not None and ack[1] >= send_wall:
                    last_result = ack[0]
                    if last_result == mavutil.mavlink.MAV_RESULT_ACCEPTED:
                        self.wait_for(
                            lambda: self.vehicle(sysid).armed,
                            max(0.1, deadline - time.monotonic()),
                            f"arming sysid {sysid}",
                        )
                        return
                    if last_result not in (
                        mavutil.mavlink.MAV_RESULT_FAILED,
                        mavutil.mavlink.MAV_RESULT_TEMPORARILY_REJECTED,
                    ):
                        raise RuntimeError(
                            f"arming sysid {sysid} rejected: MAV_RESULT={last_result}"
                        )
                    break
        raise TimeoutError(
            f"timeout arming sysid {sysid} (last MAV_RESULT={last_result})"
        )

    def takeoff_command(
        self,
        sysid: int,
        altitude_m: float,
        timeout_s: float = 10.0,
    ) -> None:
        self.command_with_ack(
            sysid,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, altitude_m),
            timeout_s,
            f"takeoff command for sysid {sysid}",
        )

    def wait_for_takeoff(
        self,
        sysid: int,
        altitude_m: float,
        timeout_s: float = 60.0,
    ) -> None:
        self.wait_for(
            lambda: (
                self.vehicle(sysid).relative_alt_m is not None
                and self.vehicle(sysid).relative_alt_m >= altitude_m - 1.0
            ),
            timeout_s,
            f"takeoff of sysid {sysid}",
        )

    def takeoff(self, sysid: int, altitude_m: float, timeout_s: float = 60.0) -> None:
        self.takeoff_command(sysid, altitude_m, min(timeout_s, 10.0))
        self.wait_for_takeoff(sysid, altitude_m, timeout_s)

    def request_message_interval(
        self,
        sysid: int,
        message_id: int,
        interval_us: int,
    ) -> None:
        self.send_command(
            sysid,
            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
            float(message_id),
            float(interval_us),
        )

    def send_position_target(
        self,
        sysid: int,
        frame: LocalFrame,
        target_local: Vec2,
        altitude_m: float,
    ) -> None:
        if self.conn is None:
            raise RuntimeError("MAVLink is not connected")
        lat_deg, lon_deg = frame.to_global(target_local)
        self.conn.mav.set_position_target_global_int_send(
            int(time.monotonic() * 1000.0) & 0xFFFFFFFF,
            sysid,
            self.config.target_component,
            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            0x0DF8,
            int(round(lat_deg * 1e7)),
            int(round(lon_deg * 1e7)),
            altitude_m,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )
