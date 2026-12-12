"""Ground-truth obstacle detector used until a real sensor is added."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import OBB, Vec2


@dataclass(frozen=True)
class DetectionEvent:
    index: int
    obstacle: OBB
    lateral_distance_m: float


@dataclass
class ObstacleWorld:
    obstacles: tuple[OBB, ...]
    detect_distance_m: float
    vertical_margin_m: float
    _detected: list[bool] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        if self.detect_distance_m <= 0.0:
            raise ValueError("detect_distance_m must be positive")
        if self.vertical_margin_m < 0.0:
            raise ValueError("vertical_margin_m must be non-negative")
        self._detected = [False] * len(self.obstacles)

    def reset(self) -> None:
        self._detected = [False] * len(self.obstacles)

    @property
    def detected(self) -> bool:
        return any(self._detected)

    @property
    def all_detected(self) -> bool:
        return all(self._detected)

    @property
    def known_obstacles(self) -> tuple[OBB, ...]:
        return tuple(
            obstacle
            for obstacle, detected in zip(self.obstacles, self._detected)
            if detected
        )

    def _altitude_overlaps(self, obstacle: OBB, altitude_m: float) -> bool:
        return (
            obstacle.bottom - self.vertical_margin_m
            <= altitude_m
            <= obstacle.top + self.vertical_margin_m
        )

    def update(self, leader_position: Vec2, altitude_m: float) -> list[DetectionEvent]:
        events: list[DetectionEvent] = []
        for index, obstacle in enumerate(self.obstacles):
            if self._detected[index]:
                continue
            if not self._altitude_overlaps(obstacle, altitude_m):
                continue
            distance = obstacle.distance_to_point(leader_position)
            if distance > self.detect_distance_m:
                continue
            self._detected[index] = True
            events.append(
                DetectionEvent(
                    index=index,
                    obstacle=obstacle,
                    lateral_distance_m=distance,
                )
            )
        return events

    def force_detect(self, index: int) -> OBB:
        obstacle = self.obstacles[index]
        self._detected[index] = True
        return obstacle
