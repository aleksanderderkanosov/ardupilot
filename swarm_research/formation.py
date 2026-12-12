"""Fixed-NED V-formation helpers."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .geometry import Vec2


@dataclass(frozen=True)
class FollowerOffset:
    sysid: int
    offset: Vec2


@dataclass(frozen=True)
class Formation:
    leader_sysid: int
    followers: tuple[FollowerOffset, ...]
    r_safe_m: float
    e_track_m: float

    def __post_init__(self) -> None:
        sysids = [self.leader_sysid] + [follower.sysid for follower in self.followers]
        if len(sysids) != len(set(sysids)):
            raise ValueError("Formation sysids must be unique")
        if self.r_safe_m < 0.0 or self.e_track_m < 0.0:
            raise ValueError("Formation safety margins must be non-negative")

    @property
    def follower_sysids(self) -> tuple[int, ...]:
        return tuple(follower.sysid for follower in self.followers)

    @property
    def all_sysids(self) -> tuple[int, ...]:
        return (self.leader_sysid,) + self.follower_sysids

    @property
    def max_offset_distance_m(self) -> float:
        return max((follower.offset.length() for follower in self.followers), default=0.0)

    @property
    def envelope_margin_m(self) -> float:
        return self.max_offset_distance_m + self.r_safe_m + self.e_track_m

    def offset_for(self, sysid: int) -> Vec2:
        for follower in self.followers:
            if follower.sysid == sysid:
                return follower.offset
        raise KeyError(f"sysid {sysid} is not a follower in this formation")

    def target_for(self, sysid: int, leader_position: Vec2) -> Vec2:
        return leader_position + self.offset_for(sysid)

    def targets(self, leader_position: Vec2) -> dict[int, Vec2]:
        return {
            follower.sysid: leader_position + follower.offset
            for follower in self.followers
        }

    def errors(self, leader_position: Vec2, positions: Mapping[int, Vec2]) -> dict[int, float]:
        errors: dict[int, float] = {}
        for follower in self.followers:
            position = positions.get(follower.sysid)
            if position is None:
                errors[follower.sysid] = float("inf")
                continue
            target = leader_position + follower.offset
            errors[follower.sysid] = position.distance_to(target)
        return errors

    def max_error(self, leader_position: Vec2, positions: Mapping[int, Vec2]) -> float:
        return max(self.errors(leader_position, positions).values(), default=0.0)

    def is_formed(
        self,
        leader_position: Vec2,
        positions: Mapping[int, Vec2],
        settle_radius_m: float,
    ) -> bool:
        return all(
            error <= settle_radius_m
            for error in self.errors(leader_position, positions).values()
        )
