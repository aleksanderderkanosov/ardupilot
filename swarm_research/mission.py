# AP_FLAKE8_CLEAN
from __future__ import annotations

from enum import Enum


class MissionState(str, Enum):
    INIT = "init"
    TAKEOFF = "takeoff"
    WAIT_FORMATION = "wait_formation"
    CRUISE = "cruise"
    HOLD_FOR_PLAN = "hold_for_plan"
    PLAN = "plan"
    MOVE_TO_CORNER = "move_to_corner"
    SETTLE_AT_CORNER = "settle_at_corner"
    RECHECK = "recheck"
    MOVE_TO_GOAL = "move_to_goal"
    DONE = "done"
    ABORT = "abort"

    @property
    def terminal(self) -> bool:
        return self in (MissionState.DONE, MissionState.ABORT)
