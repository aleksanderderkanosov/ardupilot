# AP_FLAKE8_CLEAN

import json
from pathlib import Path

from swarm_research.config import load_config
from swarm_research.controller import SwarmController
from swarm_research.logging_utils import RunLogger
from swarm_research.mission import MissionState

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "cmac_v_obstacle.json"


def _controller(tmp_path):
    config = load_config(CONFIG_PATH)
    logger = RunLogger(tmp_path / "runs", config, CONFIG_PATH)
    return SwarmController(config, logger), logger


def test_terminal_action_hold_after_done(tmp_path):
    controller, logger = _controller(tmp_path)
    try:
        controller.state = MissionState.DONE
        assert controller._terminal_action() == "hold"
    finally:
        logger.close({})


def test_terminal_action_loiter_for_explicit_abort(tmp_path):
    controller, logger = _controller(tmp_path)
    try:
        controller.state = MissionState.ABORT
        controller.abort_reason = "mission timeout"
        assert controller._terminal_action() == "loiter"
    finally:
        logger.close({})


def test_terminal_action_land_for_unhandled_exception(tmp_path):
    controller, logger = _controller(tmp_path)
    try:
        controller.state = MissionState.ABORT
        controller.abort_reason = "RuntimeError: boom"
        controller.unhandled_exception = True
        assert controller._terminal_action() == "land"
    finally:
        logger.close({})


def test_safe_land_commands_all_vehicles(tmp_path, monkeypatch):
    controller, logger = _controller(tmp_path)
    calls = []
    try:
        controller.link.conn = object()
        monkeypatch.setattr(
            controller.link,
            "set_mode",
            lambda sysid, mode_name, timeout_s=5.0: calls.append((sysid, mode_name)),
        )
        monkeypatch.setattr(controller.link, "pump", lambda **kwargs: None)
        monkeypatch.setattr(controller, "_update_tracking", lambda: None)
        ticks = iter([0.0, 0.0, 2.0])
        monkeypatch.setattr(
            "swarm_research.controller.time.monotonic",
            lambda: next(ticks),
        )
        controller._safe_land()
        assert calls == [(1, "LAND"), (2, "LAND"), (3, "LAND")]
        events = [
            json.loads(line)
            for line in (logger.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert [event["event"] for event in events] == ["land", "land", "land"]
    finally:
        logger.close({})
