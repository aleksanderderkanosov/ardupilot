# AP_FLAKE8_CLEAN

import json
import os
from pathlib import Path

from swarm_research.config import load_config
from swarm_research.live_view import JsonlTail, LiveRunModel, find_latest_run
from swarm_research.logging_utils import RunLogger

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "cmac_v_obstacle.json"


def test_jsonl_tail_reads_complete_lines_only(tmp_path):
    path = tmp_path / "samples.jsonl"
    path.write_text('{"kind":"sample","t_s":1}\n{"kind":"sample"', encoding="utf-8")
    tail = JsonlTail(path)
    assert tail.read_new() == [{"kind": "sample", "t_s": 1}]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(',"t_s":2}\n{"kind":"sample","t_s":3}\n')
    assert tail.read_new() == [
        {"kind": "sample", "t_s": 2},
        {"kind": "sample", "t_s": 3},
    ]
    assert tail.read_new() == []


def test_jsonl_tail_handles_missing_file(tmp_path):
    tail = JsonlTail(tmp_path / "missing.jsonl")
    assert tail.read_new() == []


def test_find_latest_run_uses_newest_config_and_ignores_incomplete(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    old = root / "old"
    new = root / "new"
    incomplete = root / "incomplete"
    old.mkdir()
    new.mkdir()
    incomplete.mkdir()
    (old / "config.json").write_text("{}", encoding="utf-8")
    (new / "config.json").write_text("{}", encoding="utf-8")
    (incomplete / "samples.jsonl").write_text("", encoding="utf-8")
    os.utime(old / "config.json", (1000.0, 1000.0))
    os.utime(new / "config.json", (2000.0, 2000.0))
    assert find_latest_run(root) == new


def test_live_model_uses_events_and_detection_sample():
    config = load_config(CONFIG_PATH)
    model = LiveRunModel(config)
    model.add_event({"kind": "event", "event": "detected", "t_s": 5.0})
    model.add_sample(
        {
            "kind": "sample",
            "t_s": 4.0,
            "state": "cruise",
            "positions": {"1": [1.0, 2.0, 20.0]},
        }
    )
    assert model.detection_position is None
    model.add_sample(
        {
            "kind": "sample",
            "t_s": 5.0,
            "state": "plan",
            "positions": {"1": [10.0, 20.0, 20.0]},
        }
    )
    assert model.detection_position == (10.0, 20.0)
    model.add_event(
        {
            "kind": "event",
            "event": "plan",
            "points": [[10.0, 20.0], [30.0, 40.0]],
        }
    )
    model.add_event(
        {
            "kind": "event",
            "event": "corner_reached",
            "corner": [30.0, 40.0],
        }
    )
    model.add_event(
        {
            "kind": "event",
            "event": "mission_end",
            "summary": {
                "state": "done",
                "success": True,
                "duration_s": 12.5,
                "detected": True,
                "planned_paths": 1,
                "min_clearance_m": 18.0,
                "max_formation_error_m": 1.5,
            },
        }
    )
    assert len(model.plans) == 1
    assert model.corners == [(30.0, 40.0)]
    assert model.summary is not None
    assert "success=True" in model.status_text()


def test_run_logger_flushes_samples_for_live_tail(tmp_path):
    config = load_config(CONFIG_PATH)
    logger = RunLogger(tmp_path, config)
    try:
        logger.sample(
            t_s=1.0,
            state="cruise",
            positions={1: (0.0, 0.0, 20.0)},
            leader_target=None,
            formation_error={2: 1.0},
            clearance={1: 50.0},
            leader_speed_mps=5.0,
            detected=False,
        )
        records = [
            json.loads(line)
            for line in (logger.run_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(records) == 1
        assert records[0]["t_s"] == 1.0
    finally:
        logger.close({})
