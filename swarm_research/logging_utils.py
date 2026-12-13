"""JSONL run logging for dry-run and SITL experiments."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .config import SwarmConfig


class RunLogger:
    def __init__(
        self,
        root: str | Path,
        config: SwarmConfig,
        config_path: str | Path | None = None,
    ) -> None:
        self.config = config
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = self.root / f"{stamp}_{config.name}"
        suffix = 1
        while self.run_dir.exists():
            suffix += 1
            self.run_dir = self.root / f"{stamp}_{config.name}_{suffix}"
        self.run_dir.mkdir(parents=True)
        self._samples = (self.run_dir / "samples.jsonl").open("w", encoding="utf-8")
        self._events = (self.run_dir / "events.jsonl").open("w", encoding="utf-8")
        self._started_wall = time.time()
        if config_path is not None:
            source = Path(config_path)
            if source.exists():
                shutil.copy2(source, self.run_dir / "config.json")
        self._closed = False

    @property
    def elapsed_wall_s(self) -> float:
        return time.time() - self._started_wall

    def event(self, name: str, t_s: float, state: str, **fields: Any) -> None:
        payload = {
            "kind": "event",
            "event": name,
            "t_s": t_s,
            "state": state,
            **fields,
        }
        self._events.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._events.flush()

    def sample(
        self,
        t_s: float,
        state: str,
        positions: Mapping[int, tuple[float, float, float]],
        leader_target: tuple[float, float] | None,
        formation_error: Mapping[int, float],
        clearance: Mapping[int, float],
        leader_speed_mps: float,
        detected: bool,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        payload = {
            "kind": "sample",
            "t_s": t_s,
            "state": state,
            "positions": {
                str(sysid): [round(value, 6) for value in position]
                for sysid, position in positions.items()
            },
            "leader_target": (
                [round(value, 6) for value in leader_target]
                if leader_target is not None
                else None
            ),
            "formation_error": {
                str(sysid): round(value, 6)
                for sysid, value in formation_error.items()
            },
            "clearance": {
                str(sysid): round(value, 6)
                for sysid, value in clearance.items()
            },
            "leader_speed_mps": round(leader_speed_mps, 6),
            "detected": detected,
        }
        if extra:
            payload.update(extra)
        self._samples.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._samples.flush()

    def flush(self) -> None:
        self._samples.flush()
        self._events.flush()

    def close(self, summary: Mapping[str, Any]) -> Path:
        if self._closed:
            return self.run_dir
        self._closed = True
        self.flush()
        self._samples.close()
        self._events.close()
        with (self.run_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)
            handle.write("\n")
        return self.run_dir

    def __enter__(self) -> "RunLogger":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if not self._closed:
            self.close({"aborted": True})
