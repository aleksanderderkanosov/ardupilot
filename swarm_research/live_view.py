"""Live JSONL viewer for swarm research runs."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import SwarmConfig, load_config
from .map_view import map_bounds, obstacle_polygon, to_map_xy
from .visualize import _load_ui_figsize, save_ui_figsize


class JsonlTail:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._offset = 0
        self._buffer = b""

    def read_new(self) -> list[dict[str, Any]]:
        try:
            size = self.path.stat().st_size
        except OSError:
            return []
        if size < self._offset:
            self._offset = 0
            self._buffer = b""
        try:
            with self.path.open("rb") as handle:
                handle.seek(self._offset)
                chunk = handle.read()
                self._offset = handle.tell()
        except OSError:
            return []
        if not chunk:
            return []
        data = self._buffer + chunk
        lines = data.split(b"\n")
        self._buffer = lines.pop()
        records: list[dict[str, Any]] = []
        for raw in lines:
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(value, dict):
                records.append(value)
        return records


def _run_mtime(run_dir: Path) -> float | None:
    mtimes: list[float] = []
    for name in ("config.json", "samples.jsonl", "events.jsonl", "summary.json"):
        try:
            mtimes.append((run_dir / name).stat().st_mtime)
        except OSError:
            continue
    if not mtimes:
        return None
    return max(mtimes)


def find_latest_run(run_root: str | Path) -> Path | None:
    root = Path(run_root)
    if not root.is_dir():
        return None
    latest_path: Path | None = None
    latest_mtime = -math.inf
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    for entry in entries:
        if not entry.is_dir() or not (entry / "config.json").is_file():
            continue
        mtime = _run_mtime(entry)
        if mtime is None or mtime <= latest_mtime:
            continue
        latest_mtime = mtime
        latest_path = entry
    return latest_path


@dataclass
class LiveRunModel:
    config: SwarmConfig
    samples: list[dict[str, Any]] = field(default_factory=list)
    plans: list[dict[str, Any]] = field(default_factory=list)
    corners: list[tuple[float, float]] = field(default_factory=list)
    detection_t_s: float | None = None
    detection_position: tuple[float, float] | None = None
    summary: dict[str, Any] | None = None

    @property
    def latest_sample(self) -> dict[str, Any] | None:
        if not self.samples:
            return None
        return self.samples[-1]

    def add_sample(self, sample: dict[str, Any]) -> None:
        self.samples.append(sample)
        if self.detection_t_s is None or self.detection_position is not None:
            return
        try:
            sample_t = float(sample["t_s"])
        except (KeyError, TypeError, ValueError):
            return
        if sample_t + 1e-6 < self.detection_t_s:
            return
        position = sample.get("positions", {}).get(str(self.config.leader_sysid))
        if isinstance(position, (list, tuple)) and len(position) >= 2:
            self.detection_position = (float(position[0]), float(position[1]))

    def add_event(self, event: dict[str, Any]) -> None:
        name = event.get("event")
        if name == "plan":
            self.plans.append(event)
        elif name == "detected":
            try:
                self.detection_t_s = float(event["t_s"])
            except (KeyError, TypeError, ValueError):
                return
        elif name == "corner_reached":
            corner = event.get("corner")
            if isinstance(corner, (list, tuple)) and len(corner) >= 2:
                self.corners.append((float(corner[0]), float(corner[1])))
        elif name == "detection_hold_complete":
            position = event.get("position")
            if isinstance(position, (list, tuple)) and len(position) >= 2:
                self.corners.append((float(position[0]), float(position[1])))
        elif name == "mission_end":
            summary = event.get("summary")
            if isinstance(summary, dict):
                self.summary = summary

    def status_text(self) -> str:
        sample = self.latest_sample
        if sample is None:
            return "waiting for samples"
        state = str(sample.get("state", "unknown"))
        if self.summary is not None:
            state = str(self.summary.get("state", state))
            text = (
                f"state={state} success={self.summary.get('success')} "
                f"t={_format_value(self.summary.get('duration_s'), 's')} "
                f"detected={self.summary.get('detected')} "
                f"paths={self.summary.get('planned_paths')} "
                f"min_clearance={_format_value(self.summary.get('min_clearance_m'), 'm')} "
                f"max_formation={_format_value(self.summary.get('max_formation_error_m'), 'm')}"
            )
            abort_reason = self.summary.get("abort_reason")
            if abort_reason:
                text += f" abort={abort_reason}"
            return text
        clearances = sample.get("clearance", {})
        formation_errors = sample.get("formation_error", {})
        min_clearance = _minimum(clearances.values())
        max_formation = _maximum(formation_errors.values())
        return (
            f"state={state} t={_format_value(sample.get('t_s'), 's')} "
            f"detected={sample.get('detected')} paths={len(self.plans)} "
            f"min_clearance={_format_value(min_clearance, 'm')} "
            f"max_formation={_format_value(max_formation, 'm')}"
        )


def _numeric(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def _minimum(values: Any) -> float | None:
    numeric = [_numeric(value) for value in values]
    present = [value for value in numeric if value is not None]
    return min(present) if present else None


def _maximum(values: Any) -> float | None:
    numeric = [_numeric(value) for value in values]
    present = [value for value in numeric if value is not None]
    return max(present) if present else None


def _format_value(value: Any, unit: str) -> str:
    numeric = _numeric(value)
    if numeric is None:
        return "n/a"
    return f"{numeric:.2f} {unit}"


class LiveViewer:
    def __init__(self, run_dir: str | Path, interval_s: float, plt: Any) -> None:
        self.run_dir = Path(run_dir)
        self.interval_s = interval_s
        self.plt = plt
        self.config = load_config(self.run_dir / "config.json")
        self.model = LiveRunModel(self.config)
        self.sample_tail = JsonlTail(self.run_dir / "samples.jsonl")
        self.event_tail = JsonlTail(self.run_dir / "events.jsonl")
        self._trajectories: dict[int, tuple[list[float], list[float], list[float]]] = {}
        self._clearances: dict[int, tuple[list[float], list[float]]] = {}
        self._formation_errors: dict[int, tuple[list[float], list[float]]] = {}
        self._speed_times: list[float] = []
        self._speeds: list[float] = []
        self._trajectory_lines: dict[int, Any] = {}
        self._position_markers: dict[int, Any] = {}
        self._clearance_lines: dict[int, Any] = {}
        self._formation_lines: dict[int, Any] = {}
        self._plan_lines: list[Any] = []
        self._alt_lines: list[Any] = []
        self._plans_drawn = 0
        self._corners_drawn = 0
        self._plan_frozen = False
        self._needs_update = True
        self._colors: dict[int, str] = {}
        self._setup_figure()
        self._read_new()
        self._update_artists()

    def _setup_figure(self) -> None:
        from matplotlib.patches import Polygon

        figsize = _load_ui_figsize() or (16, 9)
        self.figure = self.plt.figure(figsize=figsize)
        grid = self.figure.add_gridspec(3, 2, width_ratios=[2.2, 1.0])
        self.map_axis = self.figure.add_subplot(grid[:, 0])
        self.clearance_axis = self.figure.add_subplot(grid[0, 1])
        self.formation_axis = self.figure.add_subplot(grid[1, 1])
        self.speed_axis = self.figure.add_subplot(grid[2, 1])
        obstacle = self.config.obstacle_local
        self.map_axis.add_patch(
            Polygon(
                obstacle_polygon(obstacle),
                closed=True,
                facecolor="tab:red",
                edgecolor="darkred",
                alpha=0.25,
                label="obstacle",
            )
        )
        self.map_axis.add_patch(
            Polygon(
                obstacle_polygon(obstacle.inflated(self.config.planner_inflation_m)),
                closed=True,
                facecolor="none",
                edgecolor="tab:red",
                linestyle="--",
                linewidth=1.2,
                label=f"inflated +{self.config.planner_inflation_m:.1f} m",
            )
        )
        self.map_axis.plot(0.0, 0.0, "k^", markersize=9, label="A")
        goal_east, goal_north = to_map_xy(self.config.goal_local)
        self.map_axis.plot(
            goal_east,
            goal_north,
            "k*",
            markersize=13,
            label="B",
        )
        palette = {
            1: "tab:blue",
            2: "tab:orange",
            3: "tab:green",
            4: "tab:purple",
            5: "tab:brown",
        }
        for sysid in self.config.all_sysids:
            color = palette.get(sysid, "tab:gray")
            self._colors[sysid] = color
            self._trajectories[sysid] = ([], [], [])
            self._clearances[sysid] = ([], [])
            self._formation_errors[sysid] = ([], [])
            line = self.map_axis.plot(
                [],
                [],
                color=color,
                linewidth=1.8,
                label=f"sysid {sysid}",
            )[0]
            marker = self.map_axis.plot(
                [],
                [],
                marker="o",
                linestyle="None",
                color=color,
                markersize=5,
            )[0]
            self._trajectory_lines[sysid] = line
            self._position_markers[sysid] = marker
            self._clearance_lines[sysid] = self.clearance_axis.plot(
                [],
                [],
                color=color,
                label=f"sysid {sysid}",
            )[0]
            self._formation_lines[sysid] = self.formation_axis.plot(
                [],
                [],
                color=color,
                label=f"sysid {sysid}",
            )[0]
        self._detection_marker = self.map_axis.plot(
            [],
            [],
            marker="x",
            linestyle="None",
            color="black",
            markersize=10,
            markeredgewidth=2,
            label="detection",
        )[0]
        self._target_marker = self.map_axis.plot(
            [],
            [],
            marker="+",
            linestyle="None",
            color="black",
            markersize=10,
            label="leader target",
        )[0]
        self._corner_marker = self.map_axis.plot(
            [],
            [],
            marker="D",
            linestyle="None",
            color="black",
            markersize=6,
            label="checkpoint",
        )[0]
        self.map_axis.set_title("NED track (north up)")
        self.map_axis.set_xlabel("east [m]")
        self.map_axis.set_ylabel("north [m]")
        self.map_axis.set_aspect("equal", adjustable="datalim")
        self.map_axis.grid(True, alpha=0.3)
        self.map_axis.legend(loc="best", fontsize=8)
        east_min, east_max, north_min, north_max = map_bounds(self.config)
        self.map_axis.update_datalim(
            [(east_min, north_min), (east_max, north_max)]
        )
        self.map_axis.set_ylim(north_min, north_max)

        self.clearance_axis.axhline(
            self.config.mission.r_safe_m,
            color="tab:green",
            linestyle="--",
            linewidth=1.0,
            label="r_safe",
        )
        self.clearance_axis.axhline(
            self.config.mission.r_abort_m,
            color="tab:red",
            linestyle="--",
            linewidth=1.0,
            label="r_abort",
        )
        self._selected_inflation_m = self.config.planner_inflation_m
        self._inflation_line = self.clearance_axis.axhline(
            self._selected_inflation_m,
            color="tab:purple",
            linestyle="--",
            linewidth=1.0,
            label="inflated",
        )
        focus_max = max(
            self._selected_inflation_m,
            self.config.mission.r_safe_m,
            self.config.mission.r_abort_m,
        )
        self._clearance_ylim = (0.0, focus_max * 1.15)
        self.clearance_axis.set_ylim(*self._clearance_ylim)
        self.clearance_axis.set_title("Distance to obstacle surface")
        self.clearance_axis.set_xlabel("time [s]")
        self.clearance_axis.set_ylabel("clearance [m]")
        self.clearance_axis.grid(True, alpha=0.3)
        self.clearance_axis.legend(loc="best", fontsize=8)

        self.formation_axis.axhline(
            self.config.mission.settle_radius_m,
            color="tab:blue",
            linestyle="--",
            linewidth=1.0,
            label="settle radius",
        )
        self.formation_axis.set_title("Formation error")
        self.formation_axis.set_xlabel("time [s]")
        self.formation_axis.set_ylabel("error [m]")
        self.formation_axis.grid(True, alpha=0.3)
        self.formation_axis.legend(loc="best", fontsize=8)

        self._speed_line = self.speed_axis.plot([], [], color="tab:blue")[0]
        self.speed_axis.axhline(
            self.config.mission.cruise_speed_mps,
            color="tab:green",
            linestyle="--",
            linewidth=1.0,
            label="cruise speed",
        )
        self.speed_axis.set_title("Leader speed")
        self.speed_axis.set_xlabel("time [s]")
        self.speed_axis.set_ylabel("speed [m/s]")
        self.speed_axis.grid(True, alpha=0.3)
        self.speed_axis.legend(loc="best", fontsize=8)

        self.figure.suptitle(self.config.name)
        self.status_text = self.figure.text(
            0.5,
            0.01,
            "",
            ha="center",
            va="bottom",
            family="monospace",
            fontsize=9,
        )
        self.figure.tight_layout(rect=(0.0, 0.035, 1.0, 0.96))

    def _read_new(self) -> bool:
        changed = False
        for event in self.event_tail.read_new():
            self.model.add_event(event)
            changed = True
        for sample in self.sample_tail.read_new():
            self.model.add_sample(sample)
            self._append_sample(sample)
            changed = True
        return changed

    def _series_value(self, sample: dict[str, Any], name: str, key: str) -> float:
        value = sample.get(name, {}).get(key)
        numeric = _numeric(value)
        return numeric if numeric is not None else math.nan

    def _append_sample(self, sample: dict[str, Any]) -> None:
        sample_t = _numeric(sample.get("t_s"))
        if sample_t is None:
            return
        self._speed_times.append(sample_t)
        speed = _numeric(sample.get("leader_speed_mps"))
        self._speeds.append(speed if speed is not None else 0.0)
        for key, position in sample.get("positions", {}).items():
            try:
                sysid = int(key)
            except (TypeError, ValueError):
                continue
            if sysid not in self._trajectories:
                continue
            if not isinstance(position, (list, tuple)) or len(position) < 2:
                continue
            times, north, east = self._trajectories[sysid]
            times.append(sample_t)
            north.append(float(position[0]))
            east.append(float(position[1]))
            clearance_times, clearance_values = self._clearances[sysid]
            clearance_times.append(sample_t)
            clearance_values.append(self._series_value(sample, "clearance", key))
            formation_times, formation_values = self._formation_errors[sysid]
            formation_times.append(sample_t)
            formation_values.append(self._series_value(sample, "formation_error", key))

    def _draw_plans(self) -> None:
        while self._plans_drawn < len(self.model.plans):
            plan = self.model.plans[self._plans_drawn]
            self._plans_drawn += 1
            if self._plan_frozen:
                continue
            selected = _numeric(plan.get("selected_inflation_m"))
            if selected is not None and selected > self._selected_inflation_m:
                self._selected_inflation_m = selected
                self._inflation_line.set_ydata([selected, selected])
                focus_max = max(
                    selected,
                    self.config.mission.r_safe_m,
                    self.config.mission.r_abort_m,
                )
                self._clearance_ylim = (0.0, focus_max * 1.15)
            if plan.get("tag") != "detected":
                continue
            alternatives = plan.get("alternatives") or []
            if alternatives and plan.get("corners"):
                for line in self._alt_lines:
                    line.remove()
                self._alt_lines = []
                for alternative in alternatives:
                    points = alternative.get("points", [])
                    if not isinstance(points, (list, tuple)) or len(points) < 2:
                        continue
                    mapped = [to_map_xy(point) for point in points]
                    is_selected = bool(alternative.get("selected"))
                    length_m = _numeric(alternative.get("length_m")) or 0.0
                    feasible = alternative.get("feasible_for_formation")
                    label = f"{'chosen' if is_selected else 'alt'} {length_m:.1f}m"
                    if feasible is False:
                        label += " (no formation)"
                    line = self.map_axis.plot(
                        [point[0] for point in mapped],
                        [point[1] for point in mapped],
                        color="tab:blue" if is_selected else "tab:gray",
                        linewidth=2.0 if is_selected else 1.2,
                        linestyle="--" if is_selected else ":",
                        alpha=0.95 if is_selected else 0.7,
                        label=label,
                    )[0]
                    self._alt_lines.append(line)
                self.map_axis.legend(loc="best", fontsize=8)
                self._plan_frozen = True
                continue
            points = plan.get("points")
            if not isinstance(points, (list, tuple)) or len(points) < 2:
                continue
            mapped = [to_map_xy(point) for point in points]
            line = self.map_axis.plot(
                [point[0] for point in mapped],
                [point[1] for point in mapped],
                color="dimgray",
                linestyle=":",
                linewidth=1.0,
                alpha=0.7,
            )[0]
            self._plan_lines.append(line)
            self._plan_frozen = True
        for line in self._plan_lines[:-1]:
            line.set_linestyle(":")
            line.set_alpha(0.7)
        if self._plan_lines:
            self._plan_lines[-1].set_linestyle("--")
            self._plan_lines[-1].set_alpha(0.9)

    def _update_artists(self) -> None:
        for sysid, (times, north, east) in self._trajectories.items():
            self._trajectory_lines[sysid].set_data(east, north)
            if north:
                self._position_markers[sysid].set_data([east[-1]], [north[-1]])
        for sysid, (times, values) in self._clearances.items():
            self._clearance_lines[sysid].set_data(times, values)
        for sysid, (times, values) in self._formation_errors.items():
            self._formation_lines[sysid].set_data(times, values)
        self._speed_line.set_data(self._speed_times, self._speeds)
        self._draw_plans()
        if self.model.detection_position is not None:
            detection_east, detection_north = to_map_xy(self.model.detection_position)
            self._detection_marker.set_data([detection_east], [detection_north])
        if self._corners_drawn < len(self.model.corners):
            self._corners_drawn = len(self.model.corners)
            mapped_corners = [to_map_xy(corner) for corner in self.model.corners]
            self._corner_marker.set_data(
                [corner[0] for corner in mapped_corners],
                [corner[1] for corner in mapped_corners],
            )
        sample = self.model.latest_sample
        target = sample.get("leader_target") if sample is not None else None
        if isinstance(target, (list, tuple)) and len(target) >= 2:
            target_east, target_north = to_map_xy(target)
            self._target_marker.set_data([target_east], [target_north])
        else:
            self._target_marker.set_data([], [])
        if self._speed_times:
            x_min = min(self._speed_times)
            x_max = max(self._speed_times)
            if x_max - x_min < 10.0:
                x_max = x_min + 10.0
            for axis in (
                self.clearance_axis,
                self.formation_axis,
                self.speed_axis,
            ):
                axis.set_xlim(max(0.0, x_min - 2.0), x_max + 5.0)
        if hasattr(self, "_clearance_ylim"):
            self.clearance_axis.set_ylim(*self._clearance_ylim)
        formation_values = [
            value
            for _, values in self._formation_errors.values()
            for value in values
            if math.isfinite(value)
        ]
        if formation_values:
            self.formation_axis.set_ylim(0.0, max(5.0, max(formation_values) * 1.1))
        if self._speeds:
            self.speed_axis.set_ylim(0.0, max(1.0, max(self._speeds) * 1.2))
        self.status_text.set_text(self.model.status_text())
        self.figure.canvas.draw_idle()
        self._needs_update = False

    def _tick(self, _frame: int) -> list[Any]:
        if self._read_new():
            self._needs_update = True
        if self._needs_update:
            self._update_artists()
        return []

    def run(self) -> None:
        from matplotlib.animation import FuncAnimation

        self.figure.canvas.mpl_connect(
            "close_event",
            lambda _event: save_ui_figsize(self.figure),
        )
        self._animation = FuncAnimation(
            self.figure,
            self._tick,
            interval=max(50, int(self.interval_s * 1000.0)),
            cache_frame_data=False,
        )
        self.plt.show()
        save_ui_figsize(self.figure)


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir is not None:
        path = Path(args.run_dir)
        if not path.is_dir():
            raise SystemExit(f"run directory not found: {path}")
        return path
    run_root = Path(args.run_root)
    while True:
        latest = find_latest_run(run_root)
        if latest is not None:
            return latest
        if not args.wait:
            raise SystemExit(f"no runs in {run_root}; pass --wait to wait for one")
        print(f"waiting for a run in {run_root}", flush=True)
        time.sleep(max(args.interval, 0.5))


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_runs = Path(__file__).resolve().parent / "runs"
    parser = argparse.ArgumentParser(description="Watch a live swarm research run")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", help="explicit run directory")
    source.add_argument("--latest", action="store_true", help="use the newest run")
    parser.add_argument("--run-root", default=str(default_runs), help="run output root")
    parser.add_argument("--interval", type=float, default=0.2, help="refresh interval [s]")
    parser.add_argument("--wait", action="store_true", help="wait for a run with --latest")
    args = parser.parse_args(argv)
    if args.interval <= 0.0:
        parser.error("--interval must be positive")
    if args.wait and not args.latest:
        parser.error("--wait requires --latest")
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    run_dir = _resolve_run_dir(args)
    print(f"live view: {run_dir}", flush=True)
    try:
        import matplotlib

        matplotlib.use("qtagg")
        import matplotlib.pyplot as plt

        viewer = LiveViewer(run_dir, args.interval, plt)
        viewer.run()
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"live view error: {exc}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
