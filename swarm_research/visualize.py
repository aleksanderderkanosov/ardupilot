"""Static run plots for the dry-run and SITL logs."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import SwarmConfig
from .map_view import obstacle_polygon, to_map_xy


_UI_STATE_PATH = Path.home() / ".cache" / "ardupilot_swarm_research" / "ui_state.json"


def _load_ui_figsize() -> tuple[float, float] | None:
    try:
        data = json.loads(_UI_STATE_PATH.read_text())
        size = data.get("figsize")
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            return None
        width = float(size[0])
        height = float(size[1])
    except Exception:
        return None
    if width <= 0.0 or height <= 0.0:
        return None
    return (width, height)


def save_ui_figsize(figure: Any) -> None:
    try:
        width, height = figure.get_size_inches()
        _UI_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _UI_STATE_PATH.write_text(
            json.dumps({"figsize": [float(width), float(height)]})
        )
    except Exception:
        return


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def plot_run(config: SwarmConfig, run_dir: str | Path, output_path: str | Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    run_path = Path(run_dir)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    samples = _load_jsonl(run_path / "samples.jsonl")
    events = _load_jsonl(run_path / "events.jsonl")
    summary_path = run_path / "summary.json"
    summary: dict[str, Any] = {}
    if summary_path.exists():
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
    if not samples:
        raise RuntimeError(f"no samples in {run_path}")

    selected_inflation_m = float(
        summary.get("selected_inflation_m", config.planner_inflation_m)
    )

    figure = plt.figure(figsize=(16, 9))
    grid = figure.add_gridspec(3, 2, width_ratios=[2.2, 1.0])
    map_axis = figure.add_subplot(grid[:, 0])
    clearance_axis = figure.add_subplot(grid[0, 1])
    formation_axis = figure.add_subplot(grid[1, 1])
    speed_axis = figure.add_subplot(grid[2, 1])

    raw_polygon = Polygon(
        obstacle_polygon(config.obstacle_local),
        closed=True,
        facecolor="tab:red",
        edgecolor="darkred",
        alpha=0.25,
        label="obstacle",
    )
    inflated_polygon = Polygon(
        obstacle_polygon(config.obstacle_local.inflated(selected_inflation_m)),
        closed=True,
        facecolor="none",
        edgecolor="tab:red",
        linestyle="--",
        linewidth=1.2,
        label=f"inflated +{selected_inflation_m:.1f} m",
    )
    map_axis.add_patch(raw_polygon)
    map_axis.add_patch(inflated_polygon)
    map_axis.plot(0.0, 0.0, "k^", markersize=9, label="A")
    goal_east, goal_north = to_map_xy(config.goal_local)
    map_axis.plot(
        goal_east,
        goal_north,
        "k*",
        markersize=13,
        label="B",
    )

    colors = {
        1: "tab:blue",
        2: "tab:orange",
        3: "tab:green",
        4: "tab:purple",
        5: "tab:brown",
    }
    trajectories: dict[int, list[tuple[float, float]]] = {}
    times: list[float] = []
    clearances: dict[int, list[float]] = {}
    formation_errors: dict[int, list[float]] = {}
    speeds: list[float] = []
    for sample in samples:
        times.append(float(sample["t_s"]))
        speeds.append(float(sample.get("leader_speed_mps", 0.0)))
        for sysid_text, position in sample.get("positions", {}).items():
            sysid = int(sysid_text)
            trajectories.setdefault(sysid, []).append((position[0], position[1]))
            clearances.setdefault(sysid, []).append(
                float(sample.get("clearance", {}).get(sysid_text, float("nan")))
            )
            formation_errors.setdefault(sysid, []).append(
                float(sample.get("formation_error", {}).get(sysid_text, float("nan")))
            )

    for sysid, points in trajectories.items():
        if not points:
            continue
        color = colors.get(sysid, "tab:gray")
        mapped = [to_map_xy(point) for point in points]
        east = [point[0] for point in mapped]
        north = [point[1] for point in mapped]
        map_axis.plot(
            east,
            north,
            color=color,
            linewidth=1.8,
            label=f"sysid {sysid}",
        )
        map_axis.plot(east[0], north[0], "o", color=color, markersize=4)
        map_axis.plot(east[-1], north[-1], "s", color=color, markersize=4)

    plan_events = [event for event in events if event.get("event") == "plan"]
    display_event = None
    for event in plan_events:
        if event.get("tag") == "detected":
            display_event = event
            break
    if display_event is None and plan_events:
        display_event = plan_events[0]
    if display_event is not None:
        alternatives = display_event.get("alternatives") or []
        if alternatives:
            for alternative in alternatives:
                points = alternative.get("points", [])
                if not points:
                    continue
                mapped = [to_map_xy(point) for point in points]
                selected = bool(alternative.get("selected"))
                length_m = float(alternative.get("length_m", 0.0))
                feasible = alternative.get("feasible_for_formation")
                label = f"{'chosen' if selected else 'alt'} {length_m:.1f}m"
                if alternative.get("blocked_by_obstacle"):
                    label += " (blocked)"
                elif feasible is False:
                    label += " (no formation)"
                map_axis.plot(
                    [point[0] for point in mapped],
                    [point[1] for point in mapped],
                    color="tab:blue" if selected else "tab:gray",
                    linewidth=2.0 if selected else 1.2,
                    linestyle="--" if selected else ":",
                    alpha=0.95 if selected else 0.7,
                    label=label,
                )
        else:
            points = display_event.get("points", [])
            if points:
                mapped = [to_map_xy(point) for point in points]
                map_axis.plot(
                    [point[0] for point in mapped],
                    [point[1] for point in mapped],
                    color="dimgray",
                    linewidth=1.0,
                    linestyle=":",
                    alpha=0.8,
                    label="planned path",
                )

    detection_events = [event for event in events if event.get("event") == "detected"]
    for index, event in enumerate(detection_events):
        sample = next(
            (
                item
                for item in samples
                if abs(float(item["t_s"]) - float(event["t_s"])) < 1e-6
            ),
            None,
        )
        if sample is None:
            continue
        position = sample.get("positions", {}).get(str(config.leader_sysid))
        if position is None:
            continue
        detection_east, detection_north = to_map_xy(position)
        map_axis.plot(
            detection_east,
            detection_north,
            "x",
            color="black",
            markersize=10,
            markeredgewidth=2,
            label="detection" if index == 0 else None,
        )

    checkpoint_points = []
    for event in events:
        if event.get("event") == "corner_reached" and event.get("corner"):
            checkpoint_points.append(event["corner"])
        elif event.get("event") == "detection_hold_complete" and event.get("position"):
            checkpoint_points.append(event["position"])
    for index, point in enumerate(checkpoint_points):
        point_east, point_north = to_map_xy(point)
        map_axis.plot(
            point_east,
            point_north,
            "D",
            color="black",
            markersize=6,
            label="checkpoint" if index == 0 else None,
        )

    map_axis.set_title("NED track (north up)")
    map_axis.set_xlabel("east [m]")
    map_axis.set_ylabel("north [m]")
    map_axis.axis("equal")
    map_axis.grid(True, alpha=0.3)
    map_axis.legend(loc="best", fontsize=8)

    for sysid, values in clearances.items():
        clearance_axis.plot(
            times,
            values,
            color=colors.get(sysid, "tab:gray"),
            label=f"sysid {sysid}",
        )
    clearance_axis.axhline(
        config.mission.r_safe_m,
        color="tab:green",
        linestyle="--",
        linewidth=1.0,
        label="r_safe",
    )
    clearance_axis.axhline(
        config.mission.r_abort_m,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label="r_abort",
    )
    clearance_axis.axhline(
        selected_inflation_m,
        color="tab:purple",
        linestyle="--",
        linewidth=1.0,
        label="inflated",
    )
    focus_max = max(
        selected_inflation_m,
        config.mission.r_safe_m,
        config.mission.r_abort_m,
    )
    clearance_axis.set_ylim(0.0, focus_max * 1.15)
    clearance_axis.set_title("Distance to obstacle surface")
    clearance_axis.set_xlabel("time [s]")
    clearance_axis.set_ylabel("clearance [m]")
    clearance_axis.grid(True, alpha=0.3)
    clearance_axis.legend(loc="best", fontsize=8)

    for sysid, values in formation_errors.items():
        formation_axis.plot(
            times,
            values,
            color=colors.get(sysid, "tab:gray"),
            label=f"sysid {sysid}",
        )
    formation_axis.axhline(
        config.mission.settle_radius_m,
        color="tab:blue",
        linestyle="--",
        linewidth=1.0,
        label="settle radius",
    )
    formation_axis.set_title("Formation error")
    formation_axis.set_xlabel("time [s]")
    formation_axis.set_ylabel("error [m]")
    formation_axis.grid(True, alpha=0.3)
    formation_axis.legend(loc="best", fontsize=8)

    speed_axis.plot(times, speeds, color="tab:blue")
    speed_axis.axhline(
        config.mission.cruise_speed_mps,
        color="tab:green",
        linestyle="--",
        linewidth=1.0,
        label="cruise speed",
    )
    speed_axis.set_title("Leader speed")
    speed_axis.set_xlabel("time [s]")
    speed_axis.set_ylabel("speed [m/s]")
    speed_axis.grid(True, alpha=0.3)
    speed_axis.legend(loc="best", fontsize=8)

    figure.suptitle(config.name)
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)
    return output
