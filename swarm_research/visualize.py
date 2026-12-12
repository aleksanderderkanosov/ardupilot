"""Static run plots for the dry-run and SITL logs."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import SwarmConfig
from .geometry import OBB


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


def _obstacle_polygon(obstacle: OBB) -> list[tuple[float, float]]:
    return [corner.as_tuple() for corner in obstacle.corners()]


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
    if not samples:
        raise RuntimeError(f"no samples in {run_path}")

    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    map_axis, clearance_axis, formation_axis, speed_axis = axes.flatten()

    raw_polygon = Polygon(
        _obstacle_polygon(config.obstacle_local),
        closed=True,
        facecolor="tab:red",
        edgecolor="darkred",
        alpha=0.25,
        label="obstacle",
    )
    inflated_polygon = Polygon(
        _obstacle_polygon(config.obstacle_local.inflated(config.planner_inflation_m)),
        closed=True,
        facecolor="none",
        edgecolor="tab:red",
        linestyle="--",
        linewidth=1.2,
        label=f"inflated +{config.planner_inflation_m:.1f} m",
    )
    map_axis.add_patch(raw_polygon)
    map_axis.add_patch(inflated_polygon)
    map_axis.plot(0.0, 0.0, "k^", markersize=9, label="A")
    map_axis.plot(
        config.goal_local.x,
        config.goal_local.y,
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
        north = [point[0] for point in points]
        east = [point[1] for point in points]
        map_axis.plot(
            north,
            east,
            color=color,
            linewidth=1.8,
            label=f"sysid {sysid}",
        )
        map_axis.plot(north[0], east[0], "o", color=color, markersize=4)
        map_axis.plot(north[-1], east[-1], "s", color=color, markersize=4)

    plan_events = [event for event in events if event.get("event") == "plan"]
    for index, event in enumerate(plan_events):
        points = event.get("points", [])
        if not points:
            continue
        map_axis.plot(
            [point[0] for point in points],
            [point[1] for point in points],
            color="dimgray",
            linewidth=1.0,
            linestyle=":",
            alpha=0.8,
            label="planned path" if index == 0 else None,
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
        map_axis.plot(
            position[0],
            position[1],
            "x",
            color="black",
            markersize=10,
            markeredgewidth=2,
            label="detection" if index == 0 else None,
        )

    corner_events = [event for event in events if event.get("event") == "corner_reached"]
    for index, event in enumerate(corner_events):
        corner = event.get("corner")
        if not corner:
            continue
        map_axis.plot(
            corner[0],
            corner[1],
            "D",
            color="black",
            markersize=6,
            label="corner reached" if index == 0 else None,
        )

    map_axis.set_title("NED track")
    map_axis.set_xlabel("north [m]")
    map_axis.set_ylabel("east [m]")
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
        config.mission.r_warn_m,
        color="tab:orange",
        linestyle="--",
        linewidth=1.0,
        label="r_warn",
    )
    clearance_axis.axhline(
        config.mission.r_abort_m,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label="r_abort",
    )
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
