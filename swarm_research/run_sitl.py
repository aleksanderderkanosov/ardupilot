"""Launch SITL for a scenario that defines its absolute start site."""

# AP_FLAKE8_CLEAN

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

from .config import ConfigError, SwarmConfig, load_config


QGC_STREAM_PARAMS = (
    "MAV1_EXT_STAT=10",
    "MAV1_POSITION=10",
    "MAV1_EXTRA1=10",
    "MAV1_EXTRA2=5",
    "MAV1_EXTRA3=10",
)


def build_sitl_command(config: SwarmConfig) -> list[str]:
    site = config.site
    if site is None:
        raise ConfigError("scenario has no site; cannot launch SITL")
    repo_root = Path(__file__).resolve().parents[1]
    sim_vehicle = repo_root / "Tools" / "autotest" / "sim_vehicle.py"
    location = (
        f"{site.start_lat_deg},{site.start_lon_deg},"
        f"{site.start_alt_msl_m},{site.start_heading_deg}"
    )
    return [
        sys.executable,
        str(sim_vehicle),
        "-v",
        "Copter",
        "--console",
        "--count",
        str(len(config.all_sysids)),
        "--auto-sysid",
        "--custom-location",
        location,
        "--auto-offset-line",
        "90,10",
        "--mcast",
        "--no-mavproxy",
        #"--no-rebuild",
        "--param",
        ",".join(QGC_STREAM_PARAMS),
    ]


def _parse_args() -> argparse.Namespace:
    default_config = Path(__file__).resolve().parent / "configs" / "home_with_obstacle.json"
    parser = argparse.ArgumentParser(description="Launch SITL for a scenario site")
    parser.add_argument("--config", default=str(default_config), help="scenario JSON")
    parser.add_argument(
        "--print-only",
        action="store_true",
        help="print the sim_vehicle command without running it",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        config = load_config(args.config)
        command = build_sitl_command(config)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.print_only:
        print(shlex.join(command))
        return 0
    os.chdir(Path(__file__).resolve().parents[1])
    os.execv(command[0], command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
