# AP_FLAKE8_CLEAN
import sys
from pathlib import Path

import pytest

from swarm_research.config import ConfigError, load_config
from swarm_research.run_sitl import build_sitl_command


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "home_with_obstacle.json"
)
CMAC_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "cmac_v_obstacle.json"
)


def test_build_sitl_command_uses_home_site():
    config = load_config(CONFIG_PATH)
    command = build_sitl_command(config)
    assert command[0] == sys.executable
    assert command[1].endswith("Tools/autotest/sim_vehicle.py")
    assert command[command.index("-v") + 1] == "Copter"
    assert command[command.index("--count") + 1] == "3"
    assert command[command.index("--custom-location") + 1] == (
        "51.61641429850802,39.165123653486404,0.0,0.0"
    )
    assert command[command.index("--auto-offset-line") + 1] == "90,10"
    assert "--mcast" in command
    assert "--no-mavproxy" in command
    assert "--no-rebuild" in command


def test_build_sitl_command_sets_qgc_stream_rates():
    config = load_config(CONFIG_PATH)
    command = build_sitl_command(config)
    param_index = command.index("--param")
    assert command[param_index + 1].split(",") == [
        "MAV1_EXT_STAT=10",
        "MAV1_POSITION=10",
        "MAV1_EXTRA1=10",
        "MAV1_EXTRA2=5",
        "MAV1_EXTRA3=10",
    ]


def test_build_sitl_command_requires_site():
    config = load_config(CMAC_CONFIG_PATH)
    with pytest.raises(ConfigError, match="has no site"):
        build_sitl_command(config)
