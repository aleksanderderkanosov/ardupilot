# AP_FLAKE8_CLEAN
import math
from pathlib import Path

import pytest

from swarm_research.config import ConfigError, config_from_dict, load_config
from swarm_research.geometry import Vec2


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "cmac_v_obstacle.json"


def test_load_scenario_config():
    config = load_config(CONFIG_PATH)
    assert config.name == "cmac_v_obstacle"
    assert config.leader_sysid == 1
    assert config.follower_sysids == (2, 3)
    assert config.goal_local == Vec2(300.0, -50.0)
    assert config.obstacle_local.center == Vec2(150.0, -25.0)
    assert config.obstacle_local.yaw_deg == pytest.approx(30.0)
    assert config.formation.offset_for(2) == Vec2(-15.0, -15.0)
    assert config.formation.offset_for(3) == Vec2(-15.0, 15.0)
    assert config.envelope_margin_m == pytest.approx(math.sqrt(450.0) + 8.0)
    assert config.planner_inflation_m == pytest.approx(math.sqrt(450.0) + 8.1)


def test_config_allows_direct_construction_with_defaults():
    config = config_from_dict(
        {
            "mission": {
                "goal_offset_ned": [10.0, 0.0],
                "obstacle": {
                    "length_m": 2.0,
                    "width_m": 2.0,
                },
            },
        }
    )
    assert config.leader_sysid == 1
    assert config.follower_sysids == (2, 3)
    assert config.mission.takeoff_altitude_m == 20.0
    assert config.mission.use_envelope


def test_config_rejects_invalid_obstacle_and_sysids():
    with pytest.raises(ConfigError):
        config_from_dict(
            {
                "vehicles": {
                    "leader_sysid": 1,
                    "followers": [{"sysid": 1, "offset_ned": [0.0, 0.0]}],
                },
                "mission": {
                    "goal_offset_ned": [10.0, 0.0],
                    "obstacle": {"length_m": 2.0, "width_m": 2.0},
                },
            }
        )
    with pytest.raises(ConfigError):
        config_from_dict(
            {
                "mission": {
                    "goal_offset_ned": [10.0, 0.0],
                    "obstacle": {"length_m": -2.0, "width_m": 2.0},
                },
            }
        )
