# AP_FLAKE8_CLEAN
import math
from pathlib import Path

import pytest

from swarm_research.config import ConfigError, config_from_dict, load_config
from swarm_research.geometry import Vec2


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "cmac_v_obstacle.json"
HOME_CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "configs" / "home_with_obstacle.json"
)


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
    assert config.envelope_margin_m == pytest.approx(math.sqrt(450.0) + 5.0)
    assert config.leader_inflation_m == pytest.approx(5.0)
    assert config.formation_inflation_ceiling_m == pytest.approx(math.sqrt(450.0) + 5.0)
    assert config.planner_inflation_m == pytest.approx(5.0)


def test_home_with_obstacle_derives_offsets_from_site():
    config = load_config(HOME_CONFIG_PATH)
    assert config.name == "home_with_obstacle"
    assert config.site is not None
    assert config.site.start_lat_deg == pytest.approx(51.61641429850802)
    assert config.site.start_lon_deg == pytest.approx(39.165123653486404)
    assert config.site.start_alt_msl_m == 0.0
    assert config.site.start_heading_deg == 0.0
    assert config.goal_local.x == pytest.approx(-147.89216177511466, abs=1e-6)
    assert config.goal_local.y == pytest.approx(702.0424776528452, abs=1e-6)
    assert config.obstacle_local.center.x == pytest.approx(-89.60473351245997, abs=1e-6)
    assert config.obstacle_local.center.y == pytest.approx(417.5717339197729, abs=1e-6)
    assert config.obstacle_local.yaw_deg == pytest.approx(-3.0)
    assert config.mission.detect_distance_m == 100.0
    assert config.mission.mission_timeout_s == 300.0
    assert config.mission.angle_max_deg == pytest.approx(45.0)


def test_config_rejects_site_combined_with_relative_offsets():
    site = {
        "start": {"lat_deg": 0.0, "lon_deg": 0.0},
        "goal": {"lat_deg": 0.0, "lon_deg": 0.001},
        "obstacle": {"lat_deg": 0.0, "lon_deg": 0.0005},
    }
    with pytest.raises(ConfigError, match="goal_offset_ned"):
        config_from_dict(
            {
                "site": site,
                "mission": {
                    "goal_offset_ned": [10.0, 0.0],
                    "obstacle": {"length_m": 2.0, "width_m": 2.0},
                },
            }
        )
    with pytest.raises(ConfigError, match="center_offset_ned"):
        config_from_dict(
            {
                "site": site,
                "mission": {
                    "obstacle": {
                        "center_offset_ned": [1.0, 2.0],
                        "length_m": 2.0,
                        "width_m": 2.0,
                    },
                },
            }
        )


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


def test_angle_max_deg_default_and_validation():
    config = config_from_dict(
        {
            "mission": {
                "goal_offset_ned": [10.0, 0.0],
                "obstacle": {"length_m": 2.0, "width_m": 2.0},
            },
        }
    )
    assert config.mission.angle_max_deg == pytest.approx(45.0)

    with pytest.raises(ConfigError, match="angle_max_deg"):
        config_from_dict(
            {
                "mission": {
                    "goal_offset_ned": [10.0, 0.0],
                    "obstacle": {"length_m": 2.0, "width_m": 2.0},
                    "angle_max_deg": 5.0,
                },
            }
        )
