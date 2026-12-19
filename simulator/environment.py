"""Minimal MetaDrive environment wrapper for DriveMind Phase 1."""

from typing import Any, Dict, Tuple

from utils.config_loader import load_yaml_config


DEFAULT_SIM_CONFIG_PATH = "config/simulation.yaml"


def load_simulation_config(config_path: str = DEFAULT_SIM_CONFIG_PATH) -> Dict[str, Any]:
    """Load the simulation YAML configuration."""
    return load_yaml_config(config_path)


def build_metadrive_config(
    raw_config: Dict[str, Any],
    use_render: bool | None = None,
) -> Dict[str, Any]:
    """Convert DriveMind YAML settings into a MetaDrive environment config dict."""
    sim = raw_config.get("simulation", {})

    env_config: Dict[str, Any] = {
        "num_scenarios": sim.get("num_scenarios", 1),
        "start_seed": sim.get("start_seed", 42),
        "map": sim.get("map", "SS"),
        "traffic_density": sim.get("traffic_density", 0.1),
        "use_render": sim.get("use_render", False) if use_render is None else use_render,
        "window_size": tuple(sim.get("window_size", [960, 540])),
        "decision_repeat": sim.get("decision_repeat", 5),
        "horizon": sim.get("horizon", 200),
        "physics_world_step_size": sim.get("physics_world_step_size", 0.02),
        "show_interface": sim.get("show_interface", True),
        "show_logo": sim.get("show_logo", False),
        "show_fps": sim.get("show_fps", True),
    }
    return env_config


def create_environment(
    config_path: str = DEFAULT_SIM_CONFIG_PATH,
    use_render: bool | None = None,
):
    """Create and return a MetaDriveEnv instance."""
    from metadrive.envs.metadrive_env import MetaDriveEnv

    raw_config = load_simulation_config(config_path)
    env_config = build_metadrive_config(raw_config, use_render=use_render)
    return MetaDriveEnv(config=env_config), raw_config


def reset_environment(env) -> Tuple[Any, Dict[str, Any]]:
    """Reset the MetaDrive environment and return (observation, info)."""
    return env.reset()
