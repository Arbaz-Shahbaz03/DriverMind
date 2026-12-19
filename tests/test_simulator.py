"""Phase 1 automated tests for the MetaDrive simulator environment."""

from simulator.environment import build_metadrive_config, load_simulation_config
from simulator.main import run_phase1_demo


def test_simulation_config_loads():
    raw = load_simulation_config("config/simulation.yaml")
    assert "simulation" in raw
    env_cfg = build_metadrive_config(raw, use_render=False)
    assert env_cfg["use_render"] is False
    assert env_cfg["traffic_density"] <= 0.2
    assert isinstance(env_cfg["window_size"], tuple)


def test_metadrive_phase1_lifecycle():
    summary = run_phase1_demo(
        config_path="config/simulation.yaml",
        use_render=False,
        num_steps=10,
    )
    assert summary["obs_shape"] is not None
    assert summary["steps_executed"] == 10
    assert summary["initial_position"] is not None
    assert summary["final_position"] is not None
    assert summary["closed_cleanly"] is True
    assert summary["final_position"] != summary["initial_position"]
