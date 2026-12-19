"""DriveMind end-to-end simulation runner (Phases 1-8).

Runs MetaDrive 3D simulation with:
    - Live 15-feature observation extraction
    - Trained PyTorch ANN manoeuvre prediction
    - Traffic-aware DrivingPolicy + rule-based SafetyController
    - Continuous VehicleController
    - Optional live Tkinter engineering dashboard with checkpoint switching

Usage:
    python -m simulator.main
    python -m simulator.main --render --dashboard
    python -m simulator.main --scenario slow_leader --steps 150 --save-log
    python -m simulator.main --checkpoint models/checkpoints/ann_v3_strong_weights.pt
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from dashboard.telemetry import build_telemetry_record
from dashboard.visualization import plot_episode_telemetry
from decision_system.driving_policy import DrivingPolicy
from decision_system.safety_controller import SafetyController
from models.model_loader import list_available_checkpoints, load_checkpoint
from preprocessing.feature_engineering import FEATURE_COLUMNS
from simulator.environment import create_environment, reset_environment
from simulator.metadrive_adapter import get_ego_state
from simulator.observation_extractor import (
    extract_live_feature_dict,
    feature_dict_to_vector,
    predict_manoeuvre,
)
from simulator.traffic_manager import SUPPORTED_SCENARIOS, configure_scenario_traffic
from simulator.vehicle_controller import VehicleController
from utils.config_loader import PROJECT_ROOT
from utils.logging_utils import EpisodeLogger


def run_phase1_demo(
    config_path: str = "config/simulation.yaml",
    use_render: bool | None = None,
    num_steps: int | None = None,
) -> Dict[str, Any]:
    """Minimal Phase 1 MetaDrive lifecycle runner (kept for Phase 1 test compatibility)."""
    env, raw_config = create_environment(config_path=config_path, use_render=use_render)
    phase1_cfg = raw_config.get("phase1_test", {})
    steps_to_run = num_steps if num_steps is not None else int(phase1_cfg.get("num_steps", 20))
    throttle = float(phase1_cfg.get("throttle", 0.3))
    steering = float(phase1_cfg.get("steering", 0.0))

    summary: Dict[str, Any] = {
        "steps_executed": 0,
        "initial_speed_kmh": 0.0,
        "final_speed_kmh": 0.0,
        "initial_position": None,
        "final_position": None,
        "obs_shape": None,
        "terminated": False,
        "truncated": False,
        "closed_cleanly": False,
    }

    try:
        obs, _ = reset_environment(env)
        summary["obs_shape"] = getattr(obs, "shape", None)
        ego = env.agent
        summary["initial_speed_kmh"] = float(ego.speed_km_h)
        summary["initial_position"] = tuple(round(float(v), 3) for v in ego.position)

        action = [steering, throttle]
        for step in range(1, steps_to_run + 1):
            _, _, terminated, truncated, _ = env.step(action)
            summary["steps_executed"] = step
            if terminated or truncated:
                summary["terminated"] = bool(terminated)
                summary["truncated"] = bool(truncated)
                break

        ego = env.agent
        summary["final_speed_kmh"] = float(ego.speed_km_h)
        summary["final_position"] = tuple(round(float(v), 3) for v in ego.position)
    finally:
        env.close()
        summary["closed_cleanly"] = True

    return summary


def run_autonomous_simulation(
    config_path: str = "config/simulation.yaml",
    checkpoint_path: Optional[str | Path] = None,
    scenario: str = "normal",
    use_render: Optional[bool] = None,
    use_dashboard: bool = False,
    num_steps: int = 150,
    save_log: bool = False,
) -> Dict[str, Any]:
    """Run the full DriveMind autonomous driving simulation."""
    if scenario not in SUPPORTED_SCENARIOS:
        raise ValueError(f"Unsupported scenario '{scenario}'. Choose from {SUPPORTED_SCENARIOS}.")

    available_ckpts = list_available_checkpoints()
    if not available_ckpts:
        raise FileNotFoundError("No trained ANN checkpoints found in models/checkpoints/.")

    ckpt_map = {p.stem: p for p in available_ckpts}
    selected_path = Path(checkpoint_path) if checkpoint_path is not None else available_ckpts[-1]
    model, ckpt = load_checkpoint(selected_path, expected_features=FEATURE_COLUMNS, device="cpu")
    active_model_name = str(ckpt.get("model_name", selected_path.stem))

    env, raw_cfg = create_environment(config_path=config_path, use_render=use_render)
    # Controlled scenarios spawn specific traffic objects on an uncluttered 3-lane highway.
    if scenario != "normal":
        env.config["map"] = "SSS"
        env.config["traffic_density"] = 0.0

    control_cfg = raw_cfg.get("control", {})
    safety_cfg = raw_cfg.get("safety", {})
    dt = float(raw_cfg.get("simulation", {}).get("physics_world_step_size", 0.02)) * float(
        raw_cfg.get("simulation", {}).get("decision_repeat", 5)
    )

    policy = DrivingPolicy(control_cfg)
    safety = SafetyController(safety_cfg)
    controller = VehicleController(control_cfg)
    logger = EpisodeLogger()

    state_holder: Dict[str, Any] = {
        "model": model,
        "ckpt": ckpt,
        "name": active_model_name,
        "reset_requested": False,
    }

    dash = None
    if use_dashboard:
        from dashboard.dashboard import DriveMindDashboard

        def _on_model_switch(new_name: str) -> None:
            if new_name in ckpt_map:
                new_m, new_c = load_checkpoint(ckpt_map[new_name], expected_features=FEATURE_COLUMNS, device="cpu")
                state_holder["model"] = new_m
                state_holder["ckpt"] = new_c
                state_holder["name"] = str(new_c.get("model_name", new_name))
                state_holder["reset_requested"] = True
                print(f"[Dashboard] Switched active ANN checkpoint to: {state_holder['name']}")

        dash = DriveMindDashboard(
            available_models=list(ckpt_map.keys()),
            active_model=selected_path.stem,
            on_model_select=_on_model_switch,
        )

    manoeuvre_counts: Dict[str, int] = {}
    ann_counts: Dict[str, int] = {}

    try:
        reset_environment(env)
        spawned_cars = configure_scenario_traffic(env, scenario)
        ego_state = get_ego_state(env)
        policy.reset(ego_state["lane_idx_0"])
        prev_speed = ego_state["speed_mps"]

        print(f"DriveMind started | scenario={scenario} | model={state_holder['name']} | steps={num_steps}")

        for step in range(1, num_steps + 1):
            if state_holder["reset_requested"]:
                state_holder["reset_requested"] = False
                reset_environment(env)
                spawned_cars = configure_scenario_traffic(env, scenario)
                ego_state = get_ego_state(env)
                policy.reset(ego_state["lane_idx_0"])
                prev_speed = ego_state["speed_mps"]

            for car in spawned_cars:
                try:
                    car.set_velocity([4.0, 0.0])
                except Exception:
                    pass

            feat_dict, ego_state, nearby = extract_live_feature_dict(
                env, prev_speed_mps=prev_speed, dt_seconds=dt
            )
            prev_speed = ego_state["speed_mps"]

            vec = feature_dict_to_vector(feat_dict, FEATURE_COLUMNS)
            ann_pred = predict_manoeuvre(state_holder["model"], state_holder["ckpt"], vec)
            policy_dec = policy.select_manoeuvre(ann_pred, feat_dict, ego_state)
            safe_dec = safety.evaluate(ann_pred, policy_dec, feat_dict, ego_state, nearby)

            action = controller.compute_action(
                env,
                target_lane_idx=safe_dec["target_lane_idx"],
                target_speed_mps=safe_dec["target_speed_mps"],
                emergency_brake=safe_dec["emergency_brake"],
            )

            _, _, terminated, truncated, _ = env.step(action)

            ann_counts[ann_pred["label"]] = ann_counts.get(ann_pred["label"], 0) + 1
            manoeuvre_counts[safe_dec["final_manoeuvre"]] = (
                manoeuvre_counts.get(safe_dec["final_manoeuvre"], 0) + 1
            )

            rec = build_telemetry_record(
                step=step,
                model_name=state_holder["name"],
                ego_state=ego_state,
                feature_dict=feat_dict,
                nearby_objects=nearby,
                ann_prediction=ann_pred,
                safety_decision=safe_dec,
                action=action,
            )
            logger.log_step(rec)

            if dash is not None:
                dash.update(rec)

            if step == 1 or step % 25 == 0 or safe_dec["override"]:
                ov_tag = f" | OVERRIDE: {safe_dec['safety_decision']} ({safe_dec['override_reason']})" if safe_dec["override"] else ""
                print(
                    f"Step {step:03d}: v={rec['speed_kmh']:>5.1f} km/h | lane={rec['lane_id']} | "
                    f"lead={rec['lead_dist_m']:>5.1f}m | ANN={rec['ann_prediction']} ({rec['ann_confidence']:.0f}%) | "
                    f"final={rec['final_manoeuvre']}{ov_tag}"
                )

            if terminated or truncated:
                break
    finally:
        if dash is not None:
            dash.close()
        env.close()

    summary = logger.summarize()
    summary["scenario"] = scenario
    summary["model_name"] = state_holder["name"]
    summary["ann_prediction_counts"] = ann_counts
    summary["final_manoeuvre_counts"] = manoeuvre_counts

    if save_log and logger.records:
        log_path = PROJECT_ROOT / "outputs" / "logs" / f"sim_{scenario}_{state_holder['name']}.json"
        plot_path = PROJECT_ROOT / "outputs" / "recordings" / f"sim_{scenario}_{state_holder['name']}.png"
        logger.save_json(log_path)
        plot_episode_telemetry(
            logger.records,
            plot_path,
            title=f"DriveMind — {scenario} ({state_holder['name']})",
        )
        summary["log_path"] = str(log_path)
        summary["plot_path"] = str(plot_path)
        print(f"Saved log: {log_path}")
        print(f"Saved telemetry plot: {plot_path}")

    return summary


def main() -> None:
    # When launched via pythonw.exe (e.g. DriveMind.exe), stdout/stderr may be None.
    if sys.stdout is None or sys.stderr is None:
        log_dir = PROJECT_ROOT / "outputs" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(log_dir / "drivemind_app.log", "a", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file

    parser = argparse.ArgumentParser(description="DriveMind Autonomous Driving Simulation Runner")
    parser.add_argument("--config", default="config/simulation.yaml")
    parser.add_argument("--checkpoint", default=None, help="Path to trained .pt ANN checkpoint.")
    parser.add_argument("--scenario", default="normal", choices=SUPPORTED_SCENARIOS)
    parser.add_argument("--render", action="store_true", help="Enable MetaDrive 3D window.")
    parser.add_argument("--dashboard", action="store_true", help="Open live Tkinter dashboard.")
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--save-log", action="store_true", help="Save JSON log and PNG telemetry plot.")
    args = parser.parse_args()

    use_render = True if args.render else None
    run_autonomous_simulation(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        scenario=args.scenario,
        use_render=use_render,
        use_dashboard=args.dashboard,
        num_steps=args.steps,
        save_log=args.save_log,
    )


if __name__ == "__main__":
    main()
