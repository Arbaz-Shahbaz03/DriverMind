"""Phase 5 automated tests for autonomous vehicle control in MetaDrive."""

from metadrive.envs.metadrive_env import MetaDriveEnv

from decision_system.driving_policy import DrivingPolicy
from simulator.metadrive_adapter import get_ego_state
from simulator.observation_extractor import extract_live_feature_dict
from simulator.vehicle_controller import VehicleController
from utils.config_loader import load_yaml_config


def _make_empty_env(map_str: str = "SC", horizon: int = 200) -> MetaDriveEnv:
    return MetaDriveEnv(config={
        "num_scenarios": 1,
        "start_seed": 42,
        "map": map_str,
        "traffic_density": 0.0,
        "use_render": False,
        "horizon": horizon,
    })


def test_lane_keeping_on_straight_and_curve():
    cfg = load_yaml_config("config/simulation.yaml")["control"]
    controller = VehicleController(cfg)
    policy = DrivingPolicy(cfg)
    env = _make_empty_env("SC", horizon=150)

    try:
        env.reset()
        ego_state = get_ego_state(env)
        policy.reset(ego_state["lane_idx_0"])
        start_lane = ego_state["lane_idx_0"]

        for _ in range(80):
            feat, ego_state, _ = extract_live_feature_dict(env, prev_speed_mps=ego_state["speed_mps"])
            decision = policy.select_manoeuvre({"label": "KEEP_LANE"}, feat, ego_state)
            action = controller.compute_action(env, decision["target_lane_idx"], decision["target_speed_mps"])
            _, _, terminated, truncated, _ = env.step(action)
            assert not ego_state["out_of_road"]
            if terminated or truncated:
                break

        final_state = get_ego_state(env)
        assert final_state["lane_idx_0"] == start_lane
        assert final_state["speed_mps"] > 8.0
    finally:
        env.close()


def test_controlled_left_and_right_lane_changes():
    cfg = load_yaml_config("config/simulation.yaml")["control"]
    controller = VehicleController(cfg)
    policy = DrivingPolicy(cfg)
    env = _make_empty_env("SSS", horizon=250)

    try:
        env.reset()
        ego_state = get_ego_state(env)
        policy.reset(ego_state["lane_idx_0"])
        assert ego_state["lane_idx_0"] == 1

        # 1. Request left lane change (1 -> 0), then maintain lane
        left_requested = False
        for _ in range(45):
            feat, ego_state, _ = extract_live_feature_dict(env, prev_speed_mps=ego_state["speed_mps"])
            req = "KEEP_LANE" if left_requested else "CHANGE_LANE_LEFT"
            decision = policy.select_manoeuvre({"label": req}, feat, ego_state)
            if decision["manoeuvre"] == "CHANGE_LANE_LEFT":
                left_requested = True
            action = controller.compute_action(env, decision["target_lane_idx"], decision["target_speed_mps"])
            env.step(action)

        after_left = get_ego_state(env)
        assert after_left["lane_idx_0"] == 0, f"Expected lane 0 after left change, got {after_left['lane_idx_0']}"

        # 2. Request right lane change (0 -> 1), then maintain lane
        right_requested = False
        for _ in range(55):
            feat, ego_state, _ = extract_live_feature_dict(env, prev_speed_mps=ego_state["speed_mps"])
            req = "KEEP_LANE" if right_requested else "CHANGE_LANE_RIGHT"
            decision = policy.select_manoeuvre({"label": req}, feat, ego_state)
            if decision["manoeuvre"] == "CHANGE_LANE_RIGHT" and not policy.lc_handler.cooldown_remaining:
                right_requested = True
            action = controller.compute_action(env, decision["target_lane_idx"], decision["target_speed_mps"])
            env.step(action)

        after_right = get_ego_state(env)
        assert after_right["lane_idx_0"] == 1, f"Expected lane 1 after right change, got {after_right['lane_idx_0']}"
    finally:
        env.close()


def test_traffic_aware_overtaking_and_return():
    cfg = load_yaml_config("config/simulation.yaml")["control"]
    controller = VehicleController(cfg)
    policy = DrivingPolicy(cfg)
    env = _make_empty_env("SSS", horizon=300)

    try:
        env.reset()
        ego = env.agent
        ego_state = get_ego_state(env)
        policy.reset(ego_state["lane_idx_0"])

        # Spawn a slower traffic vehicle 35 m ahead in the same lane (lane 1)
        from metadrive.component.vehicle.vehicle_type import DefaultVehicle
        lane1 = ego.navigation.current_ref_lanes[1]
        slow_car = env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_lane_index": lane1.index, "spawn_longitude": 40.0},
        )
        slow_car.set_velocity([3.0, 0.0])

        lanes_visited = set()
        entered_passing = False
        passed_slow_car = False

        for _ in range(160):
            # Keep slow car cruising slowly ahead
            slow_car.set_velocity([4.0, 0.0])
            feat, ego_state, _ = extract_live_feature_dict(env, prev_speed_mps=ego_state["speed_mps"])
            decision = policy.select_manoeuvre({"label": "KEEP_LANE"}, feat, ego_state)
            if decision["overtaking_state"] == "PASSING":
                entered_passing = True
            lanes_visited.add(ego_state["lane_idx_0"])
            if ego_state["position"][0] > float(slow_car.position[0]) + 10.0:
                passed_slow_car = True

            action = controller.compute_action(env, decision["target_lane_idx"], decision["target_speed_mps"])
            env.step(action)
            assert not ego_state["crash_vehicle"]
            assert not ego_state["out_of_road"]

        assert entered_passing, "Policy never triggered overtaking state for slower leader."
        assert 0 in lanes_visited, f"Expected ego to pass via left lane 0, visited {lanes_visited}"
        assert passed_slow_car, "Ego did not pass the slower vehicle."
    finally:
        env.close()
