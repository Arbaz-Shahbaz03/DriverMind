"""Phase 6 automated tests for the DriveMind rule-based safety controller."""

from metadrive.component.vehicle.vehicle_type import DefaultVehicle
from metadrive.envs.metadrive_env import MetaDriveEnv

from decision_system.safety_controller import SafetyController
from simulator.metadrive_adapter import get_ego_state
from simulator.observation_extractor import extract_live_feature_dict
from simulator.vehicle_controller import VehicleController
from utils.config_loader import load_yaml_config


def _base_features(**overrides):
    feat = {
        "ego_speed_mps": 12.0,
        "ego_acc_mps2": 0.0,
        "lane_id": 2.0,
        "left_lane_exists": 1.0,
        "right_lane_exists": 1.0,
        "lead_dist_m": 60.0,
        "lead_rel_speed_mps": 0.0,
        "left_front_dist_m": 60.0,
        "left_front_rel_speed_mps": 0.0,
        "left_rear_dist_m": 60.0,
        "left_rear_rel_speed_mps": 0.0,
        "right_front_dist_m": 60.0,
        "right_front_rel_speed_mps": 0.0,
        "right_rear_dist_m": 60.0,
        "right_rear_rel_speed_mps": 0.0,
    }
    feat.update(overrides)
    return feat


def test_reject_unsafe_left_lane_change_when_occupied():
    safety_cfg = load_yaml_config("config/simulation.yaml")["safety"]
    safety = SafetyController(safety_cfg)

    feat = _base_features(left_front_dist_m=6.0)
    ego_state = {"lane_idx_0": 1, "num_lanes": 3, "speed_mps": 12.0}
    ann_pred = {"label": "CHANGE_LANE_LEFT", "confidence": 0.82}
    policy_dec = {"manoeuvre": "CHANGE_LANE_LEFT", "target_lane_idx": 0, "target_speed_mps": 14.0}

    res = safety.evaluate(ann_pred, policy_dec, feat, ego_state, nearby_objects=[])
    assert res["override"] is True
    assert res["safety_decision"] == "REJECT_UNSAFE_LANE_CHANGE"
    assert res["final_manoeuvre"] == "KEEP_LANE"
    assert res["target_lane_idx"] == 1
    assert "Left" in res["override_reason"]


def test_emergency_braking_on_critical_front_gap():
    safety_cfg = load_yaml_config("config/simulation.yaml")["safety"]
    safety = SafetyController(safety_cfg)

    feat = _base_features(lead_dist_m=8.0, lead_rel_speed_mps=-6.0)
    ego_state = {"lane_idx_0": 1, "num_lanes": 3, "speed_mps": 12.0}
    ann_pred = {"label": "KEEP_LANE", "confidence": 0.91}
    policy_dec = {"manoeuvre": "KEEP_LANE", "target_lane_idx": 1, "target_speed_mps": 14.0}

    res = safety.evaluate(ann_pred, policy_dec, feat, ego_state, nearby_objects=[])
    assert res["override"] is True
    assert res["emergency_brake"] is True
    assert res["safety_decision"] == "EMERGENCY_BRAKE"
    assert res["target_speed_mps"] == 0.0


def test_obstacle_evade_or_brake():
    safety_cfg = load_yaml_config("config/simulation.yaml")["safety"]
    safety = SafetyController(safety_cfg)

    feat = _base_features(lead_dist_m=18.0)
    ego_state = {"lane_idx_0": 1, "num_lanes": 3, "speed_mps": 10.0}
    ann_pred = {"label": "KEEP_LANE", "confidence": 0.90}
    policy_dec = {"manoeuvre": "KEEP_LANE", "target_lane_idx": 1, "target_speed_mps": 14.0}
    nearby = [{"id": "cone1", "type": "TrafficCone", "is_obstacle": True, "lane_offset": 0, "long_offset_m": 19.0, "gap_m": 18.0, "speed_mps": 0.0}]

    res = safety.evaluate(ann_pred, policy_dec, feat, ego_state, nearby_objects=nearby)
    assert res["override"] is True
    assert res["obstacle_detected"] is True
    assert res["final_manoeuvre"] == "CHANGE_LANE_LEFT"


def test_live_metadrive_emergency_braking_prevents_collision():
    raw_cfg = load_yaml_config("config/simulation.yaml")
    controller = VehicleController(raw_cfg["control"])
    safety = SafetyController(raw_cfg["safety"])
    env = MetaDriveEnv(config={
        "num_scenarios": 1,
        "start_seed": 42,
        "map": "SSS",
        "traffic_density": 0.0,
        "use_render": False,
        "horizon": 180,
    })

    try:
        env.reset()
        ego = env.agent
        lane1 = ego.navigation.current_ref_lanes[1]
        # Spawn a stopped obstacle car 42m ahead in the same lane
        env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_lane_index": lane1.index, "spawn_longitude": 47.0},
        )

        ego_state = get_ego_state(env)
        brake_triggered = False

        for _ in range(90):
            feat, ego_state, nearby = extract_live_feature_dict(env, prev_speed_mps=ego_state["speed_mps"])
            ann_pred = {"label": "KEEP_LANE", "confidence": 0.95}
            policy_dec = {"manoeuvre": "KEEP_LANE", "target_lane_idx": 1, "target_speed_mps": 14.0}
            safe_dec = safety.evaluate(ann_pred, policy_dec, feat, ego_state, nearby)

            if safe_dec["emergency_brake"]:
                brake_triggered = True

            action = controller.compute_action(
                env,
                safe_dec["target_lane_idx"],
                safe_dec["target_speed_mps"],
                emergency_brake=safe_dec["emergency_brake"],
            )
            env.step(action)
            assert not ego_state["crash_vehicle"], "Ego collided despite safety emergency braking!"

        assert brake_triggered, "Safety controller did not trigger emergency braking for stopped vehicle."
    finally:
        env.close()
