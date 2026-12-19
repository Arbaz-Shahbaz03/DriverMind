"""Phase 4 & 8 integration tests: schema match, live ANN, safety overrides, and model switching."""

import numpy as np

from dashboard.telemetry import build_telemetry_record
from dashboard.visualization import plot_episode_telemetry
from models.model_loader import list_available_checkpoints, load_checkpoint
from preprocessing.feature_engineering import FEATURE_COLUMNS
from simulator.environment import create_environment, reset_environment
from simulator.main import run_autonomous_simulation
from simulator.observation_extractor import (
    extract_live_feature_dict,
    feature_dict_to_vector,
    predict_manoeuvre,
)


def test_live_metadrive_features_match_ann_and_predict():
    ckpts = list_available_checkpoints()
    assert ckpts, "Expected at least one trained checkpoint in models/checkpoints/."

    model, ckpt = load_checkpoint(ckpts[0], expected_features=FEATURE_COLUMNS, device="cpu")
    env, _ = create_environment(config_path="config/simulation.yaml", use_render=False)

    try:
        reset_environment(env)
        env.step([0.0, 0.3])

        feat_dict, ego_state, _ = extract_live_feature_dict(env, prev_speed_mps=0.0, dt_seconds=0.1)
        assert list(feat_dict.keys()) == FEATURE_COLUMNS

        vec = feature_dict_to_vector(feat_dict, FEATURE_COLUMNS)
        assert vec.shape == (len(FEATURE_COLUMNS),)
        assert np.all(np.isfinite(vec))

        pred = predict_manoeuvre(model, ckpt, vec)
        assert pred["class_id"] in (0, 1, 2)
        assert pred["label"] in ("KEEP_LANE", "CHANGE_LANE_LEFT", "CHANGE_LANE_RIGHT")
        assert 0.0 <= pred["confidence"] <= 1.0
        assert abs(sum(pred["probabilities"].values()) - 1.0) < 0.01
    finally:
        env.close()


def test_end_to_end_scenarios_and_model_switching(tmp_path):
    ckpts = list_available_checkpoints()
    assert len(ckpts) >= 2, "Expected multiple trained checkpoints for model switching."

    # 1. Model switching on identical normal scenario
    summaries = []
    for ckpt_path in ckpts[:2]:
        s = run_autonomous_simulation(
            checkpoint_path=ckpt_path,
            scenario="normal",
            use_render=False,
            use_dashboard=False,
            num_steps=40,
            save_log=False,
        )
        assert s["steps"] == 40
        assert s["collisions"] == 0
        summaries.append(s)

    assert summaries[0]["model_name"] != summaries[1]["model_name"]

    # 2. Obstacle emergency braking scenario
    obs_summary = run_autonomous_simulation(
        checkpoint_path=ckpts[-1],
        scenario="obstacle",
        use_render=False,
        use_dashboard=False,
        num_steps=80,
        save_log=False,
    )
    assert obs_summary["collisions"] == 0
    assert obs_summary["emergency_brakes"] >= 1


def test_telemetry_and_visualization_output(tmp_path):
    rec = build_telemetry_record(
        step=1,
        model_name="ann_v3_strong_weights",
        ego_state={
            "speed_mps": 10.0,
            "speed_kmh": 36.0,
            "ngsim_lane_id": 2,
            "position": (10.0, 3.5),
            "route_progress": 0.25,
            "crash_vehicle": False,
            "crash_object": False,
            "crash_sidewalk": False,
            "out_of_road": False,
        },
        feature_dict={col: 0.0 for col in FEATURE_COLUMNS} | {
            "lead_dist_m": 25.0,
            "lead_rel_speed_mps": -1.5,
            "left_lane_exists": 1.0,
            "right_lane_exists": 1.0,
        },
        nearby_objects=[],
        ann_prediction={"label": "KEEP_LANE", "confidence": 0.85, "probabilities": {"KEEP_LANE": 0.85}},
        safety_decision={
            "obstacle_detected": False,
            "emergency_brake": False,
            "override": False,
            "override_reason": "",
            "safety_decision": "APPROVED",
            "final_manoeuvre": "KEEP_LANE",
        },
        action=[0.0, 0.2],
    )
    out_png = tmp_path / "telemetry.png"
    plot_episode_telemetry([rec, {**rec, "step": 2, "speed_kmh": 38.0}], out_png)
    assert out_png.exists() and out_png.stat().st_size > 1000
