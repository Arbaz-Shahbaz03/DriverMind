"""Phase 2 automated tests for NGSIM preprocessing, features, labels, and splitting."""

import numpy as np
import pandas as pd

from preprocessing.clean_data import FT_TO_M, clean_ngsim_dataframe
from preprocessing.feature_engineering import FEATURE_COLUMNS, MAX_SENSOR_DIST_M, extract_traffic_features
from preprocessing.generate_labels import (
    LABEL_CHANGE_LANE_LEFT,
    LABEL_CHANGE_LANE_RIGHT,
    LABEL_KEEP_LANE,
    generate_manoeuvre_labels,
)
from preprocessing.prepare_dataset import (
    apply_standard_scaler,
    fit_standard_scaler,
    split_by_vehicle,
)


def _make_synthetic_raw_rows():
    """Create a small, controlled synthetic DataFrame matching real NGSIM schema."""
    rows = []
    # Vehicle 1 in lane 2 at t=0, plus leader in lane 2, left car in lane 1, right car in lane 3
    rows.append({
        "vehicle_id": 1, "frame_id": 1, "global_time": 1000,
        "local_x": 18.0, "local_y": 100.0, "v_length": 15.0, "v_width": 6.5,
        "v_vel": 30.0, "v_acc": 0.0, "lane_id": 2, "location": "us-101",
    })
    # Duplicate row for vehicle 1 (should be dropped by clean_ngsim_dataframe)
    rows.append(dict(rows[0]))
    # Missing value row (should be dropped)
    rows.append({
        "vehicle_id": 99, "frame_id": 1, "global_time": 1000,
        "local_x": "NA", "local_y": 100.0, "v_length": 15.0, "v_width": 6.5,
        "v_vel": 30.0, "v_acc": 0.0, "lane_id": 2, "location": "us-101",
    })
    # Same-lane leader (ahead by 50 ft center-to-center, slower)
    rows.append({
        "vehicle_id": 2, "frame_id": 1, "global_time": 1000,
        "local_x": 18.0, "local_y": 150.0, "v_length": 15.0, "v_width": 6.5,
        "v_vel": 20.0, "v_acc": 0.0, "lane_id": 2, "location": "us-101",
    })
    # Left-adjacent vehicle (lane 1, ahead by 60 ft, faster)
    rows.append({
        "vehicle_id": 3, "frame_id": 1, "global_time": 1000,
        "local_x": 6.0, "local_y": 160.0, "v_length": 15.0, "v_width": 6.5,
        "v_vel": 40.0, "v_acc": 0.0, "lane_id": 1, "location": "us-101",
    })
    # Right-adjacent vehicle (lane 3, behind by 40 ft, faster)
    rows.append({
        "vehicle_id": 4, "frame_id": 1, "global_time": 1000,
        "local_x": 30.0, "local_y": 60.0, "v_length": 15.0, "v_width": 6.5,
        "v_vel": 35.0, "v_acc": 0.0, "lane_id": 3, "location": "us-101",
    })
    # Non-mainline auxiliary lane (lane 6, should be dropped)
    rows.append({
        "vehicle_id": 5, "frame_id": 1, "global_time": 1000,
        "local_x": 70.0, "local_y": 100.0, "v_length": 15.0, "v_width": 6.5,
        "v_vel": 25.0, "v_acc": 0.0, "lane_id": 6, "location": "us-101",
    })
    return pd.DataFrame(rows)


def test_clean_removes_duplicates_missing_and_converts_units():
    raw_df = _make_synthetic_raw_rows()
    cleaned_df, stats = clean_ngsim_dataframe(raw_df, valid_lanes=(1, 2, 3, 4, 5))

    assert stats["dropped_missing_required"] == 1
    assert stats["dropped_duplicates"] == 1
    assert stats["dropped_non_mainline_lanes"] == 1
    assert stats["cleaned_rows"] == 4

    v1 = cleaned_df[cleaned_df["vehicle_id"] == 1].iloc[0]
    assert np.isclose(v1["v_vel_mps"], 30.0 * FT_TO_M)
    assert np.isclose(v1["local_y_m"], 100.0 * FT_TO_M)


def test_feature_extraction_adjacent_lanes_and_relative_speed():
    cleaned_df, _ = clean_ngsim_dataframe(_make_synthetic_raw_rows(), valid_lanes=(1, 2, 3, 4, 5))
    feat_df = extract_traffic_features(cleaned_df, valid_lanes=(1, 2, 3, 4, 5))

    for col in FEATURE_COLUMNS:
        assert col in feat_df.columns
    assert not feat_df[FEATURE_COLUMNS].isna().any().any()

    v1 = feat_df[feat_df["vehicle_id"] == 1].iloc[0]
    assert v1["left_lane_exists"] == 1.0
    assert v1["right_lane_exists"] == 1.0

    # Leader gap: (150 - 100) - 0.5*(15 + 15) = 35 ft
    assert np.isclose(v1["lead_dist_m"], 35.0 * FT_TO_M, atol=1e-3)
    # Leader relative speed: 20 - 30 = -10 ft/s (closing in)
    assert np.isclose(v1["lead_rel_speed_mps"], -10.0 * FT_TO_M, atol=1e-3)
    # Left-front: (160 - 100) - 15 = 45 ft, rel speed +10 ft/s
    assert np.isclose(v1["left_front_dist_m"], 45.0 * FT_TO_M, atol=1e-3)
    assert np.isclose(v1["left_front_rel_speed_mps"], 10.0 * FT_TO_M, atol=1e-3)
    # Right-rear: (100 - 60) - 15 = 25 ft, ego - rear = 30 - 35 = -5 ft/s (rear approaching)
    assert np.isclose(v1["right_rear_dist_m"], 25.0 * FT_TO_M, atol=1e-3)
    assert np.isclose(v1["right_rear_rel_speed_mps"], -5.0 * FT_TO_M, atol=1e-3)
    # No left-rear or right-front vehicle
    assert v1["left_rear_dist_m"] == MAX_SENSOR_DIST_M
    assert v1["right_front_dist_m"] == MAX_SENSOR_DIST_M


def test_label_generation_left_right_keep_and_jitter():
    def build_traj(vid, lane_seq):
        return pd.DataFrame({
            "vehicle_id": [vid] * len(lane_seq),
            "frame_id": list(range(len(lane_seq))),
            "global_time": [i * 100 for i in range(len(lane_seq))],
            "lane_id_raw": lane_seq,
        })

    # Horizon=4, confirm=3 -> window = 6
    # vid=1: stays in lane 3 -> KEEP_LANE
    # vid=2: lane 3 -> lane 2 (decreasing lane_id) -> CHANGE_LANE_LEFT
    # vid=3: lane 3 -> lane 4 (increasing lane_id) -> CHANGE_LANE_RIGHT
    # vid=4: unstable confirmation window [2, 3, 2] -> discarded
    df = pd.concat([
        build_traj(1, [3, 3, 3, 3, 3, 3, 3]),
        build_traj(2, [3, 3, 3, 3, 2, 2, 2]),
        build_traj(3, [3, 3, 3, 3, 4, 4, 4]),
        build_traj(4, [3, 3, 3, 3, 2, 3, 2]),
    ], ignore_index=True)

    labelled_df, counts = generate_manoeuvre_labels(df, horizon_frames=4, confirm_frames=3)
    by_vid = dict(zip(labelled_df["vehicle_id"], labelled_df["label"]))

    assert by_vid[1] == LABEL_KEEP_LANE
    assert by_vid[2] == LABEL_CHANGE_LANE_LEFT
    assert by_vid[3] == LABEL_CHANGE_LANE_RIGHT
    assert 4 not in by_vid
    assert counts["discarded_unstable_future"] == 1


def test_vehicle_level_split_has_zero_leakage_and_scaler_fits_train():
    df = pd.DataFrame({
        "vehicle_id": np.repeat(np.arange(1, 21), 5),
        "x1": np.linspace(0.0, 99.0, 100),
        "label": np.zeros(100, dtype=np.int64),
    })
    train_df, val_df, test_df = split_by_vehicle(df, train_ratio=0.7, val_ratio=0.15, seed=42)

    train_v = set(train_df["vehicle_id"])
    val_v = set(val_df["vehicle_id"])
    test_v = set(test_df["vehicle_id"])

    assert len(train_v & val_v) == 0
    assert len(train_v & test_v) == 0
    assert len(val_v & test_v) == 0
    assert len(train_v | val_v | test_v) == 20

    mean, std = fit_standard_scaler(train_df[["x1"]].to_numpy(dtype=np.float32))
    scaled_train = apply_standard_scaler(train_df[["x1"]].to_numpy(dtype=np.float32), mean, std)
    assert np.isclose(scaled_train.mean(), 0.0, atol=1e-4)
    assert np.isclose(scaled_train.std(), 1.0, atol=1e-4)
