"""Shared prediction-time feature engineering for DriveMind.

All features computed here use ONLY observations available at the current
timestamp `global_time` (zero future observations), ensuring no target leakage.
The exact feature names and ordering defined in `FEATURE_COLUMNS` are shared
across:
    NGSIM preprocessing -> PyTorch ANN training -> MetaDrive live inference.

Coordinate convention verified on NGSIM US-101:
    - `lane_id` increases from left (1 = median/leftmost lane) to right (5 = rightmost mainline lane).
    - `local_x` increases from left to right (~12 ft / ~3.66 m per lane).
    - `local_y` increases in the forward direction of travel.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


MAX_SENSOR_DIST_M = 100.0
DEFAULT_SPEED_DIFF_MPS = 0.0

FEATURE_COLUMNS: List[str] = [
    "ego_speed_mps",
    "ego_acc_mps2",
    "lane_id",
    "left_lane_exists",
    "right_lane_exists",
    "lead_dist_m",
    "lead_rel_speed_mps",
    "left_front_dist_m",
    "left_front_rel_speed_mps",
    "left_rear_dist_m",
    "left_rear_rel_speed_mps",
    "right_front_dist_m",
    "right_front_rel_speed_mps",
    "right_rear_dist_m",
    "right_rear_rel_speed_mps",
]

FEATURE_DESCRIPTIONS: Dict[str, Dict[str, str]] = {
    "ego_speed_mps": {
        "description": "Ego vehicle longitudinal speed.",
        "source": "v_vel * 0.3048",
        "unit": "m/s",
        "prediction_time": "yes",
    },
    "ego_acc_mps2": {
        "description": "Ego vehicle longitudinal acceleration.",
        "source": "v_acc * 0.3048",
        "unit": "m/s^2",
        "prediction_time": "yes",
    },
    "lane_id": {
        "description": "Current travel lane index (1 = leftmost, increasing to right).",
        "source": "lane_id",
        "unit": "index",
        "prediction_time": "yes",
    },
    "left_lane_exists": {
        "description": "Binary indicator: 1.0 if an adjacent left lane exists, else 0.0.",
        "source": "lane_id > min_lane_id",
        "unit": "binary (0/1)",
        "prediction_time": "yes",
    },
    "right_lane_exists": {
        "description": "Binary indicator: 1.0 if an adjacent right lane exists, else 0.0.",
        "source": "lane_id < max_lane_id",
        "unit": "binary (0/1)",
        "prediction_time": "yes",
    },
    "lead_dist_m": {
        "description": "Bumper-to-bumper longitudinal gap to nearest leading vehicle in current lane (capped at 100 m).",
        "source": "local_y, v_length, lane_id at same global_time",
        "unit": "m",
        "prediction_time": "yes",
    },
    "lead_rel_speed_mps": {
        "description": "Relative speed to leading vehicle (lead_speed - ego_speed; negative = closing).",
        "source": "v_vel at same global_time",
        "unit": "m/s",
        "prediction_time": "yes",
    },
    "left_front_dist_m": {
        "description": "Longitudinal gap to nearest vehicle ahead in left-adjacent lane (capped at 100 m).",
        "source": "local_y, v_length, lane_id at same global_time",
        "unit": "m",
        "prediction_time": "yes",
    },
    "left_front_rel_speed_mps": {
        "description": "Relative speed to left-front vehicle (other_speed - ego_speed).",
        "source": "v_vel at same global_time",
        "unit": "m/s",
        "prediction_time": "yes",
    },
    "left_rear_dist_m": {
        "description": "Longitudinal gap to nearest vehicle behind in left-adjacent lane (capped at 100 m).",
        "source": "local_y, v_length, lane_id at same global_time",
        "unit": "m",
        "prediction_time": "yes",
    },
    "left_rear_rel_speed_mps": {
        "description": "Relative speed of ego vs left-rear vehicle (ego_speed - rear_speed; negative = rear closing).",
        "source": "v_vel at same global_time",
        "unit": "m/s",
        "prediction_time": "yes",
    },
    "right_front_dist_m": {
        "description": "Longitudinal gap to nearest vehicle ahead in right-adjacent lane (capped at 100 m).",
        "source": "local_y, v_length, lane_id at same global_time",
        "unit": "m",
        "prediction_time": "yes",
    },
    "right_front_rel_speed_mps": {
        "description": "Relative speed to right-front vehicle (other_speed - ego_speed).",
        "source": "v_vel at same global_time",
        "unit": "m/s",
        "prediction_time": "yes",
    },
    "right_rear_dist_m": {
        "description": "Longitudinal gap to nearest vehicle behind in right-adjacent lane (capped at 100 m).",
        "source": "local_y, v_length, lane_id at same global_time",
        "unit": "m",
        "prediction_time": "yes",
    },
    "right_rear_rel_speed_mps": {
        "description": "Relative speed of ego vs right-rear vehicle (ego_speed - rear_speed; negative = rear closing).",
        "source": "v_vel at same global_time",
        "unit": "m/s",
        "prediction_time": "yes",
    },
}


def _nearest_in_lane(
    ego_y: float,
    ego_v: float,
    ego_len: float,
    other_y: np.ndarray,
    other_v: np.ndarray,
    other_len: np.ndarray,
    max_dist: float,
    direction: str,
) -> Tuple[float, float]:
    """Compute (gap_m, rel_speed_mps) to nearest vehicle in a lane slice.

    For `direction == 'front'`: considers vehicles with `other_y > ego_y`,
    returns `rel_speed = other_speed - ego_speed`.
    For `direction == 'rear'`: considers vehicles with `other_y < ego_y`,
    returns `rel_speed = ego_speed - other_speed`.
    """
    if other_y.size == 0:
        return max_dist, DEFAULT_SPEED_DIFF_MPS

    if direction == "front":
        dy = other_y - ego_y
        mask = dy > 0.0
        if not np.any(mask):
            return max_dist, DEFAULT_SPEED_DIFF_MPS
        gaps = np.maximum(0.0, dy[mask] - 0.5 * (ego_len + other_len[mask]))
        idx = int(np.argmin(gaps))
        dist = float(min(max_dist, gaps[idx]))
        if dist >= max_dist:
            return max_dist, DEFAULT_SPEED_DIFF_MPS
        rel_v = float(other_v[mask][idx] - ego_v)
        return dist, rel_v

    # rear
    dy = ego_y - other_y
    mask = dy > 0.0
    if not np.any(mask):
        return max_dist, DEFAULT_SPEED_DIFF_MPS
    gaps = np.maximum(0.0, dy[mask] - 0.5 * (ego_len + other_len[mask]))
    idx = int(np.argmin(gaps))
    dist = float(min(max_dist, gaps[idx]))
    if dist >= max_dist:
        return max_dist, DEFAULT_SPEED_DIFF_MPS
    rel_v = float(ego_v - other_v[mask][idx])
    return dist, rel_v


def extract_traffic_features(
    cleaned_df: pd.DataFrame,
    valid_lanes: Tuple[int, ...] = (1, 2, 3, 4, 5),
    max_sensor_dist_m: float = MAX_SENSOR_DIST_M,
) -> pd.DataFrame:
    """Compute prediction-time traffic features for each observation.

    Surrounding vehicles are looked up strictly within the SAME `global_time`.
    """
    min_lane = min(valid_lanes)
    max_lane = max(valid_lanes)

    # Sort by time for grouped simultaneous-frame processing.
    df = cleaned_df.sort_values(["global_time", "lane_id", "local_y_m"]).reset_index(drop=True)
    n = len(df)

    out = {col: np.zeros(n, dtype=np.float32) for col in FEATURE_COLUMNS}
    out["ego_speed_mps"] = df["v_vel_mps"].to_numpy(dtype=np.float32)
    out["ego_acc_mps2"] = df["v_acc_mps2"].to_numpy(dtype=np.float32)
    lanes = df["lane_id"].to_numpy(dtype=np.int64)
    out["lane_id"] = lanes.astype(np.float32)
    out["left_lane_exists"] = (lanes > min_lane).astype(np.float32)
    out["right_lane_exists"] = (lanes < max_lane).astype(np.float32)

    # Default distances to max sensor range when no vehicle is detected.
    for col in [
        "lead_dist_m",
        "left_front_dist_m",
        "left_rear_dist_m",
        "right_front_dist_m",
        "right_rear_dist_m",
    ]:
        out[col].fill(float(max_sensor_dist_m))

    ys = df["local_y_m"].to_numpy(dtype=np.float64)
    vs = df["v_vel_mps"].to_numpy(dtype=np.float64)
    lens = df["v_length_m"].to_numpy(dtype=np.float64)
    times = df["global_time"].to_numpy(dtype=np.int64)

    # Find contiguous blocks sharing the exact same global_time.
    change_points = np.flatnonzero(np.diff(times)) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points, [n]))

    for s, e in zip(starts, ends):
        block_lanes = lanes[s:e]
        block_y = ys[s:e]
        block_v = vs[s:e]
        block_len = lens[s:e]

        # Pre-slice vehicles by lane within this timestamp.
        lane_slices: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for ln in np.unique(block_lanes):
            m = block_lanes == ln
            lane_slices[int(ln)] = (block_y[m], block_v[m], block_len[m])

        for offset in range(e - s):
            idx = s + offset
            ln = int(block_lanes[offset])
            ey = block_y[offset]
            ev = block_v[offset]
            elen = block_len[offset]

            # Same-lane leader (block is sorted by local_y_m, but use _nearest_in_lane for safety).
            sy, sv, sl = lane_slices[ln]
            d, rv = _nearest_in_lane(ey, ev, elen, sy, sv, sl, max_sensor_dist_m, "front")
            out["lead_dist_m"][idx] = d
            out["lead_rel_speed_mps"][idx] = rv

            # Left-adjacent lane (lane_id - 1).
            left_ln = ln - 1
            if left_ln in lane_slices:
                ly, lv, ll = lane_slices[left_ln]
                d, rv = _nearest_in_lane(ey, ev, elen, ly, lv, ll, max_sensor_dist_m, "front")
                out["left_front_dist_m"][idx] = d
                out["left_front_rel_speed_mps"][idx] = rv
                d, rv = _nearest_in_lane(ey, ev, elen, ly, lv, ll, max_sensor_dist_m, "rear")
                out["left_rear_dist_m"][idx] = d
                out["left_rear_rel_speed_mps"][idx] = rv

            # Right-adjacent lane (lane_id + 1).
            right_ln = ln + 1
            if right_ln in lane_slices:
                ry, rv_arr, rl = lane_slices[right_ln]
                d, rv = _nearest_in_lane(ey, ev, elen, ry, rv_arr, rl, max_sensor_dist_m, "front")
                out["right_front_dist_m"][idx] = d
                out["right_front_rel_speed_mps"][idx] = rv
                d, rv = _nearest_in_lane(ey, ev, elen, ry, rv_arr, rl, max_sensor_dist_m, "rear")
                out["right_rear_dist_m"][idx] = d
                out["right_rear_rel_speed_mps"][idx] = rv

    feature_df = pd.DataFrame(out)
    # Keep identifier columns for downstream label generation & vehicle-level splitting.
    feature_df.insert(0, "lane_id_raw", df["lane_id"].to_numpy(dtype=np.int64))
    feature_df.insert(0, "local_x_m", df["local_x_m"].to_numpy(dtype=np.float32))
    feature_df.insert(0, "global_time", df["global_time"].to_numpy(dtype=np.int64))
    feature_df.insert(0, "frame_id", df["frame_id"].to_numpy(dtype=np.int64))
    feature_df.insert(0, "vehicle_id", df["vehicle_id"].to_numpy(dtype=np.int64))

    return feature_df.sort_values(["vehicle_id", "global_time"]).reset_index(drop=True)
