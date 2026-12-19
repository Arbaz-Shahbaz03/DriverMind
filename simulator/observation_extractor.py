"""Convert live MetaDrive observations into the exact 15-feature NGSIM schema.

Shared pipeline:
    MetaDrive live state
      -> extract_live_feature_dict()
      -> feature_dict_to_vector(FEATURE_COLUMNS)
      -> apply_checkpoint_scaler(ckpt)
      -> DriveMindMLP forward pass (CPU)
      -> (class_id, label_name, confidence, probabilities)
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.model_loader import apply_checkpoint_scaler
from preprocessing.feature_engineering import (
    DEFAULT_SPEED_DIFF_MPS,
    FEATURE_COLUMNS,
    MAX_SENSOR_DIST_M,
)
from simulator.metadrive_adapter import get_ego_state, get_nearby_objects


def _closest_in_direction(
    nearby: List[Dict[str, Any]],
    lane_offset: int,
    direction: str,
    ego_speed_mps: float,
    max_dist_m: float,
) -> Tuple[float, float]:
    """Return (gap_m, rel_speed_mps) for nearest object in `lane_offset`.

    Matches NGSIM feature definitions:
        - direction == 'front': other_speed - ego_speed (negative = closing on slower car)
        - direction == 'rear':  ego_speed - rear_speed  (negative = rear car closing fast)
    """
    candidates = []
    for obj in nearby:
        if obj["lane_offset"] != lane_offset:
            continue
        if direction == "front" and obj["long_offset_m"] > 0.0:
            candidates.append(obj)
        elif direction == "rear" and obj["long_offset_m"] < 0.0:
            candidates.append(obj)

    if not candidates:
        return float(max_dist_m), float(DEFAULT_SPEED_DIFF_MPS)

    best = min(candidates, key=lambda o: o["gap_m"])
    dist = float(min(max_dist_m, best["gap_m"]))
    if dist >= max_dist_m:
        return float(max_dist_m), float(DEFAULT_SPEED_DIFF_MPS)

    if direction == "front":
        rel_v = float(best["speed_mps"] - ego_speed_mps)
    else:
        rel_v = float(ego_speed_mps - best["speed_mps"])
    return dist, rel_v


def extract_live_feature_dict(
    env: Any,
    prev_speed_mps: Optional[float] = None,
    dt_seconds: float = 0.1,
    max_sensor_dist_m: float = MAX_SENSOR_DIST_M,
) -> Tuple[Dict[str, float], Dict[str, Any], List[Dict[str, Any]]]:
    """Extract the exact 15 NGSIM features plus ego_state and nearby objects."""
    ego_state = get_ego_state(env, prev_speed_mps=prev_speed_mps, dt_seconds=dt_seconds)
    nearby = get_nearby_objects(env, ego_state, max_dist_m=max_sensor_dist_m)
    ego_v = ego_state["speed_mps"]

    lead_d, lead_rv = _closest_in_direction(nearby, 0, "front", ego_v, max_sensor_dist_m)
    lf_d, lf_rv = _closest_in_direction(nearby, -1, "front", ego_v, max_sensor_dist_m)
    lr_d, lr_rv = _closest_in_direction(nearby, -1, "rear", ego_v, max_sensor_dist_m)
    rf_d, rf_rv = _closest_in_direction(nearby, 1, "front", ego_v, max_sensor_dist_m)
    rr_d, rr_rv = _closest_in_direction(nearby, 1, "rear", ego_v, max_sensor_dist_m)

    # Zero-out adjacent lane distances only? No: match NGSIM convention where
    # missing vehicles / nonexistent lanes default to MAX_SENSOR_DIST_M (100.0 m)
    # and left_lane_exists / right_lane_exists explicitly flags availability.
    features: Dict[str, float] = {
        "ego_speed_mps": float(ego_v),
        "ego_acc_mps2": float(ego_state["acc_mps2"]),
        "lane_id": float(ego_state["ngsim_lane_id"]),
        "left_lane_exists": 1.0 if ego_state["left_lane_exists"] else 0.0,
        "right_lane_exists": 1.0 if ego_state["right_lane_exists"] else 0.0,
        "lead_dist_m": lead_d,
        "lead_rel_speed_mps": lead_rv,
        "left_front_dist_m": lf_d,
        "left_front_rel_speed_mps": lf_rv,
        "left_rear_dist_m": lr_d,
        "left_rear_rel_speed_mps": lr_rv,
        "right_front_dist_m": rf_d,
        "right_front_rel_speed_mps": rf_rv,
        "right_rear_dist_m": rr_d,
        "right_rear_rel_speed_mps": rr_rv,
    }
    return features, ego_state, nearby


def feature_dict_to_vector(
    feature_dict: Dict[str, float],
    feature_columns: Sequence[str] = FEATURE_COLUMNS,
) -> np.ndarray:
    """Convert feature dictionary to float32 vector in exact checkpoint order."""
    return np.asarray([float(feature_dict[col]) for col in feature_columns], dtype=np.float32)


def predict_manoeuvre(
    model: torch.nn.Module,
    ckpt: Dict[str, Any],
    raw_feature_vector: np.ndarray,
) -> Dict[str, Any]:
    """Scale live feature vector with saved scaler and run CPU ANN inference."""
    scaled = apply_checkpoint_scaler(raw_feature_vector, ckpt)
    tensor = torch.from_numpy(scaled.reshape(1, -1))

    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs_tensor = torch.softmax(logits, dim=1)[0]

    probs = probs_tensor.cpu().numpy()
    class_id = int(np.argmax(probs))
    label_map = ckpt["label_map"]
    label_name = str(label_map.get(class_id, label_map.get(str(class_id), f"CLASS_{class_id}")))

    probabilities = {
        str(label_map.get(i, label_map.get(str(i), f"CLASS_{i}"))): round(float(probs[i]), 4)
        for i in range(len(probs))
    }

    return {
        "class_id": class_id,
        "label": label_name,
        "confidence": round(float(probs[class_id]), 4),
        "probabilities": probabilities,
    }
