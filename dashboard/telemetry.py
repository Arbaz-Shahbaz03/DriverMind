"""Runtime telemetry snapshot builder for DriveMind dashboard and logging."""

from typing import Any, Dict, List


def build_telemetry_record(
    step: int,
    model_name: str,
    ego_state: Dict[str, Any],
    feature_dict: Dict[str, float],
    nearby_objects: List[Dict[str, Any]],
    ann_prediction: Dict[str, Any],
    safety_decision: Dict[str, Any],
    action: List[float],
) -> Dict[str, Any]:
    """Assemble a verified runtime telemetry dictionary from live simulation state."""
    collision = bool(
        ego_state.get("crash_vehicle")
        or ego_state.get("crash_object")
        or ego_state.get("crash_sidewalk")
        or ego_state.get("out_of_road")
    )

    return {
        "step": int(step),
        # Vehicle
        "speed_mps": round(float(ego_state["speed_mps"]), 2),
        "speed_kmh": round(float(ego_state["speed_kmh"]), 2),
        "lane_id": int(ego_state["ngsim_lane_id"]),
        "position_x": round(float(ego_state["position"][0]), 2),
        "position_y": round(float(ego_state["position"][1]), 2),
        "route_progress": round(float(ego_state.get("route_progress", 0.0)) * 100.0, 1),
        # ANN
        "model_name": str(model_name),
        "ann_prediction": str(ann_prediction["label"]),
        "ann_confidence": round(float(ann_prediction["confidence"]) * 100.0, 1),
        "ann_probabilities": ann_prediction["probabilities"],
        "input_status": f"OK ({len(feature_dict)} features)",
        # Traffic
        "lead_dist_m": round(float(feature_dict["lead_dist_m"]), 1),
        "lead_rel_speed_mps": round(float(feature_dict["lead_rel_speed_mps"]), 2),
        "left_lane_available": bool(feature_dict["left_lane_exists"] > 0.5),
        "right_lane_available": bool(feature_dict["right_lane_exists"] > 0.5),
        "nearby_count": len(nearby_objects),
        # Safety & Action
        "obstacle_detected": bool(safety_decision["obstacle_detected"]),
        "emergency_brake": bool(safety_decision["emergency_brake"]),
        "override": bool(safety_decision["override"]),
        "override_reason": str(safety_decision["override_reason"]),
        "safety_decision": str(safety_decision["safety_decision"]),
        "final_manoeuvre": str(safety_decision["final_manoeuvre"]),
        "collision": collision,
        "steering": round(float(action[0]), 3),
        "throttle": round(float(action[1]), 3),
    }
