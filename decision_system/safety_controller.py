"""Rule-based safety controller with strict priority over ANN predictions.

Decision priority:
    1. Emergency braking (critical front gap or Time-To-Collision).
    2. Immediate obstacle response (brake or evade if clear lane exists).
    3. Unsafe lane-change prevention (reject occupied or nonexistent target lane).
    4. ANN / policy manoeuvre decision.
    5. Normal lane following fallback.
"""

from typing import Any, Dict, List, Optional

from decision_system.lane_change_handler import LaneChangeHandler
from decision_system.obstacle_handler import ObstacleHandler


class SafetyController:
    """Evaluates proposed manoeuvres against safety invariants and logs overrides."""

    def __init__(
        self,
        safety_config: Dict[str, Any],
        lane_change_handler: Optional[LaneChangeHandler] = None,
        obstacle_handler: Optional[ObstacleHandler] = None,
    ) -> None:
        self.emergency_brake_dist_m = float(safety_config.get("emergency_brake_dist_m", 12.0))
        self.caution_dist_m = float(safety_config.get("caution_dist_m", 22.0))
        self.min_ttc_seconds = float(safety_config.get("min_ttc_seconds", 2.0))

        self.lc_handler = lane_change_handler or LaneChangeHandler(
            min_front_gap_m=float(safety_config.get("unsafe_lane_front_gap_m", 16.0)),
            min_rear_gap_m=float(safety_config.get("unsafe_lane_rear_gap_m", 14.0)),
        )
        self.obstacle_handler = obstacle_handler or ObstacleHandler(
            obstacle_stop_dist_m=float(safety_config.get("obstacle_stop_dist_m", 14.0)),
            obstacle_evade_dist_m=float(safety_config.get("obstacle_evade_dist_m", 24.0)),
        )

    def _compute_ttc(self, gap_m: float, lead_rel_speed_mps: float) -> float:
        """Return Time-To-Collision in seconds when closing on leader, else inf."""
        closing_speed = -float(lead_rel_speed_mps)
        if closing_speed <= 0.2:
            return float("inf")
        return max(0.0, float(gap_m) / closing_speed)

    def evaluate(
        self,
        ann_prediction: Dict[str, Any],
        policy_decision: Dict[str, Any],
        feature_dict: Dict[str, float],
        ego_state: Dict[str, Any],
        nearby_objects: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Return final safe decision, distinguishing ANN output from safety overrides."""
        curr_lane = int(ego_state["lane_idx_0"])
        num_lanes = int(ego_state["num_lanes"])
        ego_speed = float(ego_state["speed_mps"])

        lead_dist = float(feature_dict.get("lead_dist_m", 100.0))
        lead_rel_v = float(feature_dict.get("lead_rel_speed_mps", 0.0))
        ttc = self._compute_ttc(lead_dist, lead_rel_v)

        ann_label = str(ann_prediction.get("label", "KEEP_LANE"))
        ann_conf = float(ann_prediction.get("confidence", 0.0))
        proposed_manoeuvre = str(policy_decision.get("manoeuvre", "KEEP_LANE"))
        proposed_lane = int(policy_decision.get("target_lane_idx", curr_lane))
        proposed_speed = float(policy_decision.get("target_speed_mps", 14.0))

        # Priority 1: Emergency braking for critical front distance or low TTC.
        if (lead_dist < self.emergency_brake_dist_m and ego_speed > 1.0) or (
            ttc < self.min_ttc_seconds and lead_dist < self.caution_dist_m and ego_speed > 2.0
        ):
            reason = f"Emergency brake: lead_dist={lead_dist:.1f}m, TTC={ttc:.2f}s"
            return {
                "ann_prediction": ann_label,
                "ann_confidence": ann_conf,
                "safety_decision": "EMERGENCY_BRAKE",
                "override": True,
                "override_reason": reason,
                "final_manoeuvre": "KEEP_LANE",
                "target_lane_idx": curr_lane,
                "target_speed_mps": 0.0,
                "emergency_brake": True,
                "obstacle_detected": False,
            }

        # Priority 2: Immediate obstacle response in ego lane.
        obstacle = self.obstacle_handler.detect_ahead_obstacle(nearby_objects)
        if obstacle is not None:
            obs_gap = float(obstacle["gap_m"])
            if obs_gap <= self.obstacle_handler.obstacle_stop_dist_m:
                return {
                    "ann_prediction": ann_label,
                    "ann_confidence": ann_conf,
                    "safety_decision": "OBSTACLE_EMERGENCY_BRAKE",
                    "override": True,
                    "override_reason": f"Obstacle ({obstacle['type']}) at {obs_gap:.1f}m",
                    "final_manoeuvre": "KEEP_LANE",
                    "target_lane_idx": curr_lane,
                    "target_speed_mps": 0.0,
                    "emergency_brake": True,
                    "obstacle_detected": True,
                }
            # Try evading to a clear adjacent lane if available.
            for direction, delta in (("LEFT", -1), ("RIGHT", 1)):
                safe, _ = self.lc_handler.is_lane_safe(direction, feature_dict)
                evade_lane = curr_lane + delta
                if safe and 0 <= evade_lane < num_lanes:
                    return {
                        "ann_prediction": ann_label,
                        "ann_confidence": ann_conf,
                        "safety_decision": f"OBSTACLE_EVADE_{direction}",
                        "override": True,
                        "override_reason": f"Obstacle ({obstacle['type']}) ahead at {obs_gap:.1f}m; evading {direction}",
                        "final_manoeuvre": f"CHANGE_LANE_{direction}",
                        "target_lane_idx": evade_lane,
                        "target_speed_mps": min(proposed_speed, 10.0),
                        "emergency_brake": False,
                        "obstacle_detected": True,
                    }
            # No safe adjacent lane: slow down/brake safely in lane.
            return {
                "ann_prediction": ann_label,
                "ann_confidence": ann_conf,
                "safety_decision": "OBSTACLE_SLOW_DOWN",
                "override": True,
                "override_reason": f"Obstacle ahead at {obs_gap:.1f}m; adjacent lanes blocked",
                "final_manoeuvre": "KEEP_LANE",
                "target_lane_idx": curr_lane,
                "target_speed_mps": 0.0,
                "emergency_brake": True,
                "obstacle_detected": True,
            }

        # Priority 3: Reject unsafe lane change (whether from ANN or policy).
        requested_dir = None
        if ann_label == "CHANGE_LANE_LEFT" or proposed_manoeuvre == "CHANGE_LANE_LEFT":
            requested_dir = "LEFT"
        elif ann_label == "CHANGE_LANE_RIGHT" or proposed_manoeuvre == "CHANGE_LANE_RIGHT":
            requested_dir = "RIGHT"

        if requested_dir is not None:
            safe, msg = self.lc_handler.is_lane_safe(requested_dir, feature_dict)
            if not safe:
                safe_speed = min(proposed_speed, 8.0) if lead_dist < self.caution_dist_m else proposed_speed
                return {
                    "ann_prediction": ann_label,
                    "ann_confidence": ann_conf,
                    "safety_decision": "REJECT_UNSAFE_LANE_CHANGE",
                    "override": True,
                    "override_reason": msg,
                    "final_manoeuvre": "KEEP_LANE",
                    "target_lane_idx": curr_lane,
                    "target_speed_mps": safe_speed,
                    "emergency_brake": False,
                    "obstacle_detected": False,
                }

        # Caution speed reduction when approaching a leader inside caution zone.
        if lead_dist < self.caution_dist_m and lead_rel_v < 0.0:
            caution_speed = max(2.0, min(proposed_speed, ego_speed + lead_rel_v))
            return {
                "ann_prediction": ann_label,
                "ann_confidence": ann_conf,
                "safety_decision": "CAUTION_FOLLOW",
                "override": proposed_speed > caution_speed + 0.5,
                "override_reason": f"Caution headway ({lead_dist:.1f}m)",
                "final_manoeuvre": proposed_manoeuvre,
                "target_lane_idx": proposed_lane,
                "target_speed_mps": caution_speed,
                "emergency_brake": False,
                "obstacle_detected": False,
            }

        # Priority 4 & 5: Approve ANN / policy manoeuvre.
        return {
            "ann_prediction": ann_label,
            "ann_confidence": ann_conf,
            "safety_decision": "APPROVED",
            "override": False,
            "override_reason": "",
            "final_manoeuvre": proposed_manoeuvre,
            "target_lane_idx": proposed_lane,
            "target_speed_mps": proposed_speed,
            "emergency_brake": False,
            "obstacle_detected": False,
        }
