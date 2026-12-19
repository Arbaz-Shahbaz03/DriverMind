"""High-level autonomous driving policy coordinating ANN predictions and overtaking."""

from typing import Any, Dict, Optional

from decision_system.lane_change_handler import LaneChangeHandler


class DrivingPolicy:
    """Translates ANN manoeuvre predictions + traffic context into target lane & speed."""

    def __init__(
        self,
        control_config: Dict[str, Any],
        lane_change_handler: Optional[LaneChangeHandler] = None,
    ) -> None:
        self.target_speed_mps = float(control_config.get("target_speed_mps", 14.0))
        self.overtake_trigger_dist_m = float(control_config.get("overtake_trigger_dist_m", 28.0))
        self.overtake_min_speed_adv = float(control_config.get("overtake_min_speed_advantage_mps", 1.5))
        self.overtake_return_rear_gap_m = float(control_config.get("overtake_return_rear_gap_m", 18.0))

        self.lc_handler = lane_change_handler or LaneChangeHandler(
            min_front_gap_m=float(control_config.get("lane_change_min_front_gap_m", 18.0)),
            min_rear_gap_m=float(control_config.get("lane_change_min_rear_gap_m", 15.0)),
            cooldown_steps=int(control_config.get("lane_change_cooldown_steps", 15)),
        )

        self.overtaking_state = "NORMAL"  # NORMAL | PASSING
        self.origin_lane_idx: Optional[int] = None

    def reset(self, current_lane_idx: int) -> None:
        """Reset policy and lane-change state for a new episode."""
        self.lc_handler.reset(current_lane_idx)
        self.overtaking_state = "NORMAL"
        self.origin_lane_idx = int(current_lane_idx)

    def _desired_speed(self, feature_dict: Dict[str, float]) -> float:
        """Adjust target speed smoothly when following a slower vehicle."""
        lead_dist = float(feature_dict.get("lead_dist_m", 100.0))
        lead_rel_v = float(feature_dict.get("lead_rel_speed_mps", 0.0))
        ego_v = float(feature_dict.get("ego_speed_mps", 0.0))
        lead_speed = max(0.0, ego_v + lead_rel_v)

        if lead_dist < 20.0:
            return min(self.target_speed_mps, lead_speed * 0.9)
        if lead_dist < 35.0 and lead_rel_v < 0.0:
            return min(self.target_speed_mps, max(lead_speed, self.target_speed_mps * 0.7))
        return self.target_speed_mps

    def select_manoeuvre(
        self,
        ann_prediction: Dict[str, Any],
        feature_dict: Dict[str, float],
        ego_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Select safe high-level manoeuvre, target lane, and target speed."""
        curr_lane = int(ego_state["lane_idx_0"])
        num_lanes = int(ego_state["num_lanes"])
        self.lc_handler.update(curr_lane)

        target_lane = (
            int(self.lc_handler.target_lane_idx)
            if self.lc_handler.target_lane_idx is not None
            else curr_lane
        )
        desired_speed = self._desired_speed(feature_dict)
        ann_label = str(ann_prediction.get("label", "KEEP_LANE"))

        # 1. If a lane change is already in progress, finish it smoothly.
        if self.lc_handler.in_progress:
            direction = "CHANGE_LANE_LEFT" if target_lane < curr_lane else "CHANGE_LANE_RIGHT"
            return {
                "manoeuvre": direction,
                "target_lane_idx": target_lane,
                "target_speed_mps": self.target_speed_mps,
                "overtaking_state": self.overtaking_state,
                "reason": f"Completing active lane change -> lane {target_lane}",
            }

        # 2. If currently in PASSING state, return to origin lane once clear of passed vehicle.
        if self.overtaking_state == "PASSING" and self.origin_lane_idx is not None:
            if curr_lane != self.origin_lane_idx and self.lc_handler.cooldown_remaining == 0:
                return_dir = "RIGHT" if self.origin_lane_idx > curr_lane else "LEFT"
                rear_key = "right_rear_dist_m" if return_dir == "RIGHT" else "left_rear_dist_m"
                rear_clear = float(feature_dict.get(rear_key, 0.0)) >= self.overtake_return_rear_gap_m
                if rear_clear:
                    ok, new_lane, msg = self.lc_handler.request_lane_change(
                        return_dir, curr_lane, num_lanes, feature_dict
                    )
                    if ok:
                        self.overtaking_state = "NORMAL"
                        return {
                            "manoeuvre": f"CHANGE_LANE_{return_dir}",
                            "target_lane_idx": new_lane,
                            "target_speed_mps": desired_speed,
                            "overtaking_state": self.overtaking_state,
                            "reason": f"Overtake complete; returning to lane {new_lane}",
                        }

        # 3. Honour ANN lane-change prediction if safe.
        if ann_label == "CHANGE_LANE_LEFT":
            ok, new_lane, msg = self.lc_handler.request_lane_change("LEFT", curr_lane, num_lanes, feature_dict)
            if ok:
                return {
                    "manoeuvre": "CHANGE_LANE_LEFT",
                    "target_lane_idx": new_lane,
                    "target_speed_mps": desired_speed,
                    "overtaking_state": self.overtaking_state,
                    "reason": f"ANN requested left lane change ({msg})",
                }
            return {
                "manoeuvre": "KEEP_LANE",
                "target_lane_idx": curr_lane,
                "target_speed_mps": desired_speed,
                "overtaking_state": self.overtaking_state,
                "reason": f"ANN requested LEFT blocked: {msg}",
            }

        if ann_label == "CHANGE_LANE_RIGHT":
            ok, new_lane, msg = self.lc_handler.request_lane_change("RIGHT", curr_lane, num_lanes, feature_dict)
            if ok:
                return {
                    "manoeuvre": "CHANGE_LANE_RIGHT",
                    "target_lane_idx": new_lane,
                    "target_speed_mps": desired_speed,
                    "overtaking_state": self.overtaking_state,
                    "reason": f"ANN requested right lane change ({msg})",
                }
            return {
                "manoeuvre": "KEEP_LANE",
                "target_lane_idx": curr_lane,
                "target_speed_mps": desired_speed,
                "overtaking_state": self.overtaking_state,
                "reason": f"ANN requested RIGHT blocked: {msg}",
            }

        # 4. Traffic-aware overtaking check when slower vehicle is ahead.
        lead_dist = float(feature_dict.get("lead_dist_m", 100.0))
        lead_rel_v = float(feature_dict.get("lead_rel_speed_mps", 0.0))
        ego_v = float(feature_dict.get("ego_speed_mps", 0.0))
        lead_v = ego_v + lead_rel_v
        slower_ahead = (
            lead_dist < self.overtake_trigger_dist_m
            and (self.target_speed_mps - lead_v) >= self.overtake_min_speed_adv
        )

        if self.overtaking_state == "NORMAL" and slower_ahead:
            # Prefer passing on the left, fall back to right if left unavailable/occupied.
            for direction in ("LEFT", "RIGHT"):
                ok, new_lane, msg = self.lc_handler.request_lane_change(
                    direction, curr_lane, num_lanes, feature_dict
                )
                if ok:
                    self.origin_lane_idx = curr_lane
                    self.overtaking_state = "PASSING"
                    return {
                        "manoeuvre": f"CHANGE_LANE_{direction}",
                        "target_lane_idx": new_lane,
                        "target_speed_mps": self.target_speed_mps,
                        "overtaking_state": self.overtaking_state,
                        "reason": f"Overtaking slower leader ({lead_dist:.1f}m) via {direction}",
                    }

        # 5. Default: maintain current lane with traffic-aware speed.
        return {
            "manoeuvre": "KEEP_LANE",
            "target_lane_idx": curr_lane,
            "target_speed_mps": desired_speed,
            "overtaking_state": self.overtaking_state,
            "reason": "Following current lane",
        }
