"""Lane-change feasibility checking and state tracking for DriveMind."""

from typing import Any, Dict, Optional, Tuple


class LaneChangeHandler:
    """Validates adjacent-lane safety and tracks active lane-change progress."""

    def __init__(
        self,
        min_front_gap_m: float = 18.0,
        min_rear_gap_m: float = 15.0,
        cooldown_steps: int = 15,
    ) -> None:
        self.min_front_gap_m = float(min_front_gap_m)
        self.min_rear_gap_m = float(min_rear_gap_m)
        self.cooldown_steps = int(cooldown_steps)

        self.target_lane_idx: Optional[int] = None
        self.in_progress: bool = False
        self.cooldown_remaining: int = 0

    def reset(self, current_lane_idx: int) -> None:
        """Reset lane-change state at the start of an episode."""
        self.target_lane_idx = int(current_lane_idx)
        self.in_progress = False
        self.cooldown_remaining = 0

    def is_lane_safe(
        self,
        direction: str,
        feature_dict: Dict[str, float],
    ) -> Tuple[bool, str]:
        """Check whether an adjacent lane ('LEFT' or 'RIGHT') exists and has safe gaps."""
        if direction == "LEFT":
            if feature_dict.get("left_lane_exists", 0.0) < 0.5:
                return False, "No left adjacent lane"
            front_gap = float(feature_dict.get("left_front_dist_m", 0.0))
            rear_gap = float(feature_dict.get("left_rear_dist_m", 0.0))
            rear_rel = float(feature_dict.get("left_rear_rel_speed_mps", 0.0))
        elif direction == "RIGHT":
            if feature_dict.get("right_lane_exists", 0.0) < 0.5:
                return False, "No right adjacent lane"
            front_gap = float(feature_dict.get("right_front_dist_m", 0.0))
            rear_gap = float(feature_dict.get("right_rear_dist_m", 0.0))
            rear_rel = float(feature_dict.get("right_rear_rel_speed_mps", 0.0))
        else:
            return False, f"Unknown lane-change direction: {direction}"

        if front_gap < self.min_front_gap_m:
            return False, f"{direction.title()} front gap too small ({front_gap:.1f}m < {self.min_front_gap_m:.1f}m)"

        # Require extra rear buffer if a rear vehicle in the target lane is closing fast.
        effective_rear_req = self.min_rear_gap_m + max(0.0, -rear_rel) * 1.5
        if rear_gap < effective_rear_req:
            return False, f"{direction.title()} rear gap unsafe ({rear_gap:.1f}m < {effective_rear_req:.1f}m)"

        return True, f"{direction.title()} lane clear"

    def update(self, current_lane_idx: int) -> None:
        """Advance completion/cooldown state based on ego's current lane index."""
        if self.target_lane_idx is None:
            self.target_lane_idx = int(current_lane_idx)

        if self.in_progress and int(current_lane_idx) == self.target_lane_idx:
            self.in_progress = False
            self.cooldown_remaining = self.cooldown_steps
        elif self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

    def request_lane_change(
        self,
        direction: str,
        current_lane_idx: int,
        num_lanes: int,
        feature_dict: Dict[str, float],
    ) -> Tuple[bool, int, str]:
        """Attempt to initiate a left or right lane change if safe and ready."""
        if self.in_progress:
            return False, int(self.target_lane_idx), "Lane change already in progress"
        if self.cooldown_remaining > 0:
            return False, int(current_lane_idx), f"Cooldown active ({self.cooldown_remaining} steps)"

        safe, reason = self.is_lane_safe(direction, feature_dict)
        if not safe:
            return False, int(current_lane_idx), reason

        delta = -1 if direction == "LEFT" else 1
        new_lane = max(0, min(num_lanes - 1, int(current_lane_idx) + delta))
        if new_lane == int(current_lane_idx):
            return False, int(current_lane_idx), f"Already at boundary lane {current_lane_idx}"

        self.target_lane_idx = new_lane
        self.in_progress = True
        return True, new_lane, f"Initiating {direction} lane change to lane {new_lane}"
