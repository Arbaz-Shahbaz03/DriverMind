"""Low-level MetaDrive vehicle controller translating target lane & speed into [steering, throttle]."""

import math
from typing import Any, Dict, List


def _wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


class VehicleController:
    """Computes MetaDrive [steering, throttle_brake] actions from high-level decisions."""

    def __init__(self, control_config: Dict[str, Any]) -> None:
        self.kp_heading = float(control_config.get("kp_heading", 1.4))
        self.kp_lateral = float(control_config.get("kp_lateral", 0.35))
        self.kp_speed = float(control_config.get("kp_speed", 0.25))
        self.max_speed_mps = float(control_config.get("max_speed_mps", 18.0))

    def compute_action(
        self,
        env: Any,
        target_lane_idx: int,
        target_speed_mps: float,
        emergency_brake: bool = False,
    ) -> List[float]:
        """Compute MetaDrive action `[steering, throttle_brake]` in [-1, 1]^2."""
        ego = env.agent
        ref_lanes = []
        if hasattr(ego, "navigation") and ego.navigation is not None:
            ref_lanes = list(getattr(ego.navigation, "current_ref_lanes", []) or [])

        steering = 0.0
        if ref_lanes:
            idx = max(0, min(int(target_lane_idx), len(ref_lanes) - 1))
            target_lane = ref_lanes[idx]
            long_s, lat_d = target_lane.local_coordinates(ego.position)
            lane_heading = float(target_lane.heading_theta_at(long_s))
            ego_heading = float(ego.heading_theta)
            heading_err = _wrap_angle(lane_heading - ego_heading)
            # In MetaDrive `local_coordinates`, positive `lat_d` means ego is to the RIGHT
            # of the target lane centerline, so positive steering turns LEFT onto centerline.
            raw_steer = self.kp_heading * heading_err + self.kp_lateral * float(lat_d)
            steering = max(-1.0, min(1.0, raw_steer))

        if emergency_brake:
            return [steering, -1.0]

        capped_target = min(float(target_speed_mps), self.max_speed_mps)
        speed_err = capped_target - float(ego.speed)
        raw_throttle = self.kp_speed * speed_err
        throttle = max(-1.0, min(1.0, raw_throttle))
        return [float(steering), float(throttle)]
