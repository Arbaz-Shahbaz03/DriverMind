"""Static and slow-obstacle detection for DriveMind's safety system."""

from typing import Any, Dict, List, Optional


class ObstacleHandler:
    """Detects immediate obstacles ahead in the ego lane or adjacent lanes."""

    def __init__(
        self,
        obstacle_stop_dist_m: float = 14.0,
        obstacle_evade_dist_m: float = 24.0,
    ) -> None:
        self.obstacle_stop_dist_m = float(obstacle_stop_dist_m)
        self.obstacle_evade_dist_m = float(obstacle_evade_dist_m)

    def detect_ahead_obstacle(
        self,
        nearby_objects: List[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """Return the closest static obstacle or stopped vehicle ahead in ego's lane."""
        candidates = [
            obj for obj in nearby_objects
            if obj.get("lane_offset") == 0
            and obj.get("long_offset_m", 0.0) > 0.0
            and (obj.get("is_obstacle", False) or float(obj.get("speed_mps", 0.0)) < 1.0)
            and float(obj.get("gap_m", 100.0)) <= self.obstacle_evade_dist_m
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda o: float(o["gap_m"]))
