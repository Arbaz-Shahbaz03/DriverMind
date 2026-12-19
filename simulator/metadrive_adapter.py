"""Adapter isolating MetaDrive 0.4.3 runtime API calls for DriveMind.

Verified coordinate convention on MetaDrive 0.4.3:
    - Heading (+x): (1.0, 0.0) on straight spawn segment.
    - Ref lane index 0 is leftmost (y = +7.0 m on 3-lane road).
    - Ref lane index increases to the right (lane 1: y = +3.5 m, lane 2: y = 0.0 m).
    - `ego.speed` is already in m/s.
    - `ego.LENGTH` / `ego.WIDTH` are in meters (4.515 m / 1.852 m for DefaultVehicle).
"""

import math
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_LANE_WIDTH_M = 3.5


def get_ego_state(
    env: Any,
    prev_speed_mps: Optional[float] = None,
    dt_seconds: float = 0.1,
) -> Dict[str, Any]:
    """Extract normalized ego vehicle state from a live MetaDriveEnv."""
    ego = env.agent
    pos_x, pos_y = float(ego.position[0]), float(ego.position[1])
    hx, hy = float(ego.heading[0]), float(ego.heading[1])
    h_norm = math.hypot(hx, hy)
    if h_norm > 1e-6:
        hx, hy = hx / h_norm, hy / h_norm
    else:
        hx, hy = 1.0, 0.0

    speed_mps = float(ego.speed)
    if prev_speed_mps is not None and dt_seconds > 1e-6:
        acc_mps2 = (speed_mps - prev_speed_mps) / dt_seconds
    else:
        acc_mps2 = 0.0

    ref_lanes = []
    if hasattr(ego, "navigation") and ego.navigation is not None:
        ref_lanes = list(getattr(ego.navigation, "current_ref_lanes", []) or [])
    num_lanes = len(ref_lanes) if ref_lanes else 3

    lane_idx_0 = 1
    if hasattr(ego, "lane_index") and ego.lane_index is not None and len(ego.lane_index) >= 3:
        raw_idx = ego.lane_index[2]
        if isinstance(raw_idx, (int, float)):
            lane_idx_0 = int(raw_idx)

    # Guard against transient off-lane indices.
    lane_idx_0 = max(0, min(lane_idx_0, num_lanes - 1))

    lane_width_m = DEFAULT_LANE_WIDTH_M
    if ref_lanes and hasattr(ref_lanes[lane_idx_0], "width"):
        lane_width_m = float(ref_lanes[lane_idx_0].width)

    route_progress = 0.0
    if hasattr(ego, "navigation") and ego.navigation is not None:
        route_progress = float(getattr(ego.navigation, "route_completion", 0.0))

    return {
        "position": (pos_x, pos_y),
        "heading": (hx, hy),
        "speed_mps": speed_mps,
        "speed_kmh": float(getattr(ego, "speed_km_h", speed_mps * 3.6)),
        "acc_mps2": float(acc_mps2),
        "length_m": float(getattr(ego, "LENGTH", 4.515)),
        "width_m": float(getattr(ego, "WIDTH", 1.852)),
        "lane_idx_0": lane_idx_0,
        "ngsim_lane_id": lane_idx_0 + 1,  # 1-based left-to-right matching NGSIM
        "num_lanes": num_lanes,
        "lane_width_m": lane_width_m,
        "left_lane_exists": lane_idx_0 > 0,
        "right_lane_exists": lane_idx_0 < (num_lanes - 1),
        "route_progress": route_progress,
        "crash_vehicle": bool(getattr(ego, "crash_vehicle", False)),
        "crash_object": bool(getattr(ego, "crash_object", False)),
        "crash_sidewalk": bool(getattr(ego, "crash_sidewalk", False)),
        "out_of_road": bool(getattr(ego, "out_of_road", False)),
    }


def _relative_lane_offset(lat_right_m: float, lane_width_m: float) -> Optional[int]:
    """Map signed lateral offset (positive = right) into {-1, 0, +1} adjacent lanes."""
    half = 0.5 * lane_width_m
    if abs(lat_right_m) <= half:
        return 0
    if -1.5 * lane_width_m <= lat_right_m < -half:
        return -1  # left-adjacent lane
    if half < lat_right_m <= 1.5 * lane_width_m:
        return 1   # right-adjacent lane
    return None


def get_nearby_objects(
    env: Any,
    ego_state: Dict[str, Any],
    max_dist_m: float = 100.0,
) -> List[Dict[str, Any]]:
    """Return nearby vehicles/obstacles projected into the ego-centric frame.

    Uses `ego_forward = (hx, hy)` and `ego_right = (hy, -hx)` so left/right
    remains correct on both straight roads and curved turns.
    """
    ego = env.agent
    ex, ey = ego_state["position"]
    hx, hy = ego_state["heading"]
    # Right-hand perpendicular vector for 2D heading (hx, hy): (hy, -hx).
    rx, ry = hy, -hx
    ego_len = ego_state["length_m"]
    lane_w = ego_state["lane_width_m"]

    nearby: List[Dict[str, Any]] = []
    if not hasattr(env, "engine") or env.engine is None:
        return nearby

    objects = env.engine.get_objects()
    for obj_id, obj in objects.items():
        if obj is ego:
            continue
        if not hasattr(obj, "position"):
            continue

        ox, oy = float(obj.position[0]), float(obj.position[1])
        dx, dy = ox - ex, oy - ey

        # Project into ego forward (longitudinal) and ego right (lateral) axes.
        long_offset_m = dx * hx + dy * hy
        lat_right_m = dx * rx + dy * ry

        if abs(long_offset_m) > max_dist_m + 10.0:
            continue

        lane_offset = _relative_lane_offset(lat_right_m, lane_w)
        other_len = float(getattr(obj, "LENGTH", 4.5))
        other_speed = float(getattr(obj, "speed", 0.0))
        gap_m = max(0.0, abs(long_offset_m) - 0.5 * (ego_len + other_len))

        cls_name = type(obj).__name__
        is_vehicle = "Vehicle" in cls_name

        nearby.append({
            "id": str(obj_id),
            "type": cls_name,
            "is_vehicle": is_vehicle,
            "is_obstacle": not is_vehicle,
            "long_offset_m": long_offset_m,
            "lat_right_m": lat_right_m,
            "lane_offset": lane_offset,
            "gap_m": min(max_dist_m, gap_m),
            "speed_mps": other_speed,
            "length_m": other_len,
        })

    return nearby
