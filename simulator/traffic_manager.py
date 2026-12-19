"""Controlled demonstration scenario setup for DriveMind."""

from typing import Any, List

from metadrive.component.vehicle.vehicle_type import DefaultVehicle


SUPPORTED_SCENARIOS = ("normal", "slow_leader", "unsafe_lane_change", "obstacle")


def configure_scenario_traffic(env: Any, scenario: str) -> List[Any]:
    """Spawn scenario-specific vehicles/obstacles after env.reset().

    Returns list of spawned objects that need velocity maintenance (e.g. slow leader).
    """
    spawned: List[Any] = []
    ego = env.agent
    if not hasattr(ego, "navigation") or ego.navigation is None:
        return spawned
    lanes = list(getattr(ego.navigation, "current_ref_lanes", []) or [])
    if len(lanes) < 2:
        return spawned

    if scenario == "slow_leader":
        # Slow vehicle ahead in ego's lane (lane 1) with clear left lane (lane 0) for overtaking.
        car = env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_lane_index": lanes[1].index, "spawn_longitude": 42.0},
        )
        car.set_velocity([4.0, 0.0])
        spawned.append(car)

    elif scenario == "unsafe_lane_change":
        # Slower leader ahead + blocking vehicle in left lane (lane 0) so safety rejects left overtake.
        lead = env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_lane_index": lanes[1].index, "spawn_longitude": 40.0},
        )
        lead.set_velocity([4.0, 0.0])
        blocker = env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_lane_index": lanes[0].index, "spawn_longitude": 18.0},
        )
        blocker.set_velocity([10.0, 0.0])
        spawned.extend([lead, blocker])

    elif scenario == "obstacle":
        # Stopped obstacle ahead in ego's lane with adjacent lanes occupied,
        # forcing emergency braking rather than lane-change evasion.
        stopped = env.engine.spawn_object(
            DefaultVehicle,
            vehicle_config={"spawn_lane_index": lanes[1].index, "spawn_longitude": 36.0},
        )
        stopped.set_velocity([0.0, 0.0])
        for adj_idx in (0, 2):
            if adj_idx < len(lanes):
                adj = env.engine.spawn_object(
                    DefaultVehicle,
                    vehicle_config={"spawn_lane_index": lanes[adj_idx].index, "spawn_longitude": 22.0},
                )
                adj.set_velocity([0.0, 0.0])

    return spawned
