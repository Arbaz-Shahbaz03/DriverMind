"""Data cleaning and unit conversion for raw NGSIM trajectory data.

Key steps:
1. Normalize column names to lowercase snake_case.
2. Parse numeric columns (treating 'NA' as missing).
3. Remove exact/key duplicate observations on (location, vehicle_id, global_time).
4. Filter to valid mainline travel lanes (default: US-101 lanes 1..5).
5. Drop rows missing essential kinematic or positional fields.
6. Convert imperial units (ft, ft/s, ft/s^2) to metric (m, m/s, m/s^2).
7. Sort deterministically by (vehicle_id, global_time).
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


FT_TO_M = 0.3048

REQUIRED_COLUMNS: List[str] = [
    "vehicle_id",
    "frame_id",
    "global_time",
    "local_x",
    "local_y",
    "v_length",
    "v_width",
    "v_vel",
    "v_acc",
    "lane_id",
]

OPTIONAL_NUMERIC_COLUMNS: List[str] = [
    "v_class",
    "preceding",
    "following",
    "space_headway",
    "time_headway",
]


def clean_ngsim_dataframe(
    raw_df: pd.DataFrame,
    valid_lanes: Tuple[int, ...] = (1, 2, 3, 4, 5),
    max_speed_mps: float = 45.0,
    max_abs_acc_mps2: float = 15.0,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean raw NGSIM observations and convert units to metric.

    Returns:
        cleaned_df: Cleaned, sorted DataFrame with metric columns added.
        stats: Honest row counts documenting every filtering step.
    """
    stats: Dict[str, int] = {"raw_rows": int(len(raw_df))}

    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing_required = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_required:
        raise ValueError(f"Missing required NGSIM columns: {missing_required}")

    # Convert required and optional numeric columns cleanly.
    for col in REQUIRED_COLUMNS + [c for c in OPTIONAL_NUMERIC_COLUMNS if c in df.columns]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing essential trajectory fields.
    before_na = len(df)
    df = df.dropna(subset=REQUIRED_COLUMNS)
    stats["dropped_missing_required"] = int(before_na - len(df))

    # Deduplicate observations on (location, vehicle_id, global_time) when available.
    dedup_keys = [c for c in ["location", "vehicle_id", "global_time"] if c in df.columns]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=dedup_keys, keep="first")
    stats["dropped_duplicates"] = int(before_dedup - len(df))

    # Cast integer identifier columns.
    df["vehicle_id"] = df["vehicle_id"].astype(np.int64)
    df["frame_id"] = df["frame_id"].astype(np.int64)
    df["global_time"] = df["global_time"].astype(np.int64)
    df["lane_id"] = df["lane_id"].astype(np.int64)

    # Filter to mainline travel lanes (excludes auxiliary / ramp lanes if specified).
    before_lane = len(df)
    df = df[df["lane_id"].isin(valid_lanes)]
    stats["dropped_non_mainline_lanes"] = int(before_lane - len(df))

    # Convert imperial units to metric (matching MetaDrive's coordinate units).
    df["local_x_m"] = df["local_x"] * FT_TO_M
    df["local_y_m"] = df["local_y"] * FT_TO_M
    df["v_length_m"] = df["v_length"] * FT_TO_M
    df["v_width_m"] = df["v_width"] * FT_TO_M
    df["v_vel_mps"] = df["v_vel"] * FT_TO_M
    df["v_acc_mps2"] = df["v_acc"] * FT_TO_M
    if "space_headway" in df.columns:
        df["space_headway_m"] = df["space_headway"] * FT_TO_M

    # Filter physically implausible kinematics (e.g. negative speed or extreme spikes).
    before_kin = len(df)
    kin_mask = (
        (df["v_vel_mps"] >= 0.0)
        & (df["v_vel_mps"] <= max_speed_mps)
        & (df["v_acc_mps2"].abs() <= max_abs_acc_mps2)
        & (df["v_length_m"] > 0.5)
    )
    df = df[kin_mask]
    stats["dropped_invalid_kinematics"] = int(before_kin - len(df))

    # Sort deterministically by vehicle ID and timestamp.
    df = df.sort_values(["vehicle_id", "global_time"]).reset_index(drop=True)
    stats["cleaned_rows"] = int(len(df))
    stats["unique_vehicles_cleaned"] = int(df["vehicle_id"].nunique())

    return df, stats
