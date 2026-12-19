"""Generate three-class driving manoeuvre labels from NGSIM trajectories.

Verified NGSIM US-101 lane convention:
    - Lane 1 is the leftmost (median) travel lane (`local_x` smallest).
    - Lane ID increases toward the right (`local_x` increases by ~12 ft / lane).
    - Therefore:
        * lane_id decreases by 1 -> CHANGE_LANE_LEFT  (class 1)
        * lane_id increases by 1 -> CHANGE_LANE_RIGHT (class 2)
        * lane_id unchanged      -> KEEP_LANE         (class 0)

Future observations are used ONLY here to derive the supervised learning target
at time `t`. They are NEVER placed into the input feature columns.
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd


LABEL_KEEP_LANE = 0
LABEL_CHANGE_LANE_LEFT = 1
LABEL_CHANGE_LANE_RIGHT = 2

LABEL_MAP: Dict[int, str] = {
    LABEL_KEEP_LANE: "KEEP_LANE",
    LABEL_CHANGE_LANE_LEFT: "CHANGE_LANE_LEFT",
    LABEL_CHANGE_LANE_RIGHT: "CHANGE_LANE_RIGHT",
}


def generate_manoeuvre_labels(
    df: pd.DataFrame,
    horizon_frames: int = 20,
    confirm_frames: int = 5,
    expected_dt_ms: int = 100,
    max_dt_tolerance_ms: int = 25,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Assign KEEP_LANE / CHANGE_LANE_LEFT / CHANGE_LANE_RIGHT labels.

    A lane change is labelled only when:
    1. The full future window of `horizon_frames + confirm_frames - 1` rows exists
       for the same `vehicle_id` with consistent frame spacing (~100 ms / 10 Hz).
    2. The future lane over the `confirm_frames` confirmation window is constant
       (filters out single-frame lane-ID jitter).
    3. The lane transition is exactly one adjacent lane (`|delta_lane| == 1`).
       Multi-lane jumps or unstable transitions are discarded and counted.
    """
    sorted_df = df.sort_values(["vehicle_id", "global_time"]).reset_index(drop=True)
    n = len(sorted_df)
    window = horizon_frames + confirm_frames - 1

    labels = np.full(n, -1, dtype=np.int64)
    discarded_end_of_traj = 0
    discarded_time_gap = 0
    discarded_unstable_future = 0
    discarded_multilane_jump = 0

    expected_span_ms = window * expected_dt_ms
    max_span_ms = expected_span_ms + window * max_dt_tolerance_ms

    veh_ids = sorted_df["vehicle_id"].to_numpy(dtype=np.int64)
    times = sorted_df["global_time"].to_numpy(dtype=np.int64)
    lanes = sorted_df["lane_id_raw"].to_numpy(dtype=np.int64)

    change_points = np.flatnonzero(np.diff(veh_ids)) + 1
    starts = np.concatenate(([0], change_points))
    ends = np.concatenate((change_points, [n]))

    for s, e in zip(starts, ends):
        length = e - s
        if length <= window:
            discarded_end_of_traj += length
            continue

        t_arr = times[s:e]
        l_arr = lanes[s:e]

        valid_count = length - window
        discarded_end_of_traj += window

        for i in range(valid_count):
            span_ms = int(t_arr[i + window] - t_arr[i])
            if span_ms > max_span_ms or span_ms <= 0:
                discarded_time_gap += 1
                continue

            current_lane = int(l_arr[i])
            confirm_slice = l_arr[i + horizon_frames : i + horizon_frames + confirm_frames]
            first_future_lane = int(confirm_slice[0])

            # Require a stable lane ID across the confirmation window to suppress jitter.
            if not np.all(confirm_slice == first_future_lane):
                discarded_unstable_future += 1
                continue

            delta = first_future_lane - current_lane
            if delta == 0:
                labels[s + i] = LABEL_KEEP_LANE
            elif delta == -1:
                labels[s + i] = LABEL_CHANGE_LANE_LEFT
            elif delta == 1:
                labels[s + i] = LABEL_CHANGE_LANE_RIGHT
            else:
                discarded_multilane_jump += 1

    labelled_df = sorted_df.copy()
    labelled_df["label"] = labels
    valid_df = labelled_df[labelled_df["label"] >= 0].reset_index(drop=True)

    counts = {
        "total_input_rows": int(n),
        "valid_labelled_rows": int(len(valid_df)),
        "keep_lane_count": int((valid_df["label"] == LABEL_KEEP_LANE).sum()),
        "change_lane_left_count": int((valid_df["label"] == LABEL_CHANGE_LANE_LEFT).sum()),
        "change_lane_right_count": int((valid_df["label"] == LABEL_CHANGE_LANE_RIGHT).sum()),
        "discarded_end_of_trajectory": int(discarded_end_of_traj),
        "discarded_time_gap": int(discarded_time_gap),
        "discarded_unstable_future": int(discarded_unstable_future),
        "discarded_multilane_jump": int(discarded_multilane_jump),
    }
    return valid_df, counts
