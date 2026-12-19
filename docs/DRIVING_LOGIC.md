# DriveMind — Driving Logic & Safety Rules

## 1. Separation of Prediction and Control

The PyTorch ANN predicts **only** a high-level discrete manoeuvre:
- `0`: `KEEP_LANE`
- `1`: `CHANGE_LANE_LEFT`
- `2`: `CHANGE_LANE_RIGHT`

It **never** outputs raw steering or throttle values.

## 2. Decision Priority (`decision_system/safety_controller.py`)

Every simulation step is evaluated in strict priority order:

1. **Emergency Braking:** Triggered if `lead_dist_m < 12.0 m` (while moving) or `TTC < 2.0 s` within `22.0 m` caution zone. Commands full braking (`throttle = -1.0`).
2. **Immediate Obstacle Response (`ObstacleHandler`):** Detects static obstacles or stopped vehicles (`speed < 1.0 m/s`) ahead in the ego lane:
   - Within `14.0 m`: emergency brake.
   - Within `24.0 m`: evade to a clear adjacent lane if safe; otherwise brake in lane.
3. **Unsafe Lane-Change Prevention (`LaneChangeHandler`):** Rejects `CHANGE_LANE_LEFT` or `CHANGE_LANE_RIGHT` if the target lane does not exist, front gap `< 16.0–18.0 m`, or rear gap `< 14.0–15.0 m` (+ closing-speed buffer). Falls back to `KEEP_LANE`.
4. **ANN / Policy Decision (`DrivingPolicy`):**
   - Honours safe ANN lane-change predictions.
   - Initiates **traffic-aware overtaking** (`NORMAL -> PASSING`) when a slower leader is within `28.0 m` and an adjacent lane has safe front/rear gaps; returns to the origin lane once rear clearance `>= 18.0 m`.
5. **Normal Lane Following:** Adapts speed smoothly behind traffic and tracks lane centerline + road heading (`kp_heading * heading_err + kp_lateral * lat_d`).

All overrides are logged with `ann_prediction`, `ann_confidence`, `safety_decision`, `override_reason`, and `final_manoeuvre`.
