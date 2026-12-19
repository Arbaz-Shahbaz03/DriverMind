# DriveMind Dataset Documentation (NGSIM)

## 1. Official Source

- **Dataset:** Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data
- **Source:** U.S. Department of Transportation / BTS (`https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj`)
- **API Endpoint Used:** `https://data.transportation.gov/resource/8ect-6jqj.csv`
- **Local Raw File:** `data/raw/ngsim_us101_80k.csv` (`13.827 MB`)
- **Site:** `us-101` (multi-lane highway)
- **Time Span:** `73.4 s` (`1118847000000` to `1118847073400` ms, 10 Hz / 735 frames)
- **Rows / Vehicles:** `80,382` raw rows, `261` unique vehicles

> **Note:** The raw dataset contains 25 columns. Six arterial-intersection columns (`o_zone`, `d_zone`, `int_id`, `section_id`, `direction`, `movement`) are 100% `NA` for the US-101 highway segment and are not used.

## 2. Verified Lane Convention & Units

Inspected directly on `data/raw/ngsim_us101_80k.csv` (saved in `outputs/logs/dataset_inspection.json`):

| `lane_id` | Row Count | Mean `local_x` (ft) | Min `local_x` (ft) | Max `local_x` (ft) | Meaning |
|---:|---:|---:|---:|---:|---|
| 1 | 17,326 | 7.14 | 2.24 | 12.66 | Leftmost (median) mainline lane |
| 2 | 17,171 | 18.83 | 12.23 | 24.14 | Mainline lane 2 |
| 3 | 15,225 | 29.82 | 23.12 | 35.34 | Mainline lane 3 |
| 4 | 13,683 | 41.16 | 34.16 | 46.37 | Mainline lane 4 |
| 5 | 15,036 | 52.75 | 44.56 | 60.90 | Rightmost mainline lane |
| 6–8 | 1,941 | 63.11–68.02 | 57.32 | 73.47 | Auxiliary / ramp lanes (excluded) |

**Units converted to metric** (matching MetaDrive):
- Position / length / width / headway: `ft × 0.3048 → m`
- Speed (`v_vel`): `ft/s × 0.3048 → m/s`
- Acceleration (`v_acc`): `ft/s² × 0.3048 → m/s²`

**Direction mapping verified from `local_x`:**
- Decreasing `lane_id` (`-1`) → decreasing `local_x` → **`CHANGE_LANE_LEFT` (`1`)**
- Increasing `lane_id` (`+1`) → increasing `local_x` → **`CHANGE_LANE_RIGHT` (`2`)**
- Unchanged `lane_id` (`0`) → **`KEEP_LANE` (`0`)**

## 3. Shared Prediction-Time Feature Schema (15 Features)

All 15 features use **only observations at the current timestamp `global_time`**. Zero future information is included.

| # | Feature Name | Formula / Source | Unit | Prediction-Time? |
|---:|---|---|---|---|
| 1 | `ego_speed_mps` | `v_vel * 0.3048` | m/s | Yes |
| 2 | `ego_acc_mps2` | `v_acc * 0.3048` | m/s² | Yes |
| 3 | `lane_id` | `lane_id` (1 = left, 5 = right) | index | Yes |
| 4 | `left_lane_exists` | `1.0` if `lane_id > 1`, else `0.0` | binary | Yes |
| 5 | `right_lane_exists` | `1.0` if `lane_id < 5`, else `0.0` | binary | Yes |
| 6 | `lead_dist_m` | Bumper-to-bumper gap to same-lane leader (cap `100.0`) | m | Yes |
| 7 | `lead_rel_speed_mps` | `lead_speed - ego_speed` | m/s | Yes |
| 8 | `left_front_dist_m` | Gap to nearest ahead in `lane_id - 1` (cap `100.0`) | m | Yes |
| 9 | `left_front_rel_speed_mps` | `left_front_speed - ego_speed` | m/s | Yes |
| 10 | `left_rear_dist_m` | Gap to nearest behind in `lane_id - 1` (cap `100.0`) | m | Yes |
| 11 | `left_rear_rel_speed_mps` | `ego_speed - left_rear_speed` | m/s | Yes |
| 12 | `right_front_dist_m` | Gap to nearest ahead in `lane_id + 1` (cap `100.0`) | m | Yes |
| 13 | `right_front_rel_speed_mps` | `right_front_speed - ego_speed` | m/s | Yes |
| 14 | `right_rear_dist_m` | Gap to nearest behind in `lane_id + 1` (cap `100.0`) | m | Yes |
| 15 | `right_rear_rel_speed_mps` | `ego_speed - right_rear_speed` | m/s | Yes |

## 4. Cleaning & Label Generation Results

- **Raw rows:** `80,382` (`261` vehicles)
- **Dropped missing required fields:** `0`
- **Dropped duplicate `(location, vehicle_id, global_time)` rows:** `0` (deduplication enforced for all raw files; earlier API sampling showed duplicates can occur elsewhere in NGSIM)
- **Dropped non-mainline lanes (6–8):** `1,941`
- **Dropped invalid kinematics:** `0`
- **Cleaned rows:** `78,441` (`258` vehicles)
- **Label lookahead:** `horizon_frames = 20` (`2.0 s`), `confirm_frames = 5` (`0.5 s` stable lane required)
- **Discarded end-of-trajectory rows:** `6,100`
- **Discarded unstable-future rows (jitter):** `222`
- **Discarded time-gap / multi-lane-jump rows:** `0` / `0`
- **Valid labelled rows:** **`72,119`**

### Overall Class Distribution

| Class ID | Label | Count | Percent |
|---:|---|---:|---:|
| 0 | `KEEP_LANE` | 71,156 | 98.665% |
| 1 | `CHANGE_LANE_LEFT` | 657 | 0.911% |
| 2 | `CHANGE_LANE_RIGHT` | 306 | 0.424% |

*(Severe class imbalance is expected on real highway trajectories and will be handled in Phase 3 using weighted CrossEntropyLoss and evaluated with precision, recall, F1-score, and confusion matrices—not accuracy alone.)*

## 5. Leakage-Free Vehicle-Level Split

Split strictly by **`vehicle_id`** (seed `42`, ratios `70% / 15% / 15%`), verified with assertions confirming **zero `vehicle_id` overlap**. Standard z-score scaling (`mean`, `std`) is fit **only on the training split**.

| Split | Vehicles | Rows | `KEEP_LANE` | `CHANGE_LANE_LEFT` | `CHANGE_LANE_RIGHT` |
|---|---:|---:|---:|---:|---:|
| Train | 176 | 51,081 | 50,515 (98.892%) | 354 (0.693%) | 212 (0.415%) |
| Val | 38 | 10,830 | 10,580 (97.692%) | 203 (1.874%) | 47 (0.434%) |
| Test | 37 | 10,208 | 10,061 (98.560%) | 100 (0.980%) | 47 (0.460%) |
