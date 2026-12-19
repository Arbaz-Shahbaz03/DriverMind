# DriveMind — Execution Guide (Windows PowerShell)

All commands assume you are in `d:\DriveMind` with the Python 3.11 virtual environment created in `.venv`.

## 1. Activate Virtual Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

## 2. Dataset Inspection & Preparation (Phase 2)

```powershell
python -m preprocessing.inspect_dataset --input data/raw/ngsim_us101_80k.csv
python -m preprocessing.prepare_dataset --input data/raw/ngsim_us101_80k.csv
```

## 3. ANN Training, Evaluation & Comparison (Phase 3)

```powershell
python -m training.train --model-name ann_v1_weighted
python -m training.train --model-name ann_v2_unweighted --no-class-weights --epochs 20
python -m training.train --model-name ann_v3_strong_weights --class-weight-power 0.75 --dropout 0.25 --epochs 20

python -m training.evaluate --checkpoint models/checkpoints/ann_v3_strong_weights.pt
python -m training.compare_models
```

## 4. Domain-Shift Check (Phase 4)

```powershell
python -m simulator.domain_shift_check --steps 120 --traffic-density 0.2
```

## 5. Run Full Autonomous 3D Simulation & Dashboard (Phases 5–8)

```powershell
# 3D MetaDrive window + Live Tkinter Dashboard (with checkpoint switching)
python -m simulator.main --render --dashboard --steps 150

# Controlled demonstration scenarios (with saved JSON logs & PNG telemetry plots):
python -m simulator.main --render --dashboard --scenario normal --steps 120 --save-log
python -m simulator.main --render --dashboard --scenario slow_leader --steps 150 --save-log
python -m simulator.main --render --dashboard --scenario unsafe_lane_change --steps 120 --save-log
python -m simulator.main --render --dashboard --scenario obstacle --steps 120 --save-log
```

## 6. Run All Automated Tests

```powershell
python -m pytest -v
```
