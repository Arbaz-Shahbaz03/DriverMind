# DriveMind — System Architecture

## 1. End-to-End Pipeline

```text
+-------------------------------------------------------------------+
| OFFLINE PIPELINE (NGSIM US-101 -> PyTorch ANN)                    |
|                                                                   |
|  data/raw/ngsim_us101_80k.csv                                     |
|    -> preprocessing/clean_data.py (dedup, metric conversion)      |
|    -> preprocessing/feature_engineering.py (15 features @ time t) |
|    -> preprocessing/generate_labels.py (horizon=2.0s, confirm=5)  |
|    -> preprocessing/prepare_dataset.py (vehicle-level split)      |
|    -> training/train.py -> models/checkpoints/*.pt                |
+-------------------------------------------------------------------+
                                  |
                                  v  (shared 15-feature schema + scaler)
+-------------------------------------------------------------------+
| ONLINE SIMULATION LOOP (MetaDrive 0.4.3 + Safety + Dashboard)     |
|                                                                   |
|  MetaDriveEnv -> simulator/metadrive_adapter.py                   |
|    -> simulator/observation_extractor.py (15 features + scaler)   |
|    -> DriveMindMLP (CPU forward pass -> 3-class probabilities)    |
|    -> decision_system/driving_policy.py (lane change / overtake)  |
|    -> decision_system/safety_controller.py (strict priority)      |
|    -> simulator/vehicle_controller.py ([steering, throttle])      |
|    -> dashboard/dashboard.py + utils/logging_utils.py             |
+-------------------------------------------------------------------+
```

## 2. Module Responsibilities

| Package | Purpose |
|---|---|
| `preprocessing/` | Download/inspect NGSIM CSV, clean/convert units, extract 15 leak-free features, generate 3-class labels, split by `vehicle_id`. |
| `models/` | `DriveMindMLP` PyTorch architecture (`15 -> 64 -> 32 -> 3`) and `model_loader.py` (schema verification & checkpoint loading). |
| `training/` | CPU training loop with validation checkpointing/early stopping, held-out evaluation, confusion matrices, and multi-model comparison. |
| `simulator/` | MetaDrive environment wrapper, ego/nearby adapter, live 15-feature extractor, scenario traffic spawner, continuous controller, main runner. |
| `decision_system/` | `DrivingPolicy`, `LaneChangeHandler`, `ObstacleHandler`, and `SafetyController`. |
| `dashboard/` | Runtime telemetry builder, lightweight Tkinter dark-navy dashboard with checkpoint switching, and post-run Matplotlib plots. |
| `utils/` | YAML config loader, classification metrics, and structured episode logger. |
