# DriveMind — Team Contribution Structure

DriveMind is structured into three clear, modular ownership areas suitable for a three-member university team:

| Role | Owned Modules | Responsibilities |
|---|---|---|
| **Member 1 — Simulation & Environment** | `simulator/environment.py`, `simulator/metadrive_adapter.py`, `simulator/traffic_manager.py`, `tests/test_simulator.py`, `docs/INSTALLATION.md` | MetaDrive 0.4.3 setup, Python 3.11 compatibility, 3D road/traffic/obstacle scenarios, vehicle spawning, hardware optimization for 8 GB RAM. |
| **Member 2 — Dataset & Machine Learning** | `preprocessing/*`, `models/*`, `training/*`, `utils/metrics.py`, `tests/test_preprocessing.py`, `tests/test_model.py`, `docs/DATASET.md`, `docs/MODEL_EXPLANATION.md` | NGSIM US-101 inspection, cleaning & metric conversion, 15-feature engineering, 3-class label generation, zero-leakage vehicle splitting, PyTorch MLP training, evaluation & model comparison. |
| **Member 3 — Integration & Application** | `simulator/observation_extractor.py`, `simulator/vehicle_controller.py`, `simulator/main.py`, `decision_system/*`, `dashboard/*`, `tests/test_control.py`, `tests/test_safety.py`, `tests/test_integration.py`, `docs/DRIVING_LOGIC.md`, `docs/SYSTEM_ARCHITECTURE.md` | Live NGSIM-to-MetaDrive feature mapping, domain-shift measurement, continuous steering/throttle control, overtaking policy, rule-based safety overrides, live Tkinter dashboard & checkpoint switching. |

> *Note: Team member names are intentionally left blank to be filled in by the three students before submission.*
