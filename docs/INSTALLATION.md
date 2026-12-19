# DriveMind Installation Guide (Phase 1)

## Hardware & OS Environment (Inspected)

| Item | Observed Value |
|---|---|
| Operating System | Windows 11 (`10.0.26300-SP0`, AMD64) |
| CPU | Intel (10 physical cores / 12 logical processors) |
| Total RAM | 7.53 GB (tight available RAM during setup: ~0.10 GB free) |
| GPU / CUDA | No NVIDIA GPU / `nvidia-smi` not found (`torch.cuda.is_available() == False`) |
| Existing Python | Python 3.13.7 (64-bit) at `C:\Users\User\AppData\Local\Programs\Python\Python313\python.exe` |
| Other tools | `git`, `winget`, `wsl` present (`conda` and `uv` not found) |

## MetaDrive Compatibility Requirement

Checked against PyPI (`https://pypi.org/pypi/metadrive-simulator/json`):

- Latest release: `metadrive-simulator 0.4.3`
- **`requires_python`: `>=3.6, <3.12`**
- All `0.3.x` and `0.4.x` releases explicitly require Python `<3.12`.
- Attempting to install `metadrive-simulator` under **Python 3.13.7** causes `pip` to fall back to `0.2.6.0`, which pins `gym==0.19.0` and fails to build (`error in gym setup command: 'extras_require' must be a dictionary...`).

**Recommended Python version:** **Python 3.11 (64-bit)** (or Python 3.10).

## Setup Steps (Windows PowerShell)

1. Install Python 3.11 (if not already installed):

   ```powershell
   winget install --id Python.Python.3.11 -e
   ```

2. Remove the old Python 3.13 `.venv` (if present) and recreate it with Python 3.11:

   ```powershell
   Remove-Item -Recurse -Force .venv
   py -3.11 -m venv .venv
   ```

3. Activate the virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. Install Phase 1 dependencies:

   ```powershell
   python -m pip install PyYAML pytest metadrive-simulator
   ```

5. Download MetaDrive 3D assets (one-time step):

   ```powershell
   python -m metadrive.pull_asset
   ```

6. Run the Phase 1 MetaDrive verification (headless):

   ```powershell
   python -m simulator.main --steps 20
   ```

7. Run with the 3D rendering window:

   ```powershell
   python -m simulator.main --render --steps 100
   ```

8. Run automated Phase 1 simulator tests:

   ```powershell
   pytest tests/test_simulator.py -v
   ```

## Verified Environment Result (Phase 1)

- Virtual environment Python: **3.11.9**
- `metadrive-simulator`: **0.4.3** (`Assets version: 0.4.3`)
- `panda3d`: **1.10.13** (`Known Pipes: wglGraphicsPipe`)
- `PyYAML`: **6.0.4**
- `pytest`: **9.2.0**
- Headless simulation check: `python -m simulator.main --steps 20` exited with code 0 (ego moved from `(5.0, 3.5)` at `0.00 km/h` to `(6.671, 3.5)` at `6.20 km/h`, observation shape `(259,)`, closed cleanly).
- Automated tests: `pytest tests/test_simulator.py -v` → **2 passed in 7.09s**.
