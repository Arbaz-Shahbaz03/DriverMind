# DriveMind ANN / MLP Model Explanation

## 1. Architecture

Implemented in `models/ann_model.py` (`DriveMindMLP`) using PyTorch on CPU:

```text
Input Layer (15 standardized numerical traffic features)
  ↓
Linear(15 → 64) + ReLU + Dropout
  ↓
Linear(64 → 32) + ReLU + Dropout
  ↓
Output Layer: Linear(32 → 3)  (raw class logits)
```

- **Total trainable parameters:** `3,203`
- **Output classes:**
  - `0`: `KEEP_LANE`
  - `1`: `CHANGE_LANE_LEFT`
  - `2`: `CHANGE_LANE_RIGHT`
- **Inference device:** CPU (no GPU/CUDA required)

## 2. Training Configuration

Configured via `config/model.yaml` and `config/training.yaml`:
- **Loss:** `CrossEntropyLoss` (optional softened inverse-frequency class weights)
- **Optimizer:** `Adam` (`lr=0.001`, `weight_decay=0.0001`)
- **Batch size:** `256`
- **Random seed:** `42`
- **Checkpoint selection:** Best validation loss with early stopping (`patience=8`)
- **Data split:** Strict `vehicle_id` grouping (`51,081` train / `10,830` val / `10,208` test rows; zero vehicle overlap)
- **Feature scaling:** Z-score standardization fit **only on the training split**, saved inside every `.pt` checkpoint.

## 3. Trained Checkpoints & Held-Out Test Comparison

All three checkpoints were genuinely trained on CPU using the processed NGSIM US-101 dataset (`~30–39 s` each):

| Checkpoint | Hidden Layers | Params | Class Weights | Train Time | Best Epoch | Test Acc | Test Macro-F1 | Test Weighted-F1 | Left Recall | Right Recall |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ann_v1_weighted` | `[64, 32]` | 3,203 | `power=0.5` | 38.17 s | 2 | 0.9820 | 0.3351 | 0.9768 | 0.0100 | 0.0000 |
| `ann_v2_unweighted` | `[64, 32]` | 3,203 | None | 38.69 s | 4 | **0.9856** | 0.3309 | **0.9785** | 0.0000 | 0.0000 |
| `ann_v3_strong_weights` | `[64, 32]` | 3,203 | `power=0.75` | 30.58 s | 2 | 0.9624 | **0.3879** | 0.9684 | **0.3300** | 0.0000 |

### Key Finding: Why Accuracy Alone Is Misleading
- **`ann_v2_unweighted`** achieves `98.56%` accuracy by predicting `KEEP_LANE` for nearly every observation (`0%` lane-change recall — classic majority-class collapse on a `98.67%` `KEEP_LANE` dataset).
- **`ann_v3_strong_weights`** (dropout `0.25`, class weights `[0.029, 1.203, 1.768]`) achieves the highest **test Macro-F1 (`0.3879`)** and detects **`33.0%`** of held-out left lane changes (`33 / 100`). On the validation set (`val_macro_f1 = 0.4746`), it also detected `33.99%` of left and `21.28%` of right lane changes (`10 / 47`).
- **Known limitation:** Because the 80k US-101 subset contains only `306` total `CHANGE_LANE_RIGHT` samples (`47` in the test split), right-lane-change test recall is `0.00%`. Training on a larger multi-window NGSIM extract is documented as a future improvement.

## 4. Saved Artifacts

- Checkpoints: `models/checkpoints/ann_v1_weighted.pt`, `ann_v2_unweighted.pt`, `ann_v3_strong_weights.pt`
- Each checkpoint stores: `model_state_dict`, `architecture_config`, `feature_columns` (exact order), `scaler` (`mean`/`std`), `label_map`, `training_config`, `training_history`, `val_metrics`, and `test_metrics`.
- Evaluation JSON reports: `outputs/logs/*_report.json`
- Graphs: `outputs/graphs/*_loss.png`, `*_accuracy.png`, `*_confusion_matrix.png`

## 5. Commands

```powershell
.\.venv\Scripts\python.exe -m training.train --model-name ann_v1_weighted
.\.venv\Scripts\python.exe -m training.evaluate --checkpoint models/checkpoints/ann_v3_strong_weights.pt
.\.venv\Scripts\python.exe -m training.compare_models
.\.venv\Scripts\python.exe -m pytest tests/test_model.py -v
```
