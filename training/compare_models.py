"""Compare all actually trained DriveMind ANN checkpoints on the held-out test set.

Only real `.pt` checkpoints present in `models/checkpoints/` are shown.

Usage:
    python -m training.compare_models
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from models.model_loader import list_available_checkpoints, load_checkpoint
from utils.config_loader import PROJECT_ROOT
from utils.metrics import compute_classification_metrics


def compare_available_models(
    checkpoint_dir: Path = PROJECT_ROOT / "models" / "checkpoints",
    data_dir: Path = PROJECT_ROOT / "data" / "processed",
) -> List[Dict[str, Any]]:
    """Evaluate and compare every compatible checkpoint found on disk."""
    ckpts = list_available_checkpoints(checkpoint_dir)
    if not ckpts:
        print(f"No trained checkpoints found in {checkpoint_dir}.")
        return []

    with (data_dir / "preprocessing_metadata.json").open("r", encoding="utf-8") as f:
        expected_features = json.load(f)["feature_columns"]

    data = np.load(data_dir / "dataset_arrays.npz")
    X_test = torch.from_numpy(data["X_test"].astype(np.float32))
    y_test = data["y_test"].astype(np.int64)

    rows: List[Dict[str, Any]] = []
    for ckpt_path in ckpts:
        model, ckpt = load_checkpoint(ckpt_path, expected_features=expected_features, device="cpu")
        with torch.no_grad():
            y_pred = torch.argmax(model(X_test), dim=1).numpy()
        label_map = ckpt["label_map"]
        label_names = [label_map[i] for i in range(len(label_map))]
        m = compute_classification_metrics(y_test, y_pred, label_names)
        rows.append({
            "model_name": ckpt.get("model_name", ckpt_path.stem),
            "checkpoint": str(ckpt_path),
            "hidden_sizes": ckpt["architecture_config"]["hidden_sizes"],
            "params": ckpt.get("parameter_count", model.count_parameters()),
            "weighted": ckpt.get("training_config", {}).get("use_class_weights", None),
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "left_recall": m["per_class"]["CHANGE_LANE_LEFT"]["recall"],
            "right_recall": m["per_class"]["CHANGE_LANE_RIGHT"]["recall"],
        })

    print(f"{'Model':<22} {'Hidden':<12} {'Params':>7} {'Wtd':<6} {'Acc':>7} {'MacF1':>7} {'L-Rec':>7} {'R-Rec':>7}")
    print("-" * 82)
    for r in rows:
        print(
            f"{r['model_name']:<22} {str(r['hidden_sizes']):<12} {r['params']:>7,} "
            f"{str(r['weighted']):<6} {r['accuracy']:>7.4f} {r['macro_f1']:>7.4f} "
            f"{r['left_recall']:>7.4f} {r['right_recall']:>7.4f}"
        )
    return rows


if __name__ == "__main__":
    compare_available_models()
