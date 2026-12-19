"""Independently load and evaluate a trained DriveMind ANN checkpoint.

Usage:
    python -m training.evaluate
    python -m training.evaluate --checkpoint models/checkpoints/ann_v1_weighted.pt
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from models.model_loader import list_available_checkpoints, load_checkpoint
from training.train import save_confusion_matrix_plot
from utils.config_loader import PROJECT_ROOT
from utils.metrics import compute_classification_metrics


def evaluate_checkpoint(
    checkpoint_path: Path | str,
    data_dir: Path = PROJECT_ROOT / "data" / "processed",
    graphs_dir: Path = PROJECT_ROOT / "outputs" / "graphs",
) -> Dict[str, Any]:
    """Load checkpoint, verify feature schema compatibility, and score held-out test split."""
    meta_path = data_dir / "preprocessing_metadata.json"
    arrays_path = data_dir / "dataset_arrays.npz"
    with meta_path.open("r", encoding="utf-8") as f:
        prep_meta = json.load(f)

    expected_features: List[str] = prep_meta["feature_columns"]
    model, ckpt = load_checkpoint(checkpoint_path, expected_features=expected_features, device="cpu")

    data = np.load(arrays_path)
    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)

    with torch.no_grad():
        logits = model(torch.from_numpy(X_test))
        y_pred = torch.argmax(logits, dim=1).numpy()

    label_map = ckpt["label_map"]
    label_names = [label_map[i] for i in range(len(label_map))]
    metrics = compute_classification_metrics(y_test, y_pred, label_names)

    model_name = ckpt.get("model_name", Path(checkpoint_path).stem)
    cm_path = save_confusion_matrix_plot(metrics["confusion_matrix"], label_names, model_name, graphs_dir)

    print(f"=== Evaluation: {model_name} ===")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Accuracy: {metrics['accuracy']:.4f} | Macro-F1: {metrics['macro_f1']:.4f} | Weighted-F1: {metrics['weighted_f1']:.4f}")
    print("Per-class metrics:")
    for cls_name, stats in metrics["per_class"].items():
        print(
            f"  {cls_name:<20} P={stats['precision']:.4f}  R={stats['recall']:.4f}  "
            f"F1={stats['f1_score']:.4f}  support={stats['support']:,}"
        )
    print(f"Confusion matrix:\n{np.asarray(metrics['confusion_matrix'])}")
    print(f"Saved confusion matrix plot: {cm_path}")
    return {"model_name": model_name, "metrics": metrics, "confusion_matrix_plot": str(cm_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained DriveMind ANN checkpoint.")
    parser.add_argument("--checkpoint", default=None, help="Path to .pt checkpoint (defaults to first available).")
    args = parser.parse_args()

    if args.checkpoint is None:
        ckpts = list_available_checkpoints()
        if not ckpts:
            raise FileNotFoundError("No checkpoints found in models/checkpoints/. Run `python -m training.train` first.")
        ckpt_path = ckpts[0]
    else:
        ckpt_path = Path(args.checkpoint)

    evaluate_checkpoint(ckpt_path)


if __name__ == "__main__":
    main()
