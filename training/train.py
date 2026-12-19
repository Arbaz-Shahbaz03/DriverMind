"""Train the DriveMind PyTorch MLP on processed NGSIM trajectory data.

Saves a self-contained checkpoint in `models/checkpoints/<model_name>.pt`
including:
    - Model weights (`model_state_dict`)
    - Architecture configuration
    - Exact feature names and ordering
    - Scaler mean/std (fit strictly on training split)
    - Label mapping
    - Training configuration & history
    - Held-out validation and test evaluation metrics

Also saves training/validation loss & accuracy graphs to `outputs/graphs/`.

Usage:
    python -m training.train
    python -m training.train --model-name ann_v2_unweighted --no-class-weights
    python -m training.train --model-name ann_v3_wider --hidden-sizes 128 64 --epochs 35
"""

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.ann_model import DriveMindMLP
from utils.config_loader import PROJECT_ROOT, load_yaml_config
from utils.metrics import compute_classification_metrics


def set_random_seed(seed: int) -> None:
    """Ensure reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(
    y_train: np.ndarray,
    num_classes: int,
    power: float = 0.5,
) -> torch.Tensor:
    """Compute softened inverse-frequency class weights normalized to mean 1.0."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    raw_weights = (counts.sum() / (num_classes * counts)) ** power
    norm_weights = raw_weights / raw_weights.mean()
    return torch.tensor(norm_weights, dtype=torch.float32)


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Compute mean loss and collect predictions on a DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            batch_n = yb.size(0)
            total_loss += float(loss.item()) * batch_n
            total_samples += batch_n
            preds = torch.argmax(logits, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(yb.cpu().numpy())

    mean_loss = total_loss / max(total_samples, 1)
    return mean_loss, np.concatenate(all_targets), np.concatenate(all_preds)


def save_training_curves(
    history: Dict[str, List[float]],
    model_name: str,
    graphs_dir: Path,
) -> Tuple[Path, Path]:
    """Save training/validation loss and accuracy/macro-F1 curves."""
    graphs_dir.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history["train_loss"]) + 1))

    # Loss curve
    loss_path = graphs_dir / f"{model_name}_loss.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    ax.plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2)
    ax.set_title(f"DriveMind {model_name} — Training & Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CrossEntropy Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(loss_path, dpi=150)
    plt.close(fig)

    # Accuracy & Macro-F1 curve
    acc_path = graphs_dir / f"{model_name}_accuracy.png"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2)
    ax.plot(epochs, history["val_acc"], label="Validation Accuracy", linewidth=2)
    ax.plot(epochs, history["val_macro_f1"], label="Validation Macro-F1", linewidth=2, linestyle="--")
    ax.set_title(f"DriveMind {model_name} — Accuracy & Macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(acc_path, dpi=150)
    plt.close(fig)

    return loss_path, acc_path


def save_confusion_matrix_plot(
    cm: List[List[int]],
    label_names: List[str],
    model_name: str,
    graphs_dir: Path,
) -> Path:
    """Save a readable confusion matrix heatmap for held-out test results."""
    graphs_dir.mkdir(parents=True, exist_ok=True)
    cm_arr = np.asarray(cm, dtype=np.int64)
    cm_path = graphs_dir / f"{model_name}_confusion_matrix.png"

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(label_names)))
    ax.set_yticks(np.arange(len(label_names)))
    ax.set_xticklabels(label_names, rotation=20, ha="right")
    ax.set_yticklabels(label_names)
    ax.set_xlabel("Predicted Manoeuvre")
    ax.set_ylabel("True Manoeuvre")
    ax.set_title(f"DriveMind {model_name} — Test Confusion Matrix")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            val = cm_arr[i, j]
            ax.text(
                j, i, f"{val:,}",
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=10,
            )

    fig.tight_layout()
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    return cm_path


def train_model(
    model_cfg_path: str = "config/model.yaml",
    train_cfg_path: str = "config/training.yaml",
    model_name: Optional[str] = None,
    hidden_sizes: Optional[List[int]] = None,
    dropout: Optional[float] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
    use_class_weights: Optional[bool] = None,
    class_weight_power: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Train, validate, test, and save a DriveMind MLP checkpoint on CPU."""
    m_cfg = load_yaml_config(model_cfg_path).get("model", {})
    t_cfg = load_yaml_config(train_cfg_path).get("training", {})

    run_name = model_name or m_cfg.get("name", "ann_v1")
    h_sizes = hidden_sizes if hidden_sizes is not None else list(m_cfg.get("hidden_sizes", [64, 32]))
    drop = float(dropout if dropout is not None else m_cfg.get("dropout", 0.15))
    num_classes = int(m_cfg.get("num_classes", 3))
    n_epochs = int(epochs if epochs is not None else t_cfg.get("epochs", 40))
    bs = int(batch_size if batch_size is not None else t_cfg.get("batch_size", 256))
    lr = float(learning_rate if learning_rate is not None else t_cfg.get("learning_rate", 0.001))
    wd = float(t_cfg.get("weight_decay", 0.0001))
    patience = int(t_cfg.get("early_stopping_patience", 8))
    rng_seed = int(seed if seed is not None else t_cfg.get("random_seed", 42))
    weighted = bool(use_class_weights if use_class_weights is not None else t_cfg.get("use_class_weights", True))
    cw_power = float(class_weight_power if class_weight_power is not None else t_cfg.get("class_weight_power", 0.5))

    data_dir = PROJECT_ROOT / t_cfg.get("data_dir", "data/processed")
    ckpt_dir = PROJECT_ROOT / m_cfg.get("checkpoint_dir", "models/checkpoints")
    graphs_dir = PROJECT_ROOT / t_cfg.get("output_graphs_dir", "outputs/graphs")
    logs_dir = PROJECT_ROOT / t_cfg.get("output_logs_dir", "outputs/logs")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    set_random_seed(rng_seed)
    device = "cpu"

    meta_path = data_dir / "preprocessing_metadata.json"
    arrays_path = data_dir / "dataset_arrays.npz"
    if not meta_path.exists() or not arrays_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found in {data_dir}. Run `python -m preprocessing.prepare_dataset` first."
        )

    with meta_path.open("r", encoding="utf-8") as f:
        prep_meta = json.load(f)

    feature_columns: List[str] = prep_meta["feature_columns"]
    label_map_str: Dict[str, str] = prep_meta["label_map"]
    label_names = [label_map_str[str(i)] for i in range(num_classes)]

    data = np.load(arrays_path)
    X_train = data["X_train"].astype(np.float32)
    y_train = data["y_train"].astype(np.int64)
    X_val = data["X_val"].astype(np.float32)
    y_val = data["y_val"].astype(np.int64)
    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)
    scaler_mean = data["scaler_mean"].astype(np.float32)
    scaler_std = data["scaler_std"].astype(np.float32)

    input_size = X_train.shape[1]
    if input_size != len(feature_columns):
        raise ValueError(f"Feature count mismatch: X_train has {input_size}, metadata has {len(feature_columns)}.")

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=bs,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=bs * 2,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=bs * 2,
        shuffle=False,
    )

    model = DriveMindMLP(
        input_size=input_size,
        hidden_sizes=h_sizes,
        num_classes=num_classes,
        dropout=drop,
    ).to(device)

    class_weights: Optional[torch.Tensor] = None
    if weighted:
        class_weights = compute_class_weights(y_train, num_classes=num_classes, power=cw_power).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    print(
        f"Training {run_name} on {device} | arch={input_size}->{h_sizes}->{num_classes} "
        f"({model.count_parameters():,} params) | weighted={weighted} | epochs={n_epochs} | bs={bs} | lr={lr}"
    )
    if class_weights is not None:
        print(f"Class weights (power={cw_power}): {[round(float(w), 3) for w in class_weights]}")

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0
    start_time = time.perf_counter()

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_n = yb.size(0)
            running_loss += float(loss.item()) * batch_n
            preds = torch.argmax(logits, dim=1)
            correct += int((preds == yb).sum().item())
            total += batch_n

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_loss, val_true, val_pred = _evaluate_loader(model, val_loader, criterion, device)
        val_metrics = compute_classification_metrics(val_true, val_pred, label_names)

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_macro_f1"].append(val_metrics["macro_f1"])

        print(
            f"Epoch {epoch:02d}/{n_epochs:02d} | "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} | "
            f"train_acc={train_acc:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    elapsed_s = round(time.perf_counter() - start_time, 2)
    model.load_state_dict(best_state)

    # Final evaluation on held-out val and test sets using the best validation checkpoint.
    val_loss_best, val_true, val_pred = _evaluate_loader(model, val_loader, criterion, device)
    test_loss_best, test_true, test_pred = _evaluate_loader(model, test_loader, criterion, device)
    val_final_metrics = compute_classification_metrics(val_true, val_pred, label_names)
    test_final_metrics = compute_classification_metrics(test_true, test_pred, label_names)

    loss_path, acc_path = save_training_curves(history, run_name, graphs_dir)
    cm_path = save_confusion_matrix_plot(test_final_metrics["confusion_matrix"], label_names, run_name, graphs_dir)

    training_config = {
        "epochs_configured": n_epochs,
        "epochs_ran": len(history["train_loss"]),
        "best_epoch": best_epoch,
        "batch_size": bs,
        "learning_rate": lr,
        "weight_decay": wd,
        "early_stopping_patience": patience,
        "random_seed": rng_seed,
        "use_class_weights": weighted,
        "class_weight_power": cw_power if weighted else None,
        "class_weights": [round(float(w), 6) for w in class_weights] if class_weights is not None else None,
        "training_time_seconds": elapsed_s,
    }

    ckpt_path = ckpt_dir / f"{run_name}.pt"
    checkpoint = {
        "model_name": run_name,
        "model_state_dict": best_state,
        "architecture_config": model.get_architecture_config(),
        "parameter_count": model.count_parameters(),
        "feature_columns": feature_columns,
        "scaler": {
            "type": "standard_zscore",
            "fit_on": "train_split_only",
            "mean": [float(v) for v in scaler_mean],
            "std": [float(v) for v in scaler_std],
        },
        "label_map": {int(k): v for k, v in label_map_str.items()},
        "training_config": training_config,
        "training_history": history,
        "val_metrics": {"loss": round(val_loss_best, 5), **val_final_metrics},
        "test_metrics": {"loss": round(test_loss_best, 5), **test_final_metrics},
    }
    torch.save(checkpoint, ckpt_path)

    report = {
        "model_name": run_name,
        "checkpoint_path": str(ckpt_path),
        "architecture_config": model.get_architecture_config(),
        "parameter_count": model.count_parameters(),
        "training_config": training_config,
        "val_metrics": checkpoint["val_metrics"],
        "test_metrics": checkpoint["test_metrics"],
        "graphs": {
            "loss_curve": str(loss_path),
            "accuracy_curve": str(acc_path),
            "confusion_matrix": str(cm_path),
        },
    }
    report_path = logs_dir / f"{run_name}_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved checkpoint: {ckpt_path} ({elapsed_s:.2f}s)")
    print(
        f"Test results ({run_name}): acc={test_final_metrics['accuracy']:.4f}, "
        f"macro_f1={test_final_metrics['macro_f1']:.4f}, "
        f"weighted_f1={test_final_metrics['weighted_f1']:.4f}"
    )
    print(f"Saved report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DriveMind PyTorch MLP on NGSIM data.")
    parser.add_argument("--model-config", default="config/model.yaml")
    parser.add_argument("--train-config", default="config/training.yaml")
    parser.add_argument("--model-name", default=None, help="Checkpoint name without .pt extension.")
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=None, help="Hidden layer widths.")
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--no-class-weights", action="store_true", help="Train unweighted CrossEntropyLoss baseline.")
    parser.add_argument("--class-weight-power", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    use_cw: Optional[bool] = False if args.no_class_weights else None
    train_model(
        model_cfg_path=args.model_config,
        train_cfg_path=args.train_config,
        model_name=args.model_name,
        hidden_sizes=args.hidden_sizes,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        use_class_weights=use_cw,
        class_weight_power=args.class_weight_power,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
