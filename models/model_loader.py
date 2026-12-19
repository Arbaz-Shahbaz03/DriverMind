"""Checkpoint discovery, compatibility verification, and loading utilities."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from models.ann_model import DriveMindMLP
from utils.config_loader import PROJECT_ROOT


DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"


def list_available_checkpoints(
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
) -> List[Path]:
    """Return sorted list of real `.pt` checkpoint files on disk."""
    path = Path(checkpoint_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        return []
    return sorted(p for p in path.glob("*.pt") if p.is_file())


def verify_feature_compatibility(
    checkpoint_features: Sequence[str],
    expected_features: Sequence[str],
) -> None:
    """Raise ValueError if checkpoint feature schema/order does not match."""
    ckpt_list = list(checkpoint_features)
    exp_list = list(expected_features)
    if ckpt_list != exp_list:
        raise ValueError(
            "Model checkpoint feature schema mismatch!\n"
            f"  Checkpoint features ({len(ckpt_list)}): {ckpt_list}\n"
            f"  Expected features   ({len(exp_list)}): {exp_list}"
        )


def load_checkpoint(
    checkpoint_path: Path | str,
    expected_features: Optional[Sequence[str]] = None,
    device: str = "cpu",
) -> Tuple[DriveMindMLP, Dict[str, Any]]:
    """Independently load a saved DriveMind MLP checkpoint and its metadata.

    Validates feature compatibility when `expected_features` is provided.
    Returns `(model_in_eval_mode, checkpoint_metadata_dict)`.
    """
    path = Path(checkpoint_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    ckpt: Dict[str, Any] = torch.load(path, map_location=device, weights_only=False)

    required_keys = ["model_state_dict", "architecture_config", "feature_columns", "scaler", "label_map"]
    missing = [k for k in required_keys if k not in ckpt]
    if missing:
        raise ValueError(f"Checkpoint {path} is missing required metadata keys: {missing}")

    if expected_features is not None:
        verify_feature_compatibility(ckpt["feature_columns"], expected_features)

    arch = ckpt["architecture_config"]
    model = DriveMindMLP(
        input_size=int(arch["input_size"]),
        hidden_sizes=arch["hidden_sizes"],
        num_classes=int(arch["num_classes"]),
        dropout=float(arch.get("dropout", 0.0)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def apply_checkpoint_scaler(raw_features: np.ndarray, ckpt: Dict[str, Any]) -> np.ndarray:
    """Apply the exact z-score scaler stored inside a model checkpoint."""
    scaler = ckpt["scaler"]
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    x = np.asarray(raw_features, dtype=np.float32)
    return ((x - mean) / std).astype(np.float32)
