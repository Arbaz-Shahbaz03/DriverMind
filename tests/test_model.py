"""Phase 3 automated tests for DriveMind PyTorch MLP, checkpointing, and loading."""

import numpy as np
import pytest
import torch

from models.ann_model import DriveMindMLP
from models.model_loader import apply_checkpoint_scaler, load_checkpoint, verify_feature_compatibility


def test_mlp_input_output_dimensions():
    model = DriveMindMLP(input_size=15, hidden_sizes=[64, 32], num_classes=3, dropout=0.15)
    x = torch.randn(8, 15)
    logits = model(x)
    assert logits.shape == (8, 3)
    assert model.count_parameters() == (15 * 64 + 64) + (64 * 32 + 32) + (32 * 3 + 3)


def test_checkpoint_save_load_and_feature_verification(tmp_path):
    model = DriveMindMLP(input_size=4, hidden_sizes=[8], num_classes=3, dropout=0.0)
    features = ["f1", "f2", "f3", "f4"]
    ckpt_path = tmp_path / "test_model.pt"

    ckpt = {
        "model_name": "test_model",
        "model_state_dict": model.state_dict(),
        "architecture_config": model.get_architecture_config(),
        "feature_columns": features,
        "scaler": {
            "type": "standard_zscore",
            "mean": [1.0, 2.0, 3.0, 4.0],
            "std": [0.5, 1.0, 2.0, 4.0],
        },
        "label_map": {0: "KEEP_LANE", 1: "CHANGE_LANE_LEFT", 2: "CHANGE_LANE_RIGHT"},
    }
    torch.save(ckpt, ckpt_path)

    loaded, loaded_meta = load_checkpoint(ckpt_path, expected_features=features, device="cpu")
    x = torch.randn(5, 4)
    model.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))

    scaled = apply_checkpoint_scaler(np.array([[1.5, 2.0, 5.0, 8.0]], dtype=np.float32), loaded_meta)
    assert np.allclose(scaled, np.array([[1.0, 0.0, 1.0, 1.0]], dtype=np.float32))

    # Mismatched feature order must raise ValueError.
    with pytest.raises(ValueError):
        verify_feature_compatibility(loaded_meta["feature_columns"], ["f2", "f1", "f3", "f4"])
