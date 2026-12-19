"""Lightweight PyTorch MLP (ANN) for DriveMind manoeuvre prediction.

Architecture:
    Input (num_features)
      -> Linear(input_size, hidden_1) -> ReLU -> [Dropout]
      -> Linear(hidden_1, hidden_2)   -> ReLU -> [Dropout]
      -> ...
      -> Linear(hidden_k, num_classes)  (raw class logits)
"""

from typing import List, Sequence

import torch
import torch.nn as nn


class DriveMindMLP(nn.Module):
    """Fully connected Multilayer Perceptron outputting 3 manoeuvre logits."""

    def __init__(
        self,
        input_size: int = 15,
        hidden_sizes: Sequence[int] = (64, 32),
        num_classes: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if input_size <= 0:
            raise ValueError(f"input_size must be positive, got {input_size}")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if not hidden_sizes:
            raise ValueError("hidden_sizes must contain at least one hidden layer.")

        self.input_size = int(input_size)
        self.hidden_sizes: List[int] = [int(h) for h in hidden_sizes]
        self.num_classes = int(num_classes)
        self.dropout_rate = float(dropout)

        layers: List[nn.Module] = []
        prev_dim = self.input_size
        for h_dim in self.hidden_sizes:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            if self.dropout_rate > 0.0:
                layers.append(nn.Dropout(self.dropout_rate))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, self.num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw unnormalized logits of shape (batch_size, num_classes)."""
        return self.network(x)

    def get_architecture_config(self) -> dict:
        """Return serializable architecture metadata for checkpointing."""
        return {
            "architecture": "MLP",
            "input_size": self.input_size,
            "hidden_sizes": list(self.hidden_sizes),
            "num_classes": self.num_classes,
            "dropout": self.dropout_rate,
        }

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
