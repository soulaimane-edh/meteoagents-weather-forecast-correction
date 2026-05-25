from __future__ import annotations

import torch
from torch import nn


class WeatherMLP(nn.Module):
    """Small PyTorch MLP used to predict temperature residual correction."""

    def __init__(self, input_dim: int, hidden_dims: list[int] | None = None, dropout: float = 0.1):
        super().__init__()
        hidden_dims = hidden_dims or [64, 32]
        layers: list[nn.Module] = []
        previous_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)
