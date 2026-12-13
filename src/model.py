"""The LSTM forecaster.

A small recurrent network reads a window of past load values and calendar
features and emits the next ``horizon`` load values directly (direct
multi-step forecasting, as opposed to recursive one-step forecasting).
"""

from __future__ import annotations

import torch
from torch import nn


class LoadLSTM(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 24,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window, features) -> last hidden state -> (batch, horizon)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])
