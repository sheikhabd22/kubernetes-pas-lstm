"""
PyTorch implementation of the Multivariate LSTM model for CostAware-PAS.

Architecture from Paper (Section III.D and Table II):
- Inputs: 4 signals (CPU, Memory, Network I/O, Request Queue Depth)
- Sliding input window: W = 20 time steps (5 minutes)
- LSTM Layer 1: 64 hidden units
- Dropout: 0.2
- LSTM Layer 2: 32 hidden units
- Dense Output Layer: Maps final hidden state to H x 4 forecast (H = 4 time steps, 16 values)
"""

import torch
import torch.nn as nn


class MultivariateCostAwareLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 4,
        seq_len: int = 20,
        horizon: int = 4,
        hidden1: int = 64,
        hidden2: int = 32,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.horizon = horizon

        # First LSTM layer: (batch, seq_len, 4) -> (batch, seq_len, 64)
        self.lstm1 = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden1,
            batch_first=True,
        )

        # Dropout: 0.2
        self.dropout = nn.Dropout(p=dropout_rate)

        # Second LSTM layer: (batch, seq_len, 64) -> (batch, seq_len, 32)
        self.lstm2 = nn.LSTM(
            input_size=hidden1,
            hidden_size=hidden2,
            batch_first=True,
        )

        # Dense layer: 32 -> H * input_dim (4 * 4 = 16)
        self.fc = nn.Linear(hidden2, horizon * input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Tensor of shape (batch_size, seq_len, input_dim)
        Returns:
            Tensor of shape (batch_size, horizon, input_dim)
        """
        batch_size = x.size(0)

        # LSTM Layer 1
        out1, _ = self.lstm1(x)

        # Dropout
        out1 = self.dropout(out1)

        # LSTM Layer 2
        out2, (h_n2, _) = self.lstm2(out1)

        # Final hidden state from layer 2: shape (batch_size, hidden2)
        last_hidden = h_n2[-1]

        # Fully connected projection
        pred_flat = self.fc(last_hidden)

        # Reshape to (batch_size, horizon, input_dim)
        pred = pred_flat.view(batch_size, self.horizon, self.input_dim)
        return pred


class UnivariateLSTM(nn.Module):
    """Baseline CPU-only forecaster with same architecture: 64 -> drop 0.2 -> 32 -> Dense 4."""

    def __init__(self, seq_len: int = 20, horizon: int = 4, hidden1: int = 64, hidden2: int = 32, dropout_rate: float = 0.2):
        super().__init__()
        self.seq_len = seq_len
        self.horizon = horizon
        self.lstm1 = nn.LSTM(input_size=1, hidden_size=hidden1, batch_first=True)
        self.dropout = nn.Dropout(p=dropout_rate)
        self.lstm2 = nn.LSTM(input_size=hidden1, hidden_size=hidden2, batch_first=True)
        self.fc = nn.Linear(hidden2, horizon * 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out1, _ = self.lstm1(x)
        out1 = self.dropout(out1)
        _, (h_n2, _) = self.lstm2(out1)
        pred = self.fc(h_n2[-1]).view(-1, self.horizon, 1)
        return pred

