"""PyTorch recurrent forecasters for 1-hour-ahead PM2.5 forecasting."""

from __future__ import annotations

import torch
from torch import nn


class LSTMForecaster(nn.Module):
    """Stacked LSTM encoder over [t-L+1..t] with station embedding and residual option."""

    def __init__(
        self,
        n_features: int,
        n_stations: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        station_emb_dim: int = 8,
        dropout: float = 0.2,
        residual_from_b0: bool = True,
    ) -> None:
        super().__init__()
        self.residual_from_b0 = residual_from_b0
        self.station_emb = nn.Embedding(n_stations, station_emb_dim)
        self.lstm = nn.LSTM(
            input_size=n_features + station_emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, station_idx: torch.Tensor, b0: torch.Tensor) -> torch.Tensor:
        emb = self.station_emb(station_idx).unsqueeze(1).expand(-1, x.size(1), -1)
        out, _ = self.lstm(torch.cat([x, emb], dim=-1))
        pred = self.head(out[:, -1, :]).squeeze(-1)
        return (b0 + pred) if self.residual_from_b0 else pred


class GRUForecaster(nn.Module):
    """Stacked GRU encoder over [t-L+1..t] with station embedding and residual option."""

    def __init__(
        self,
        n_features: int,
        n_stations: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        station_emb_dim: int = 8,
        dropout: float = 0.2,
        residual_from_b0: bool = True,
    ) -> None:
        super().__init__()
        self.residual_from_b0 = residual_from_b0
        self.station_emb = nn.Embedding(n_stations, station_emb_dim)
        self.gru = nn.GRU(
            input_size=n_features + station_emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, station_idx: torch.Tensor, b0: torch.Tensor) -> torch.Tensor:
        emb = self.station_emb(station_idx).unsqueeze(1).expand(-1, x.size(1), -1)
        out, _ = self.gru(torch.cat([x, emb], dim=-1))
        pred = self.head(out[:, -1, :]).squeeze(-1)
        return (b0 + pred) if self.residual_from_b0 else pred


def build_sequence_model(
    arch: str,
    seq_len: int,
    n_features: int,
    n_stations: int,
    hidden_dim: int = 64,
    num_layers: int = 2,
    station_emb_dim: int = 8,
    dropout: float = 0.2,
    residual_from_b0: bool = True,
) -> nn.Module:
    """Instantiate a supported recurrent sequence architecture."""
    arch = arch.lower()
    forecaster = {"lstm": LSTMForecaster, "gru": GRUForecaster}.get(arch)
    if forecaster is None:
        raise ValueError(f"Unsupported sequence architecture: {arch!r}; expected 'lstm' or 'gru'")
    return forecaster(
        n_features=n_features,
        n_stations=n_stations,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        station_emb_dim=station_emb_dim,
        dropout=dropout,
        residual_from_b0=residual_from_b0,
    )
