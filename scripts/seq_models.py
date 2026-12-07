"""PyTorch V4 sequence models (LSTM, N-BEATS, TFT) for 1-hour-ahead PM2.5 forecasting."""

from __future__ import annotations

import torch
from torch import nn


class _GatedResidualNetwork(nn.Module):
    """Gated Residual Network (GRN) building block used in TFT."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        context_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        out_dim = output_dim or input_dim
        self.skip = nn.Linear(input_dim, out_dim) if input_dim != out_dim else nn.Identity()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ctx_proj = nn.Linear(context_dim, hidden_dim, bias=False) if context_dim else None
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        residual = self.skip(x)
        h = self.fc1(x)
        if self.ctx_proj is not None and context is not None:
            h = h + self.ctx_proj(context)
        h = self.elu(h)
        h = self.dropout(self.fc2(h))
        gated = torch.sigmoid(self.gate(h)) * h
        return self.norm(residual + gated)


class _VariableSelectionNetwork(nn.Module):
    """Vectorized Variable Selection Network over sequence features conditioned on station context."""

    def __init__(self, n_features: int, d_model: int, context_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_features = n_features
        # Per-feature scalar -> d_model projection implemented via vectorized parameters.
        self.feat_weight = nn.Parameter(torch.randn(n_features, d_model) * 0.1)
        self.feat_bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.feature_grn = _GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.weight_grn = _GatedResidualNetwork(
            input_dim=n_features * d_model,
            hidden_dim=d_model,
            output_dim=n_features,
            context_dim=context_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, F), context: (B, context_dim)
        bsz, seq_len, _ = x.shape
        ctx_seq = context.unsqueeze(1).expand(bsz, seq_len, -1)

        emb = x.unsqueeze(-1) * self.feat_weight.view(1, 1, self.n_features, -1) + self.feat_bias.view(
            1, 1, self.n_features, -1
        )  # (B, L, F, d_model)
        transformed = self.feature_grn(emb)  # (B, L, F, d_model)

        flat_emb = emb.reshape(bsz, seq_len, -1)
        weights = torch.softmax(self.weight_grn(flat_emb, ctx_seq), dim=-1)  # (B, L, F)
        selected = (transformed * weights.unsqueeze(-1)).sum(dim=2)  # (B, L, d_model)
        return selected, weights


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


class _NBEATSBlock(nn.Module):
    """Single N-BEATS block producing backcast reconstruction and 1-step forecast."""

    def __init__(self, input_dim: int, hidden_dim: int, theta_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.theta_b = nn.Linear(hidden_dim, theta_dim)
        self.theta_f = nn.Linear(hidden_dim, theta_dim)
        self.backcast = nn.Linear(theta_dim, input_dim)
        self.forecast = nn.Linear(theta_dim, 1)

    def forward(self, x_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.fc(x_flat)
        b = self.backcast(self.theta_b(h))
        f = self.forecast(self.theta_f(h)).squeeze(-1)
        return b, f


class NBEATSForecaster(nn.Module):
    """N-BEATS doubly-residual stack adapted for multivariate hourly air-quality windows."""

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        n_stations: int,
        hidden_dim: int = 128,
        n_blocks: int = 4,
        theta_dim: int = 32,
        station_emb_dim: int = 8,
        dropout: float = 0.15,
        residual_from_b0: bool = True,
    ) -> None:
        super().__init__()
        self.residual_from_b0 = residual_from_b0
        self.station_emb = nn.Embedding(n_stations, station_emb_dim)
        in_dim = seq_len * n_features + station_emb_dim
        self.blocks = nn.ModuleList(
            [_NBEATSBlock(in_dim, hidden_dim, theta_dim, dropout=dropout) for _ in range(n_blocks)]
        )

    def forward(self, x: torch.Tensor, station_idx: torch.Tensor, b0: torch.Tensor) -> torch.Tensor:
        bsz = x.size(0)
        residual = torch.cat([x.reshape(bsz, -1), self.station_emb(station_idx)], dim=-1)
        forecast_sum = torch.zeros(bsz, device=x.device, dtype=x.dtype)
        for block in self.blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            forecast_sum = forecast_sum + forecast
        return (b0 + forecast_sum) if self.residual_from_b0 else forecast_sum


class TFTForecaster(nn.Module):
    """Compact Temporal Fusion Transformer (VSN + LSTM + Causal Self-Attention + GRN)."""

    def __init__(
        self,
        n_features: int,
        n_stations: int,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.15,
        residual_from_b0: bool = True,
    ) -> None:
        super().__init__()
        self.residual_from_b0 = residual_from_b0
        self.station_emb = nn.Embedding(n_stations, d_model)
        self.static_ctx_grn = _GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.static_init_h = _GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)
        self.static_init_c = _GatedResidualNetwork(d_model, d_model, d_model, dropout=dropout)

        self.vsn = _VariableSelectionNetwork(
            n_features=n_features,
            d_model=d_model,
            context_dim=d_model,
            dropout=dropout,
        )
        self.lstm = nn.LSTM(input_size=d_model, hidden_size=d_model, num_layers=1, batch_first=True)
        self.post_lstm_gate = nn.Linear(d_model, d_model)
        self.post_lstm_norm = nn.LayerNorm(d_model)

        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.post_attn_gate = nn.Linear(d_model, d_model)
        self.post_attn_norm = nn.LayerNorm(d_model)

        self.pos_grn = _GatedResidualNetwork(d_model, d_model, d_model, context_dim=d_model, dropout=dropout)
        self.out_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, station_idx: torch.Tensor, b0: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        st = self.station_emb(station_idx)
        ctx = self.static_ctx_grn(st)
        h0 = self.static_init_h(st).unsqueeze(0)
        c0 = self.static_init_c(st).unsqueeze(0)

        vsn_out, _ = self.vsn(x, ctx)
        lstm_out, _ = self.lstm(vsn_out, (h0, c0))
        temporal = self.post_lstm_norm(vsn_out + torch.sigmoid(self.post_lstm_gate(lstm_out)) * lstm_out)

        # Causal attention mask ensures step tau only attends to <= tau.
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        attn_out, _ = self.attn(temporal, temporal, temporal, attn_mask=causal_mask, need_weights=False)
        enriched = self.post_attn_norm(temporal + torch.sigmoid(self.post_attn_gate(attn_out)) * attn_out)

        final_repr = self.pos_grn(enriched[:, -1, :], ctx)
        pred = self.out_head(final_repr).squeeze(-1)
        return (b0 + pred) if self.residual_from_b0 else pred


def build_sequence_model(
    arch: str,
    seq_len: int,
    n_features: int,
    n_stations: int,
    hidden_dim: int = 64,
    dropout: float = 0.2,
    residual_from_b0: bool = True,
) -> nn.Module:
    """Factory to instantiate one of the supported V4 sequence architectures."""
    arch = arch.lower()
    if arch == "lstm":
        return LSTMForecaster(
            n_features=n_features,
            n_stations=n_stations,
            hidden_dim=hidden_dim,
            num_layers=2,
            dropout=dropout,
            residual_from_b0=residual_from_b0,
        )
    if arch == "nbeats":
        return NBEATSForecaster(
            seq_len=seq_len,
            n_features=n_features,
            n_stations=n_stations,
            hidden_dim=hidden_dim * 2,
            n_blocks=4,
            dropout=dropout,
            residual_from_b0=residual_from_b0,
        )
    if arch == "tft":
        return TFTForecaster(
            n_features=n_features,
            n_stations=n_stations,
            d_model=hidden_dim,
            n_heads=4,
            dropout=dropout,
            residual_from_b0=residual_from_b0,
        )
    raise ValueError(f"Unknown sequence architecture: {arch!r} (expected 'lstm', 'nbeats', or 'tft')")
