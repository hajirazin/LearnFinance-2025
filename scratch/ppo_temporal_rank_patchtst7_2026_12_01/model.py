"""PPO temporal encoder with a one-score ranking head.

The patch length, 50 weekly tokens, sinusoidal positions, pre-norm
transformer, and mean pool are the production encoder. The channel count
is the only structural input that changes. A four-channel forward is
checked against ``PPODiscoveryTemporalEncoder``.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from brain_api.core.ppo_discovery.config import (
    ENCODER_CHANNELS,
    ENCODER_SESSIONS,
    PATCH_LENGTH,
    TEMPORAL_D_MODEL,
)
from brain_api.core.ppo_discovery.pretraining import _average_ranks
from brain_api.core.ppo_discovery.temporal_encoder import (
    PPODiscoveryTemporalEncoder,
    sinusoidal_positions,
)


class TemporalRanker(nn.Module):
    def __init__(self, n_channels: int) -> None:
        super().__init__()
        if n_channels < 1:
            raise ValueError("the temporal ranker needs at least one channel")
        temporal = PPODiscoveryTemporalEncoder()
        if n_channels != ENCODER_CHANNELS:
            temporal.projection = nn.Linear(PATCH_LENGTH * n_channels, TEMPORAL_D_MODEL)
        self.temporal = temporal
        self.head = nn.Linear(TEMPORAL_D_MODEL, 1)
        self.n_channels = n_channels

    def embed(self, history: torch.Tensor) -> torch.Tensor:
        """``[batch, assets, 250, channels]`` to ``[batch, assets, 64]``."""
        if history.ndim != 4:
            raise ValueError("history must be [batch, assets, 250, channels]")
        batch, assets, sessions, channels = history.shape
        temporal = self.temporal
        if sessions != ENCODER_SESSIONS or channels != self.n_channels:
            raise ValueError("history trailing shape does not match this ranker")
        patched = history.reshape(batch, assets, temporal.n_patches, -1)
        tokens = temporal.projection(patched)
        positions = sinusoidal_positions(
            temporal.n_patches, tokens.size(-1), tokens.device
        )
        tokens = temporal.dropout(tokens + positions.view(1, 1, temporal.n_patches, -1))
        flat = tokens.reshape(batch * assets, temporal.n_patches, tokens.size(-1))
        pooled = temporal.encoder(flat).mean(dim=1)
        return pooled.reshape(batch, assets, -1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """Score each asset. ``history`` is ``[assets, 250, channels]``."""
        if history.ndim != 3:
            raise ValueError("ranker history must be [assets, 250, channels]")
        embedded = self.embed(history.unsqueeze(0)).squeeze(0)
        return self.head(embedded).squeeze(-1)


def listnet_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy between predicted order and the within-week target ranks.

    The target distribution is a softmax over average-tie ranks, so equal
    returns stay tied and the magnitude of the return does not enter the loss.
    """
    if pred.ndim != 1 or pred.shape != target.shape or pred.shape[0] < 2:
        raise ValueError("ListNet expects at least two aligned scores and targets")
    ranks = torch.as_tensor(
        _average_ranks(target.detach().cpu().numpy().astype(np.float64)),
        dtype=pred.dtype,
        device=pred.device,
    )
    centered = ranks - ranks.mean()
    scale = centered.std(unbiased=False).clamp_min(1e-6)
    target_distribution = torch.softmax(centered / scale, dim=0)
    return -(target_distribution * torch.log_softmax(pred, dim=0)).sum()


def smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Production pretraining loss: Smooth L1 on the open-to-open log return."""
    return nn.functional.smooth_l1_loss(pred, target, beta=0.01)
