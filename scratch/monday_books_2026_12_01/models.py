"""Small PatchTST, LSTM, and PPO temporal rankers for one shared window."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from transformers import PatchTSTConfig, PatchTSTForRegression

from brain_api.core.ppo_discovery.pretraining import rank_ic

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "ppo_temporal_rank_patchtst7_2026_12_01"),
)
from model import TemporalRanker


class LSTMForecaster(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=7, hidden_size=32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        _output, (state, _cell) = self.lstm(history)
        return self.head(state[-1]).squeeze(-1)


class PatchTSTForecaster(nn.Module):
    """Seven-channel PatchTST regression head with the PPO patch length."""

    def __init__(self) -> None:
        super().__init__()
        config = PatchTSTConfig(
            num_input_channels=7,
            context_length=250,
            patch_length=5,
            patch_stride=5,
            num_hidden_layers=1,
            d_model=32,
            num_attention_heads=4,
            ffn_dim=64,
            attention_dropout=0.1,
            positional_dropout=0.1,
            ff_dropout=0.0,
            head_dropout=0.0,
            scaling=None,
            num_targets=1,
            prediction_length=1,
        )
        self.model = PatchTSTForRegression(config)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        return self.model(past_values=history).regression_outputs[:, 0]


def temporal_forecaster() -> TemporalRanker:
    return TemporalRanker(4)


def train_forecaster(model, train, validation, source: str, seed: int) -> float:
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.01)
    best_ic = -torch.inf
    best_state = None
    patience = 0
    for epoch in range(8):
        model.train()
        for week in train:
            optimizer.zero_grad()
            history = torch.from_numpy(getattr(week, source)).float()
            target = torch.from_numpy(week.target).float()
            loss_fn(model(history), target).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        scores = []
        with torch.no_grad():
            for week in validation:
                history = torch.from_numpy(getattr(week, source)).float()
                pred = model(history).numpy()
                scores.append(rank_ic(pred, week.target))
        mean_ic = float(sum(scores) / len(scores))
        print(f"  epoch {epoch + 1} validation rank IC {mean_ic:+.4f}", flush=True)
        if mean_ic > best_ic + 1e-8:
            best_ic = mean_ic
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= 3:
                break
    model.load_state_dict(best_state)
    return float(best_ic)


def score_weeks(model, weeks, source: str) -> list[dict[str, float]]:
    model.eval()
    output = []
    with torch.no_grad():
        for week in weeks:
            history = torch.from_numpy(getattr(week, source)).float()
            pred = model(history).numpy()
            output.append(dict(zip(week.symbols, pred.tolist(), strict=True)))
    return output
