"""Monday-open books for the 2026 forecaster comparison.

The first book is cold-started at 10,000 on the first Monday of 2026.
Later Mondays mark the existing shares at that open, then sticky-select
25 names and rebalance with the new amount. The terminal value is the
last Friday close.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from brain_api.core.hrp import compute_hrp_weights
from brain_api.core.sticky_selection import select_with_rank_band

TOP_N = 25
HOLD_RANK = 35


@dataclass
class WeekBook:
    monday: pd.Timestamp
    friday: pd.Timestamp
    monday_open: dict[str, float]
    friday_close: dict[str, float]
    scores: dict[str, float]
    daily_returns: pd.DataFrame


def choose(scores: dict[str, float], held: set[str] | None) -> list[str]:
    result = select_with_rank_band(scores, held, top_n=TOP_N, hold_threshold=HOLD_RANK)
    return list(result.selected)


def hrp_weights(names: list[str], daily_returns: pd.DataFrame) -> dict[str, float]:
    weights = compute_hrp_weights(daily_returns.loc[:, names])
    if set(weights) != set(names):
        raise ValueError("HRP did not return a weight for every selected name")
    total = float(sum(weights.values()))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("HRP weights are not a usable allocation")
    return {name: float(weights[name]) / total for name in names}


def equal_weights(names: list[str]) -> dict[str, float]:
    share = 1.0 / len(names)
    return {name: share for name in names}


def score_weights(names: list[str], scores: dict[str, float]) -> dict[str, float]:
    """Long-only weights from the ranker's own scores."""
    values = np.array([scores[name] for name in names], dtype=np.float64)
    raw = np.exp(values - values.max())
    total = float(raw.sum())
    return {
        name: float(weight) / total for name, weight in zip(names, raw, strict=True)
    }


def run_book(weeks: list[WeekBook], weight_fn) -> pd.DataFrame:
    if not weeks:
        raise ValueError("a book needs at least one Monday")
    shares: dict[str, float] = {}
    held: set[str] | None = None
    rows = []
    previous_friday = 10_000.0
    for week in weeks:
        nav = (
            10_000.0
            if not shares
            else sum(shares[name] * week.monday_open[name] for name in shares)
        )
        selected = choose(week.scores, held)
        weights = weight_fn(selected, week)
        shares = {
            name: weights[name] * nav / week.monday_open[name] for name in selected
        }
        friday = sum(shares[name] * week.friday_close[name] for name in shares)
        rows.append(
            {
                "monday": week.monday.date(),
                "friday": week.friday.date(),
                "monday_open_nav": nav,
                "friday_close_nav": friday,
                "weekly_return": friday / previous_friday - 1.0,
            }
        )
        previous_friday = friday
        held = set(selected)
    return pd.DataFrame(rows)
