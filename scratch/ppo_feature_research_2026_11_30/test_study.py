"""Offline checks for study timing, normalization and replay accounting."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from allocation import ReplayWeek, execute, reweight, state_with_book
from analysis_utils import Normalizer, add_holm, paired_blocks
from brain_api.core.ppo_discovery.config import PPODiscoveryConfig
from brain_api.core.portfolio_rl.broker_costs import (
    IBKRSingaporeCostConfig,
    compute_ibkr_rebalance_cost,
)
from data import CHANNELS, daily_features, split
from ranking import scores


def test_normalizer_fits_training_only_and_handles_constants():
    train = np.column_stack([np.arange(100), np.ones(100)])
    scaler = Normalizer.fit(train)
    transformed = scaler.apply(train)
    np.testing.assert_allclose(transformed.mean(axis=0), 0, atol=1e-7)
    np.testing.assert_allclose(transformed.std(axis=0), [1, 0], atol=1e-7)
    heldout = np.array([[20, 5], [1e7, 9]])
    normalized = scaler.apply(heldout)
    np.testing.assert_allclose(
        normalized[:, 0], scaler.apply(np.array([[20, 1], [scaler.upper[0], 1]]))[:, 0]
    )
    np.testing.assert_array_equal(normalized[:, 1], 0)
    with pytest.raises(ValueError, match="finite"):
        scaler.apply(np.array([[np.nan, 1.0]]))


def test_forward_bars_cannot_affect_features_at_cutoff():
    n = np.arange(320)
    close = 10 + n * 0.03 + np.sin(n) / 10
    bars = pd.DataFrame(
        {
            "open": close - 0.1,
            "high": close + 0.3,
            "low": close - 0.2,
            "close": close,
            "volume": 100 + n % 7,
        }
    )
    daily, signals = daily_features(bars)
    changed = bars.copy()
    changed.loc[301:, ["open", "high", "low", "close", "volume"]] *= 100
    later_daily, later_signals = daily_features(changed)
    np.testing.assert_array_equal(daily[:301], later_daily[:301])
    np.testing.assert_array_equal(signals[:301], later_signals[:301])
    np.testing.assert_allclose(daily[1:, 0], daily[1:, 2] + daily[1:, 4], atol=1e-14)


def test_split_purges_crossing_returns():
    weeks = [
        SimpleNamespace(start=pd.Timestamp(start), end=pd.Timestamp(end))
        for start, end in (
            ("2022-12-19", "2022-12-27"),
            ("2022-12-27", "2023-01-03"),
            ("2023-01-03", "2023-01-09"),
            ("2024-12-30", "2025-01-06"),
            ("2025-01-06", "2025-01-13"),
        )
    ]
    assert split(weeks) == ([weeks[0]], [weeks[2]], [weeks[4]])


def test_scores_pick_using_available_features_before_checking_outcomes():
    class FixedRanker:
        def eval(self):
            pass

        def __call__(self, x):
            return x[:, 0, 0]

    features = np.zeros((16, 250, len(CHANNELS)))
    features[:, :, 0] = np.arange(16)[:, None]
    scaler = Normalizer.fit(features.reshape(-1, len(CHANNELS)))
    e = SimpleNamespace(symbols=list(range(16)), windows=lambda _w, idx: features[idx])
    w = SimpleNamespace(
        eligible=np.ones(16, dtype=bool),
        returns=np.linspace(0.001, 0.1, 16),
        start=pd.Timestamp("2025-01-06"),
    )
    metrics, _, _ = scores(
        FixedRanker(), e, [w], scaler, np.ones(len(CHANNELS), dtype=np.float32)
    )
    assert metrics[0, 0] == pytest.approx(1)
    # A winner without a mark must fail explicitly. A lower-ranked stock cannot replace it.
    w.returns[-1] = np.nan
    with pytest.raises(ValueError, match="top-15 outcome missing"):
        scores(FixedRanker(), e, [w], scaler, np.ones(len(CHANNELS), dtype=np.float32))


def test_matched_sizing_preserves_names_cash_and_uses_broker_cost():
    target = {"AA": 0.18, "BB": 0.32, "CASH": 0.50}
    prior = {"AA": 0.1, "CASH": 0.9}
    row = ReplayWeek(
        SimpleNamespace(
            start=pd.Timestamp("2025-01-06"),
            cutoff=pd.Timestamp("2025-01-03"),
            eligible=np.ones(2, dtype=bool),
            opens=np.array([100.0, 40.0]),
            returns=np.array([0.10, -0.05]),
            signals=np.zeros((2, 10)),
        ),
        np.zeros((2, 2)),
        np.zeros(2),
        np.zeros((2, 4)),
        np.zeros((250, 2)),
        ("AA", "BB"),
        {"AA": 0, "BB": 1},
    )
    equal = reweight(row, target, "equal")
    assert equal == {"AA": 0.25, "BB": 0.25, "CASH": 0.5}
    state = state_with_book(row, prior)
    assert state.asset_features[0, -1] == pytest.approx(np.log1p(1.5) / np.log(16))
    cost = compute_ibkr_rebalance_cost(
        symbol_order=["AA", "BB"],
        current_weights=np.array([0.1, 0.0, 0.9]),
        target_weights=np.array([0.25, 0.25, 0.5]),
        prices=np.array([100.0, 40.0]),
        cfg=IBKRSingaporeCostConfig.default().with_nav(10_000),
    ).total_fraction
    drifted, _, net, movement = execute(row, prior, equal, PPODiscoveryConfig())
    assert net == pytest.approx(np.log(1 + 0.25 * 0.10 - 0.25 * 0.05 - cost))
    assert sum(drifted.values()) == pytest.approx(1)
    assert movement.transaction_cost_fraction == pytest.approx(cost)
    assert drifted["AA"] > drifted["BB"]


def test_block_pairing_and_holm_monotone_adjustment():
    identical = paired_blocks(np.zeros(30), resamples=100)
    assert identical["8"] == {"mean": 0, "lo": 0, "hi": 0, "p_value": 1}
    tests = {
        "a": {"8": {"p_value": 0.06}},
        "b": {"8": {"p_value": 0.01}},
        "c": {"8": {"p_value": 0.04}},
    }
    add_holm(tests)
    assert [tests[k]["holm_p_8_week"] for k in ("a", "b", "c")] == pytest.approx(
        [0.08, 0.03, 0.08]
    )
