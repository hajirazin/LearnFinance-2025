"""The 28-feature inventory and the leave-one-out beta used by the screen."""

import numpy as np
import pytest

from screen_survival import CANDIDATES, leave_one_out_beta


def test_candidate_inventory_is_the_twenty_eight_stock_level_inputs():
    assert len(CANDIDATES) == 28
    assert len(set(CANDIDATES)) == 28
    assert "overnight_gap" not in CANDIDATES
    assert "current_weight" not in CANDIDATES
    assert CANDIDATES[:20][-1] == "relative_volume_20d"
    assert CANDIDATES[20] == "news_sentiment_rank"


def test_leave_one_out_beta_matches_a_two_session_identity():
    returns = np.array(
        [
            [0.02, 0.01, -0.01],
            [0.03, 0.00, 0.01],
            [-0.01, 0.02, 0.00],
            [0.04, -0.02, 0.01],
        ]
    )
    beta, corr = leave_one_out_beta(returns)
    market = (returns.sum(axis=1, keepdims=True) - returns) / 2
    centered = returns - returns.mean(axis=0)
    market = market - market.mean(axis=0)
    covariance = (centered * market).mean(axis=0)
    scale = market.std(axis=0)
    assert beta == pytest.approx(covariance / scale**2)
    assert corr == pytest.approx(covariance / (centered.std(axis=0) * scale))
