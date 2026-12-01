"""Behavior of the ranking experiment's feature, loss, and encoder contracts."""

import numpy as np
import pandas as pd
import pytest
import torch

from brain_api.core.ppo_discovery.price_features import encoder_channels_from_ohlcv
from brain_api.core.ppo_discovery.temporal_encoder import PPODiscoveryTemporalEncoder

from diagnostics import assess_features, holm
from features import (
    PATCHTST_FEATURES,
    SURVIVOR_FEATURES,
    daily_beta,
    fit_channel_scaler,
    leave_one_out_beta,
    normalize_window,
    patchtst_feature_matrix,
    ppo_channels,
    survivor_name_features,
)
from model import TemporalRanker, listnet_loss


def _prices(periods=260, volume=None):
    index = pd.bdate_range("2018-01-01", periods=periods)
    close = np.exp(np.linspace(0.0, 0.5, periods))
    volume = np.full(periods, 1_000.0) if volume is None else volume
    return pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": volume,
        },
        index=index,
    )


def test_momentum_20d_matches_the_twenty_session_simple_return():
    frame = _prices()
    news = pd.Series(0.2, index=frame.index)
    matrix = patchtst_feature_matrix(frame, news)
    assert matrix[20, 0] == pytest.approx(
        frame.close.iloc[20] / frame.close.iloc[0] - 1
    )
    logs = np.log(frame.close).diff().iloc[1:21]
    assert matrix[20, 2] == pytest.approx(logs.std(ddof=1) * np.sqrt(252))
    assert matrix[20, PATCHTST_FEATURES.index("news_sentiment")] == pytest.approx(0.2)
    assert matrix[20, PATCHTST_FEATURES.index("close")] == pytest.approx(
        frame.close.iloc[20]
    )


def test_relative_volume_uses_the_prior_twenty_session_median():
    volume = np.arange(1, 81, dtype=float)
    frame = _prices(periods=80, volume=volume)
    matrix = patchtst_feature_matrix(frame, pd.Series(0.0, index=frame.index))
    expected = volume[25] / np.median(volume[5:25])
    assert matrix[25, 3] == pytest.approx(expected)


def test_every_patchtst_channel_is_normalized_inside_the_window():
    raw = np.random.default_rng(4).normal(size=(250, 7))
    raw[:, 5] += 250.0
    raw[:, 6] += 5_000_000.0
    normalized = normalize_window(raw)
    assert normalized is not None
    assert normalized.shape == (250, 7)
    assert np.max(np.abs(normalized.mean(axis=0))) < 1e-5
    assert np.max(np.abs(normalized[:, 5])) < 20
    assert normalize_window(np.vstack([raw[:-1], np.full(7, np.nan)])) is None


def test_ppo_channel_tail_matches_the_production_encoder():
    frame = _prices(periods=253)
    produced = encoder_channels_from_ohlcv(frame)
    assert ppo_channels(frame)[-250:] == pytest.approx(produced)


def test_channel_scaler_uses_the_population_moments():
    windows = [np.arange(24, dtype=float).reshape(2, 3, 4)]
    mean, scale = fit_channel_scaler(windows)
    assert mean == pytest.approx(windows[0].reshape(-1, 4).mean(axis=0))
    assert scale == pytest.approx(windows[0].reshape(-1, 4).std(axis=0, ddof=0))


def test_four_channel_embedding_matches_the_production_temporal_encoder():
    torch.manual_seed(7)
    production = PPODiscoveryTemporalEncoder()
    ranker = TemporalRanker(4)
    ranker.temporal.load_state_dict(production.state_dict())
    history = torch.randn(2, 5, 250, 4)
    production.eval()
    ranker.eval()
    with torch.no_grad():
        expected = production(history)
        actual = ranker.embed(history)
    assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-6)


def test_listnet_prefers_the_true_order_and_ignores_a_shared_shift():
    target = torch.tensor([0.4, 0.1, -0.2, 0.0])
    assert listnet_loss(target * 3, target) < listnet_loss(-target * 3, target)
    assert listnet_loss(target, target) == pytest.approx(
        listnet_loss(target + 5, target)
    )


def test_holm_adjusts_ordered_p_values_without_decreasing():
    adjusted = holm(np.array([0.01, 0.04, 0.03]))
    assert adjusted == pytest.approx([0.03, 0.06, 0.06])


def test_survivor_series_match_the_price_study_formulas():
    frame = _prices(periods=280)
    matrix = survivor_name_features(frame)
    assert list(SURVIVOR_FEATURES[:5]) == [
        "close_return",
        "momentum_5d",
        "downside_volatility_20d",
        "momentum_12_1",
        "log_dollar_volume",
    ]
    assert matrix[5, 1] == pytest.approx(
        np.log(frame.close.iloc[5] / frame.close.iloc[0])
    )
    returns = np.log(frame.close).diff()
    downside = returns.clip(upper=0).pow(2).rolling(20).mean().pow(0.5)
    assert matrix[30, 2] == pytest.approx(downside.iloc[30])
    assert matrix[273, 3] == pytest.approx(
        np.log(frame.close.iloc[252] / frame.close.iloc[21])
    )


def test_daily_beta_uses_the_prior_126_sessions():
    returns = np.random.default_rng(1).normal(scale=0.01, size=(140, 4))
    panel = daily_beta(returns)
    assert np.isnan(panel[:125]).all()
    beta, _corr = leave_one_out_beta(returns[14:140])
    assert panel[-1] == pytest.approx(beta)


def test_anova_keeps_the_rank_relevant_feature_and_drops_noise():
    rng = np.random.default_rng(0)
    raw, target = [], []
    for _ in range(40):
        signal = rng.normal(size=18)
        noise = rng.normal(size=18)
        level = rng.normal(loc=10.0, size=18)
        raw.append(np.column_stack([signal, noise, level]))
        target.append(0.9 * signal + rng.normal(scale=0.25, size=18))
    assessment = assess_features(raw, target, ("signal", "noise", "level"))
    assert assessment.kept == ("signal",)
    assert assessment.holm_p["signal"] < 0.05
    assert assessment.holm_p["noise"] > 0.05
    assert (
        assessment.mean_weekly_spearman["signal"]
        > assessment.mean_weekly_spearman["noise"]
    )
