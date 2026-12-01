"""PPO encoder channels and the seven weekly PatchTST inputs.

The PPO channels stay the production four-series contract. The seven
PatchTST series use the weekly feature formulas, then each channel of a
250-session window is normalized on its own. Close, volume, and news are
normalized with the other four; none is left as a raw level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from brain_api.core.ppo_discovery.config import ENCODER_SESSIONS

PATCHTST_FEATURES = (
    "momentum_20d",
    "momentum_12_1",
    "volatility_20d",
    "relative_volume_20d",
    "news_sentiment",
    "close",
    "volume",
)
PPO_CHANNELS = (
    "close_return",
    "intraday_range",
    "intraday_return",
    "volume_change",
)
SURVIVOR_FEATURES = (
    "close_return",
    "momentum_5d",
    "downside_volatility_20d",
    "momentum_12_1",
    "log_dollar_volume",
    "universe_beta_126d",
)
WINDOW_COVERAGE = 0.8
WINDOW_VARIANCE_EPS = 1e-5


def patchtst_feature_matrix(frame: pd.DataFrame, news: pd.Series) -> np.ndarray:
    """Causal seven-column matrix aligned to ``frame.index``.

    Formulas match ``WeeklyPatchTSTInputs``: a nonpositive close or volume
    removes that session, and news is joined by session without being filled.
    """
    close = frame["close"].astype(np.float64)
    volume = frame["volume"].astype(np.float64)
    usable = np.isfinite(close) & np.isfinite(volume) & (close > 0) & (volume > 0)
    close = close.where(usable)
    volume = volume.where(usable)
    logs = np.log(close).diff()
    values = {
        "momentum_20d": np.expm1(logs.rolling(20).sum()),
        "momentum_12_1": np.expm1(logs.rolling(231).sum().shift(21)),
        "volatility_20d": logs.rolling(20).std(ddof=1) * np.sqrt(252),
        "relative_volume_20d": volume / volume.shift(1).rolling(20).median(),
        "news_sentiment": news.reindex(frame.index).astype(np.float64),
        "close": close,
        "volume": volume,
    }
    return np.column_stack(
        [values[name].to_numpy(dtype=np.float64) for name in PATCHTST_FEATURES]
    )


def normalize_window(raw: np.ndarray) -> np.ndarray | None:
    """Normalize every channel inside one 250-session window.

    Same location and scale rule as a PatchTST context window: each channel
    is centered on its own observed mean and divided by the square root of
    its observed variance plus 1e-5. A window is unusable when the last
    session is incomplete or any channel is finite on fewer than 80% of sessions.
    """
    if raw.ndim != 2 or raw.shape[0] != ENCODER_SESSIONS or raw.shape[1] < 1:
        raise ValueError("window must be 250 sessions by at least one channel")
    observed = np.isfinite(raw)
    if not observed[-1].all() or not (observed.mean(axis=0) >= WINDOW_COVERAGE).all():
        return None
    lengths = observed.sum(axis=0).astype(np.float64)
    averages = np.where(observed, raw, 0.0).sum(axis=0, dtype=np.float64) / lengths
    centered = np.where(observed, raw - averages, 0.0)
    variance = np.sum(centered**2, axis=0) / lengths
    return (centered / np.sqrt(variance + WINDOW_VARIANCE_EPS)).astype(np.float32)


def survivor_name_features(frame: pd.DataFrame) -> np.ndarray:
    """Five single-name survivor series. Beta is joined later from the cohort.

    Formulas match the November price study: five-day and 12-minus-1 momentum
    are log price ratios, downside volatility is the root mean square of the
    negative close-to-close log returns, and dollar volume is the log of one
    plus the 20-session median.
    """
    close = frame["close"].astype(np.float64)
    volume = frame["volume"].astype(np.float64)
    usable = np.isfinite(close) & np.isfinite(volume) & (close > 0) & (volume > 0)
    close = close.where(usable)
    volume = volume.where(usable)
    returns = np.log(close).diff()
    dollar_volume = close * volume
    values = [
        returns,
        np.log(close / close.shift(5)),
        returns.clip(upper=0).pow(2).rolling(20).mean().pow(0.5),
        np.log(close.shift(21) / close.shift(252)),
        np.log1p(dollar_volume.rolling(20).median()),
    ]
    return np.column_stack([series.to_numpy(dtype=np.float64) for series in values])


def leave_one_out_beta(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Beta and correlation versus the other names' mean return.

    Same leave-one-out market proxy as the November allocation study.
    ``returns`` is ``[sessions, names]``.
    """
    if returns.ndim != 2 or returns.shape[1] < 3 or not np.isfinite(returns).all():
        raise ValueError("beta needs at least three names and finite returns")
    market = (returns.sum(axis=1, keepdims=True) - returns) / (returns.shape[1] - 1)
    centered = returns - returns.mean(axis=0)
    market = market - market.mean(axis=0)
    covariance = (centered * market).mean(axis=0)
    market_scale = market.std(axis=0)
    beta = np.divide(
        covariance,
        market_scale**2,
        out=np.zeros_like(covariance),
        where=market_scale > 0,
    )
    denom = centered.std(axis=0) * market_scale
    corr = np.divide(covariance, denom, out=np.zeros_like(covariance), where=denom > 0)
    return beta, corr


def daily_beta(close_returns: np.ndarray) -> np.ndarray:
    """Causal 126-session beta at each session. Earlier sessions stay missing."""
    sessions, names = close_returns.shape
    out = np.full((sessions, names), np.nan, dtype=np.float64)
    for end in range(125, sessions):
        window = close_returns[end - 125 : end + 1]
        usable = np.isfinite(window).all(axis=0)
        if int(usable.sum()) < 3:
            continue
        beta, _corr = leave_one_out_beta(window[:, usable])
        out[end, usable] = beta
    return out


def ppo_channels(frame: pd.DataFrame) -> np.ndarray:
    """Full-history 4-channel tensor. Row ``t`` matches the production encoder at ``t``."""
    open_ = frame["open"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)
    volume = frame["volume"].to_numpy(dtype=np.float64)
    channels = np.full((len(frame), 4), np.nan, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        channels[1:, 0] = np.log(close[1:] / close[:-1])
        channels[1:, 1] = np.log(high[1:] / low[1:])
        channels[1:, 2] = np.log(close[1:] / open_[1:])
        channels[1:, 3] = np.log1p(volume[1:]) - np.log1p(volume[:-1])
    return channels


def fit_channel_scaler(windows: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Train-fold mean and population std, matching the PPO encoder scaler."""
    if not windows:
        raise ValueError("cannot fit a channel scaler on an empty fold")
    stacked = np.concatenate(
        [window.reshape(-1, window.shape[-1]) for window in windows]
    )
    if not np.isfinite(stacked).all():
        raise ValueError("channel scaler requires finite train windows")
    mean = stacked.mean(axis=0)
    scale = np.maximum(stacked.std(axis=0, ddof=0), 1e-12)
    return mean.astype(np.float64), scale.astype(np.float64)


def apply_channel_scaler(
    window: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    if window.shape[-1] != len(mean) or len(mean) != len(scale):
        raise ValueError("channel scaler width does not match the window")
    return ((window - mean) / scale).astype(np.float32)
