"""Point-in-time price features and tradable weekly outcomes for an offline study."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from brain_api.core.ppo_discovery.weeks import weekly_trade_clock
from brain_api.core.prices import repair_ohlc_envelope

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "AlphaAllocationV2/data"
NEW = ROOT.parent / "AlphaAllocationV1/alpha_hrp_audit_2026_10_03"
FIELDS = ["open", "high", "low", "close", "volume"]
CHANNELS = (
    "close_return",
    "intraday_range",
    "intraday_return",
    "volume_change",
    "overnight_gap",
    "relative_volume",
    "log_dollar_volume",
    "momentum_20d",
    "volatility_20d",
    "drawdown_63d",
    "downside_volatility_20d",
)
ASSET = (
    "momentum_5d",
    "momentum_20d",
    "momentum_12_1",
    "volatility_20d",
    "volatility_63d",
    "downside_volatility_20d",
    "drawdown_63d",
    "relative_volume",
    "log_dollar_volume",
    "illiquidity_20d",
)
GLOBAL = ("up_fraction_20d", "median_volatility_20d", "median_momentum_20d")


@dataclass
class Week:
    cutoff: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp
    anchor: int
    eligible: np.ndarray
    opens: np.ndarray
    returns: np.ndarray
    signals: np.ndarray
    market: np.ndarray


@dataclass
class Evidence:
    symbols: tuple[str, ...]
    daily: np.ndarray
    weeks: list[Week]
    archive_audit: dict

    def windows(self, week: Week, assets: np.ndarray) -> np.ndarray:
        return self.daily[week.anchor - 249 : week.anchor + 1, assets].transpose(
            1, 0, 2
        )


def load_archive() -> tuple[pd.DataFrame, pd.DatetimeIndex, dict]:
    historical = pd.read_csv(OLD / "daily_ohlcv_2016_2025.csv", parse_dates=["date"])
    recent = pd.read_csv(NEW / "all_adjusted_ohlcv.csv", parse_dates=["date"])
    roster = pd.read_json(OLD / "rolling_mad/retained_symbols.json", typ="series")
    overlap = historical.merge(recent, on=["date", "symbol"], suffixes=("_old", "_new"))
    ratios = (overlap.close_old / overlap.close_new).groupby(overlap.symbol)
    factor = ratios.median()
    # A matched split/dividend adjustment changes levels by a stable ratio.
    spread = (
        overlap.close_old / overlap.close_new / overlap.symbol.map(factor) - 1
    ).abs()
    disagreements = spread.groupby(overlap.symbol).quantile(0.95)
    accepted = factor.index[(ratios.count() >= 100) & (disagreements <= 0.002)]
    symbols = sorted(set(roster) & set(accepted))
    recent = recent.loc[recent.symbol.isin(symbols)].copy()
    recent[FIELDS[:4]] = recent[FIELDS[:4]].mul(recent.symbol.map(factor), axis=0)
    prices = pd.concat(
        [
            historical[historical.symbol.isin(symbols)],
            recent[recent.date > historical.date.max()],
        ],
        ignore_index=True,
    )
    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range(prices.date.min(), prices.date.max())
    return (
        prices,
        sessions,
        {
            "archive_candidates": len(roster),
            "overlap_validated_symbols": len(symbols),
            "excluded_on_archive_overlap": sorted(set(roster) - set(symbols)),
            "overlap_min_sessions": 100,
            "overlap_max_95th_percentile_ratio_error": 0.002,
            "start": str(sessions[0].date()),
            "end": str(sessions[-1].date()),
        },
    )


def daily_features(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    o, h, low, close, volume = (frame[field] for field in FIELDS)
    ret = np.log(close).diff()
    vol20 = ret.rolling(20).std()
    # Minimum volume and fixed ratio avoid taking logs of reported zeros.
    dollar_volume = close * volume
    relative_volume = np.log((1 + volume) / (1 + volume.shift().rolling(20).median()))
    drawdown = np.log(close / close.rolling(63).max())
    downside = ret.clip(upper=0).pow(2).rolling(20).mean().pow(0.5)
    momentum20 = np.log(close / close.shift(20))
    features = np.column_stack(
        [
            ret,
            np.log(h / low),
            np.log(close / o),
            np.log1p(volume).diff(),
            np.log(o / close.shift()),
            relative_volume,
            np.log1p(dollar_volume.rolling(20).median()),
            momentum20,
            vol20,
            drawdown,
            downside,
        ]
    )
    signals = np.column_stack(
        [
            np.log(close / close.shift(5)),
            momentum20,
            np.log(close.shift(21) / close.shift(252)),
            vol20,
            ret.rolling(63).std(),
            downside,
            drawdown,
            relative_volume,
            np.log1p(dollar_volume.rolling(20).median()),
            np.log1p(
                (ret.abs() / dollar_volume.clip(lower=1)).rolling(20).mean() * 1e6
            ),
        ]
    )
    return features, signals


def load_evidence() -> Evidence:
    raw_prices, sessions, audit = load_archive()
    symbols = tuple(sorted(raw_prices.symbol.unique()))
    n_dates, n_assets = len(sessions), len(symbols)
    daily = np.full((n_dates, n_assets, len(CHANNELS)), np.nan, dtype=np.float32)
    signals = np.full((n_dates, n_assets, len(ASSET)), np.nan, dtype=np.float32)
    opening = np.full((n_dates, n_assets), np.nan)
    for i, (_, rows) in enumerate(raw_prices.groupby("symbol", sort=True)):
        frame = rows.set_index("date")[FIELDS].reindex(sessions)
        valid = frame[FIELDS[:4]].gt(0).all(axis=1) & frame.volume.ge(0)
        frame.loc[~valid, FIELDS] = np.nan
        frame = repair_ohlc_envelope(frame)
        daily[:, i], signals[:, i] = daily_features(frame)
        opening[:, i] = frame.open

    clock = weekly_trade_clock(date(2018, 1, 1), sessions[-1].date())
    weeks = []
    for cutoff, start, end in zip(
        clock.transition_actor_cutoffs,
        clock.transition_start_sessions,
        clock.rebalance_sessions[1:],
        strict=True,
    ):
        anchor = sessions.searchsorted(cutoff, side="right") - 1
        start_index, end_index = sessions.get_indexer([start, end])
        if anchor < 249 or not 0 <= anchor < start_index < end_index:
            raise ValueError("misaligned weekly observation and reward sessions")
        eligible = np.isfinite(daily[anchor - 249 : anchor + 1]).all(axis=(0, 2))
        eligible &= np.isfinite(signals[anchor]).all(axis=1)
        returns = opening[end_index] / opening[start_index] - 1
        observed = signals[anchor, eligible]
        if len(observed) < 15:
            raise ValueError(f"too few assets at {cutoff.date()}")
        market = np.array(
            [
                (observed[:, 1] > 0).mean(),
                np.median(observed[:, 3]),
                np.median(observed[:, 1]),
            ]
        )
        weeks.append(
            Week(
                cutoff,
                start,
                end,
                anchor,
                eligible,
                opening[start_index],
                returns,
                signals[anchor],
                market,
            )
        )
    return Evidence(symbols, daily, weeks, audit)


def split(weeks: list[Week]) -> tuple[list[Week], list[Week], list[Week]]:
    dev_start = pd.Timestamp("2023-01-01")
    test_start = pd.Timestamp("2025-01-01")
    train = [week for week in weeks if week.end < dev_start]
    dev = [week for week in weeks if week.start >= dev_start and week.end < test_start]
    test = [week for week in weeks if week.start >= test_start]
    return train, dev, test
