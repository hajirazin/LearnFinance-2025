"""2022-2026 weekly panels for the three forecasters.

Training weeks start in 2022, 2023, or 2024. Validation is 2025.
The test book starts on the first Monday of 2026. PatchTST and LSTM see
the seven weekly PatchTST channels, each normalized inside its own
250-session window. The PPO temporal encoder sees its four channels,
scaled on the training fold only.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from brain_api.core.ppo_discovery.config import ENCODER_SESSIONS
from brain_api.core.ppo_discovery.weeks import weekly_trade_clock
from brain_api.core.prices import repair_ohlc_envelope
from brain_api.news.models import HISTORICAL_PATCHTST_NEWS_REVISION_POLICY
from brain_api.news.patchtst import load_session_sentiment

PREV = Path(__file__).resolve().parents[1] / "ppo_temporal_rank_patchtst7_2026_12_01"
sys.path.insert(0, str(PREV))
from cohort import NEWS_DB, ReadOnlyNews  # noqa: E402
from features import (  # noqa: E402
    apply_channel_scaler,
    fit_channel_scaler,
    normalize_window,
    patchtst_feature_matrix,
    ppo_channels,
)

STUDY = PREV.parent / "ppo_feature_research_2026_11_30"
FIELDS = ["open", "high", "low", "close", "volume"]
N_SYMBOLS = 48
FIRST_TEST_MONDAY = pd.Timestamp("2026-01-05")
MIN_NAMES = 30


@dataclass
class DecisionWeek:
    monday: pd.Timestamp
    friday: pd.Timestamp
    symbols: tuple[str, ...]
    target: np.ndarray
    seven: np.ndarray
    ppo: np.ndarray
    monday_open: dict[str, float]
    friday_close: dict[str, float]
    daily_returns: pd.DataFrame


def _symbols(prices, sessions, covered) -> tuple[str, ...]:
    candidates = []
    for symbol, rows in prices.groupby("symbol", sort=True):
        if symbol not in covered:
            continue
        close = rows.set_index("date")["close"].reindex(sessions).to_numpy(dtype=float)
        finite = np.isfinite(close) & (close > 0)
        if finite.mean() >= 0.9 and finite[:252].mean() > 0.8:
            candidates.append(symbol)
    step = max(1, len(candidates) // N_SYMBOLS)
    return tuple(candidates[::step][:N_SYMBOLS])


def load_weeks() -> tuple[list[DecisionWeek], list[DecisionWeek], list[DecisionWeek]]:
    sys.path.insert(0, str(STUDY))
    from data import load_archive

    from cohort import _news_symbols

    prices, sessions, _audit = load_archive()
    symbols = _symbols(prices, sessions, _news_symbols(NEWS_DB))
    frames = {}
    for symbol in symbols:
        rows = prices.loc[prices.symbol == symbol]
        frame = rows.set_index("date")[FIELDS].reindex(sessions)
        valid = frame[FIELDS[:4]].gt(0).all(axis=1) & frame.volume.ge(0)
        frame.loc[~valid, FIELDS] = np.nan
        frames[symbol] = repair_ohlc_envelope(frame)
    calendar = xcals.get_calendar(
        "XNYS",
        start=str(sessions[0].date() - timedelta(days=7)),
        end=str(sessions[-1].date() + timedelta(days=7)),
    )
    closes = calendar.schedule.loc[sessions, "close"].copy()
    closes.index = closes.index.tz_localize(None)
    sentiment = load_session_sentiment(
        ReadOnlyNews(NEWS_DB),
        symbols,
        closes,
        revision_policy=HISTORICAL_PATCHTST_NEWS_REVISION_POLICY,
    ).reindex(sessions)
    named = {
        symbol: patchtst_feature_matrix(frames[symbol], sentiment[symbol])
        for symbol in symbols
    }
    channels = {symbol: ppo_channels(frames[symbol]) for symbol in symbols}
    close = np.column_stack(
        [frames[symbol]["close"].to_numpy(dtype=float) for symbol in symbols]
    )
    clock = weekly_trade_clock(date(2022, 1, 1), sessions[-1].date())
    drafted = []
    for cutoff, start, end in zip(
        clock.transition_actor_cutoffs,
        clock.transition_start_sessions,
        clock.rebalance_sessions[1:],
        strict=True,
    ):
        anchor = int(sessions.searchsorted(cutoff, side="right") - 1)
        start_index = int(sessions.get_indexer([start])[0])
        end_index = int(sessions.get_indexer([end])[0])
        friday_index = end_index - 1
        if anchor < ENCODER_SESSIONS + 252 or not anchor < start_index < end_index:
            continue
        if sessions[friday_index].dayofweek != 4:
            continue
        window = slice(anchor - ENCODER_SESSIONS + 1, anchor + 1)
        monday_open = {}
        friday_close = {}
        kept = []
        for position, symbol in enumerate(symbols):
            entry = float(frames[symbol]["open"].iloc[start_index])
            friday = float(frames[symbol]["close"].iloc[friday_index])
            if np.isfinite(entry) and np.isfinite(friday) and min(entry, friday) > 0:
                monday_open[symbol] = entry
                friday_close[symbol] = friday
            seven = normalize_window(named[symbol][window])
            ppo = channels[symbol][window]
            history = close[anchor - 252 : anchor + 1, position]
            if (
                symbol not in monday_open
                or seven is None
                or not np.isfinite(ppo).all()
                or not np.isfinite(history).all()
                or np.any(history <= 0)
            ):
                continue
            kept.append((symbol, seven, ppo, entry, friday, history))
        if len(kept) < MIN_NAMES:
            continue
        names = tuple(item[0] for item in kept)
        opens = np.array([item[3] for item in kept], dtype=np.float64)
        fridays = np.array([item[4] for item in kept], dtype=np.float64)
        drafted.append(
            DecisionWeek(
                pd.Timestamp(start),
                pd.Timestamp(sessions[friday_index]),
                names,
                np.log(fridays / opens),
                np.stack([item[1] for item in kept]).astype(np.float32),
                np.stack([item[2] for item in kept]).astype(np.float64),
                monday_open,
                friday_close,
                pd.DataFrame(
                    {item[0]: np.diff(item[5]) / item[5][:-1] for item in kept},
                    index=sessions[anchor - 251 : anchor + 1],
                ),
            )
        )
    train = [week for week in drafted if week.monday.year in (2022, 2023, 2024)]
    validation = [week for week in drafted if week.monday.year == 2025]
    test = [week for week in drafted if week.monday >= FIRST_TEST_MONDAY]
    if min(len(train), len(validation), len(test)) < 8:
        raise ValueError(
            f"short folds train={len(train)} validation={len(validation)} test={len(test)}"
        )
    mean, scale = fit_channel_scaler([week.ppo for week in train])
    for week in drafted:
        week.ppo = apply_channel_scaler(week.ppo, mean, scale)
    return train, validation, test
