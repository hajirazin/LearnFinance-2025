"""Small point-in-time cohort for the temporal ranking comparison.

Prices come from the existing adjusted archive. News sentiment is read
with the historical PatchTST query and is never written back. A name
enters a week only when the PPO window and all seven normalized
PatchTST channels are finite.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import duckdb
import exchange_calendars as xcals
import numpy as np
import pandas as pd

from brain_api.core.ppo_discovery.config import ENCODER_SESSIONS
from brain_api.core.ppo_discovery.weeks import weekly_trade_clock
from brain_api.core.prices import repair_ohlc_envelope
from brain_api.news.models import (
    HISTORICAL_PATCHTST_NEWS_REVISION_POLICY,
    NEWS_PROVIDER,
    NEWS_SCHEMA_VERSION,
    NEWS_SENTIMENT_MODEL,
    NEWS_SENTIMENT_REVISION,
)
from brain_api.news.patchtst import load_session_sentiment

from features import (
    PATCHTST_FEATURES,
    SURVIVOR_FEATURES,
    apply_channel_scaler,
    daily_beta,
    fit_channel_scaler,
    normalize_window,
    patchtst_feature_matrix,
    ppo_channels,
    survivor_name_features,
)

STUDY = Path(__file__).resolve().parents[1] / "ppo_feature_research_2026_11_30"
NEWS_DB = (
    Path(__file__).resolve().parents[2]
    / "brain_api"
    / "data"
    / "news"
    / "news_v1.duckdb"
)
FIELDS = ["open", "high", "low", "close", "volume"]
N_SYMBOLS = 36
MAX_TRAIN_WEEKS = 80
MAX_VALIDATION_WEEKS = 24
MAX_TEST_WEEKS = 24
MIN_NAMES = 15


@dataclass
class WeekSample:
    start: pd.Timestamp
    target: np.ndarray
    ppo: np.ndarray
    seven: np.ndarray
    latest_seven: np.ndarray
    survivors: np.ndarray


@dataclass
class Cohort:
    symbols: tuple[str, ...]
    train: list[WeekSample]
    validation: list[WeekSample]
    test: list[WeekSample]
    ppo_mean: np.ndarray
    ppo_scale: np.ndarray
    news_cells: int
    news_missing: int
    archive: dict


class ReadOnlyNews:
    """Expose the production sentiment query without opening a writable store."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self):
        return duckdb.connect(str(self.path), read_only=True)


def _thin(weeks: list[WeekSample], cap: int) -> list[WeekSample]:
    if len(weeks) <= cap:
        return weeks
    chosen = np.linspace(0, len(weeks) - 1, cap)
    indices = list(dict.fromkeys(int(round(value)) for value in chosen))
    return [weeks[index] for index in indices]


def _news_symbols(path: Path) -> set[str]:
    with duckdb.connect(str(path), read_only=True) as con:
        rows = con.execute(
            """
            SELECT DISTINCT symbol FROM news_coverage
            WHERE provider = ? AND schema_version = ? AND sentiment_model = ?
              AND sentiment_model_revision = ? AND status IN ('complete', 'verified_empty')
            """,
            [
                NEWS_PROVIDER,
                NEWS_SCHEMA_VERSION,
                NEWS_SENTIMENT_MODEL,
                NEWS_SENTIMENT_REVISION,
            ],
        ).fetchall()
    return {row[0] for row in rows}


def _prepare_frames(prices: pd.DataFrame, symbols: tuple[str, ...], sessions):
    frames = {}
    for symbol in symbols:
        rows = prices.loc[prices.symbol == symbol]
        frame = rows.set_index("date")[FIELDS].reindex(sessions)
        valid = frame[FIELDS[:4]].gt(0).all(axis=1) & frame.volume.ge(0)
        frame.loc[~valid, FIELDS] = np.nan
        frames[symbol] = repair_ohlc_envelope(frame)
    return frames


def _choose_symbols(
    prices: pd.DataFrame, sessions, covered: set[str]
) -> tuple[str, ...]:
    candidates = []
    for symbol, rows in prices.groupby("symbol", sort=True):
        if symbol not in covered:
            continue
        close = rows.set_index("date")["close"].reindex(sessions)
        finite = np.isfinite(close.to_numpy(dtype=float)) & (
            close.to_numpy(dtype=float) > 0
        )
        if finite.mean() >= 0.9 and finite[:252].mean() > 0.8:
            candidates.append(symbol)
    if len(candidates) < N_SYMBOLS:
        raise ValueError(
            f"only {len(candidates)} symbols have prices and news coverage"
        )
    step = max(1, len(candidates) // N_SYMBOLS)
    return tuple(candidates[::step][:N_SYMBOLS])


def load_cohort() -> Cohort:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    from data import load_archive

    prices, sessions, audit = load_archive()
    covered = _news_symbols(NEWS_DB)
    symbols = _choose_symbols(prices, sessions, covered)
    frames = _prepare_frames(prices, symbols, sessions)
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
    )
    sentiment = sentiment.reindex(sessions)
    panels = {
        symbol: (
            ppo_channels(frames[symbol]),
            patchtst_feature_matrix(frames[symbol], sentiment[symbol]),
            frames[symbol]["open"].to_numpy(dtype=np.float64),
            survivor_name_features(frames[symbol]),
        )
        for symbol in symbols
    }
    betas = daily_beta(np.column_stack([panels[symbol][3][:, 0] for symbol in symbols]))
    clock = weekly_trade_clock(date(2018, 1, 1), sessions[-1].date())
    raw_weeks: list[tuple[pd.Timestamp, pd.Timestamp, dict]] = []
    for cutoff, start, end in zip(
        clock.transition_actor_cutoffs,
        clock.transition_start_sessions,
        clock.rebalance_sessions[1:],
        strict=True,
    ):
        anchor = int(sessions.searchsorted(cutoff, side="right") - 1)
        start_index = int(sessions.get_indexer([start])[0])
        end_index = int(sessions.get_indexer([end])[0])
        if anchor < ENCODER_SESSIONS or not anchor < start_index < end_index:
            continue
        raw_weeks.append(
            (start, end, {"anchor": anchor, "start": start_index, "end": end_index})
        )
    return _assemble(symbols, panels, raw_weeks, sentiment, audit, betas)


def _assemble(symbols, panels, raw_weeks, sentiment, audit, betas) -> Cohort:
    drafted = []
    news_values = sentiment[list(symbols)].to_numpy(dtype=float)
    for start, _end, location in raw_weeks:
        ppo_rows, seven_rows, latest_rows, survivor_rows, targets = [], [], [], [], []
        for position, symbol in enumerate(symbols):
            channels, features, opening, named = panels[symbol]
            anchor = location["anchor"]
            window = slice(anchor - ENCODER_SESSIONS + 1, anchor + 1)
            ppo_window = channels[window]
            normalized = normalize_window(features[window])
            survivors = normalize_window(
                np.column_stack([named[window], betas[window, position]])
            )
            entry, exit_open = opening[location["start"]], opening[location["end"]]
            if (
                normalized is None
                or survivors is None
                or not np.isfinite(ppo_window).all()
                or not np.isfinite([entry, exit_open]).all()
                or entry <= 0
                or exit_open <= 0
            ):
                continue
            ppo_rows.append(ppo_window)
            seven_rows.append(normalized)
            latest_rows.append(features[anchor])
            survivor_rows.append(survivors)
            targets.append(np.log(exit_open / entry))
        if len(targets) < MIN_NAMES:
            continue
        drafted.append(
            (
                start,
                np.asarray(targets, dtype=np.float64),
                np.stack(ppo_rows),
                np.stack(seven_rows).astype(np.float32),
                np.stack(latest_rows).astype(np.float64),
                np.stack(survivor_rows).astype(np.float32),
            )
        )
    train_end, validation_end = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")
    groups = {"train": [], "validation": [], "test": []}
    for start, target, ppo, seven, latest, survivors in drafted:
        key = (
            "train"
            if start < train_end
            else "validation"
            if start < validation_end
            else "test"
        )
        groups[key].append(WeekSample(start, target, ppo, seven, latest, survivors))
    groups = {
        "train": _thin(groups["train"], MAX_TRAIN_WEEKS),
        "validation": _thin(groups["validation"], MAX_VALIDATION_WEEKS),
        "test": _thin(groups["test"], MAX_TEST_WEEKS),
    }
    if min(len(group) for group in groups.values()) < 8:
        raise ValueError("a fold has fewer than eight usable weeks")
    mean, scale = fit_channel_scaler([week.ppo for week in groups["train"]])
    for group in groups.values():
        for week in group:
            week.ppo = apply_channel_scaler(week.ppo, mean, scale)
    missing = int(np.isnan(news_values).sum())
    return Cohort(
        symbols,
        groups["train"],
        groups["validation"],
        groups["test"],
        mean,
        scale,
        int(news_values.size),
        missing,
        audit,
    )


def feature_names() -> tuple[str, ...]:
    return PATCHTST_FEATURES


def survivor_names() -> tuple[str, ...]:
    return SURVIVOR_FEATURES
