"""Which of the 28 stock-level inputs still agrees with next-week rank.

The count is the union of the PPO feature study's per-stock inputs and the
weekly PatchTST levels. Twenty are price or risk. Eight are Monday-window
news. Overnight gap is omitted because it equals close-to-close return minus
the open-to-close return. Current weight, cash, and market-wide inputs are
omitted because they do not vary across names inside a week, so they cannot
explain a cross-sectional rank.

Every column is z-scored inside its week before Spearman, the standardized
coefficient, and the Type II ANOVA.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from brain_api.core.ppo_discovery.news_adapter import load_historical_ppo_news_features
from brain_api.news.errors import NewsCoverageMissing
from brain_api.news.store import NewsStore

from diagnostics import assess_features
from features import leave_one_out_beta

STUDY = Path(__file__).resolve().parents[1] / "ppo_feature_research_2026_11_30"
ROOT = Path(__file__).resolve().parent
NEWS_DB = (
    Path(__file__).resolve().parents[2]
    / "brain_api"
    / "data"
    / "news"
    / "news_v1.duckdb"
)

CANDIDATES = (
    "close_return",
    "intraday_range",
    "intraday_return",
    "volume_change",
    "relative_volume",
    "log_dollar_volume",
    "momentum_20d",
    "volatility_20d",
    "drawdown_63d",
    "downside_volatility_20d",
    "momentum_5d",
    "momentum_12_1",
    "volatility_63d",
    "illiquidity_20d",
    "universe_beta_126d",
    "universe_correlation_126d",
    "close",
    "volume",
    "momentum_20d_simple",
    "relative_volume_20d",
    "news_sentiment_rank",
    "raw_news_sentiment",
    "log_article_count",
    "news_recency",
    "news_dispersion",
    "news_confidence",
    "log_source_count",
    "has_news",
)
CHANNEL = {
    "close_return": 0,
    "intraday_range": 1,
    "intraday_return": 2,
    "volume_change": 3,
    "relative_volume": 5,
    "log_dollar_volume": 6,
    "momentum_20d": 7,
    "volatility_20d": 8,
    "drawdown_63d": 9,
    "downside_volatility_20d": 10,
}
SIGNAL = {
    "momentum_5d": 0,
    "momentum_12_1": 2,
    "volatility_63d": 4,
    "illiquidity_20d": 9,
}


class ReadOnlyNewsStore(NewsStore):
    def __init__(self, path: Path) -> None:
        self.db_path = path

    def _connect(self):
        return duckdb.connect(str(self.db_path), read_only=True)


def _levels(symbols, sessions):
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    from data import load_archive

    prices, archive_sessions, _audit = load_archive()
    if not archive_sessions.equals(sessions):
        raise ValueError("price sessions do not match the evidence calendar")
    close = np.full((len(sessions), len(symbols)), np.nan)
    volume = np.full_like(close, np.nan)
    lookup = {symbol: index for index, symbol in enumerate(symbols)}
    for symbol, rows in prices.groupby("symbol", sort=False):
        if symbol not in lookup:
            continue
        frame = rows.drop_duplicates("date").set_index("date")
        aligned = frame.reindex(sessions)
        column = lookup[symbol]
        close[:, column] = aligned["close"].to_numpy(dtype=float)
        volume[:, column] = aligned["volume"].to_numpy(dtype=float)
    ratio = np.full_like(volume, np.nan)
    for end in range(20, len(sessions)):
        window = volume[end - 20 : end]
        median = np.nanmedian(window, axis=0)
        current = volume[end]
        usable = (
            np.isfinite(current) & np.isfinite(median) & (median > 0) & (current > 0)
        )
        ratio[end, usable] = current[usable] / median[usable]
    return close, volume, ratio


def _news(evidence, weeks, symbols):
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    chosen = [
        index for index, symbol in enumerate(evidence.symbols) if symbol in symbols
    ]
    if len(chosen) != len(symbols):
        missing = set(symbols) - set(evidence.symbols)
        raise ValueError(f"symbols missing from the price evidence: {sorted(missing)}")
    cutoffs = [week.cutoff.tz_localize("UTC").to_pydatetime() for week in weeks]
    store = ReadOnlyNewsStore(NEWS_DB)
    loaded = load_historical_ppo_news_features(cutoffs, symbols, store=store)
    rows = []
    for week, cutoff in zip(weeks, cutoffs, strict=True):
        eligible = np.flatnonzero(week.eligible)
        eligible = np.intersect1d(eligible, np.asarray(chosen), assume_unique=False)
        names = [evidence.symbols[index] for index in eligible]
        packed = [loaded[cutoff][name] for name in names]
        sentiment = np.array([row.raw_sentiment for row in packed], dtype=float)
        ranks = (rankdata(sentiment, method="average") - 1) / (len(sentiment) - 1)
        news = np.column_stack(
            [
                ranks,
                sentiment,
                [row.log1p_article_count for row in packed],
                [row.news_recency for row in packed],
                [row.sentiment_dispersion for row in packed],
                [row.average_confidence for row in packed],
                np.log1p([row.unique_source_count for row in packed]),
                [row.has_news for row in packed],
            ]
        )
        rows.append((week, eligible, news))
    return rows


def _price_block(evidence, week, eligible, close, volume, ratio):
    beta, corr = leave_one_out_beta(
        evidence.daily[week.anchor - 125 : week.anchor + 1, eligible, 0]
    )
    latest = evidence.daily[week.anchor, eligible]
    signals = week.signals[eligible]
    simple = np.expm1(latest[:, CHANNEL["momentum_20d"]])
    columns = [
        latest[:, CHANNEL[name]]
        for name in (
            "close_return",
            "intraday_range",
            "intraday_return",
            "volume_change",
            "relative_volume",
            "log_dollar_volume",
            "momentum_20d",
            "volatility_20d",
            "drawdown_63d",
            "downside_volatility_20d",
        )
    ]
    columns.extend(signals[:, SIGNAL[name]] for name in SIGNAL)
    columns.extend(
        [
            beta,
            corr,
            close[week.anchor, eligible],
            volume[week.anchor, eligible],
            simple,
            ratio[week.anchor, eligible],
        ]
    )
    return np.column_stack(columns)


def training_rows(evidence, weeks, close, volume, ratio, symbols):
    raw, target = [], []
    dropped = 0
    kept = 0
    for week, eligible, news in _news(evidence, weeks, symbols):
        prices = _price_block(evidence, week, eligible, close, volume, ratio)
        block = np.column_stack([prices, news])
        finite = np.isfinite(block).all(axis=1)
        outcome = np.log1p(week.returns[eligible])
        finite &= np.isfinite(outcome)
        dropped += int((~finite).sum())
        if finite.sum() < 3:
            continue
        raw.append(block[finite])
        target.append(outcome[finite])
        kept += int(finite.sum())
    if len(raw) < 2:
        raise ValueError("fewer than two weeks have complete 28-feature rows")
    return (
        raw,
        target,
        {"rows": kept, "dropped_incomplete_rows": dropped, "weeks": len(raw)},
    )


def run(symbols: tuple[str, ...] | None = None) -> dict:
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    from data import load_evidence, split

    if len(CANDIDATES) != 28:
        raise RuntimeError(f"expected 28 candidates, found {len(CANDIDATES)}")
    print("loading price evidence", flush=True)
    evidence = load_evidence()
    train, _validation, _test = split(evidence.weeks)
    sessions = _sessions(evidence)
    close, volume, ratio = _levels(evidence.symbols, sessions)
    roster = symbols or evidence.symbols
    while True:
        print(f"train weeks={len(train)} symbols={len(roster)}", flush=True)
        try:
            raw, target, coverage = training_rows(
                evidence, train, close, volume, ratio, roster
            )
            break
        except NewsCoverageMissing:
            if symbols is not None or roster is not evidence.symbols:
                raise
            saved = tuple(json.loads((ROOT / "results.json").read_text())["symbols"])
            print(
                f"full roster is missing news coverage; retrying {len(saved)} covered names",
                flush=True,
            )
            roster = saved
    names = CANDIDATES
    separated = []
    while True:
        try:
            assessment = assess_features(raw, target, names)
            break
        except ValueError as exc:
            if "rank deficient" not in str(exc) or len(names) < 3:
                raise
            dropped = _most_overlapping(raw, names)
            print(f"not separately identified: {dropped}", flush=True)
            separated.append(dropped)
            keep = [index for index, name in enumerate(names) if name != dropped]
            names = tuple(name for name in names if name != dropped)
            raw = [block[:, keep] for block in raw]
    survivors = [name for name in names if assessment.holm_p[name] < 0.05]
    payload = {
        "candidates": list(CANDIDATES),
        "removed_as_not_separately_identified": separated,
        "omitted": {
            "overnight_gap": "equals close_return minus intraday_return",
            "current_weight_and_cash": "depend on the book, not the forecast",
            "market_wide_inputs": "constant inside a week, so they cannot rank names",
        },
        "coverage": coverage,
        "symbols": len(roster),
        "holm_survivors": survivors,
        "assessment": assessment.as_dict(),
    }
    (ROOT / "feature_survival.json").write_text(json.dumps(payload, indent=2) + "\n")
    table = pd.DataFrame(
        {
            "feature": list(names),
            "mean_weekly_spearman": [
                assessment.mean_weekly_spearman[name] for name in names
            ],
            "coefficient": [assessment.coefficient[name] for name in names],
            "standard_error": [assessment.standard_error[name] for name in names],
            "anova_p": [assessment.anova_p[name] for name in names],
            "holm_p": [assessment.holm_p[name] for name in names],
            "survives": [name in survivors for name in names],
        }
    ).sort_values("holm_p")
    table.to_csv(ROOT / "feature_survival.csv", index=False)
    print(table.to_string(index=False), flush=True)
    print(f"survivors={survivors or 'none'}", flush=True)
    return payload


def _most_overlapping(raw, names: tuple[str, ...]) -> str:
    stacked = np.concatenate([_z(block) for block in raw])
    correlation = np.corrcoef(stacked, rowvar=False)
    np.fill_diagonal(correlation, 0)
    left, right = np.unravel_index(np.nanargmax(np.abs(correlation)), correlation.shape)
    return names[int(max(left, right))]


def _z(block: np.ndarray) -> np.ndarray:
    scale = block.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1)
    return (block - block.mean(axis=0)) / scale


def _sessions(evidence):
    if str(STUDY) not in sys.path:
        sys.path.insert(0, str(STUDY))
    from data import load_archive

    _prices, sessions, _audit = load_archive()
    if evidence.daily.shape[0] != len(sessions):
        raise ValueError("evidence length does not match the session calendar")
    return sessions


if __name__ == "__main__":
    run()
