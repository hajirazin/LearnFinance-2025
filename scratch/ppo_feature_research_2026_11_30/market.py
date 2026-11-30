"""Causal PPO regime features and a matched SPY benchmark."""

import tempfile

import numpy as np
import pandas as pd

from brain_api.core.ppo_discovery.regime import (
    fit_ppo_regime_hmm,
    weekly_regime_probabilities,
)

from data import ROOT

REGIME = ("p_calm", "p_stress", "spy_return_20d", "vix_level", "vix_change_5d")


def market_features(train, weeks):
    bars = pd.read_csv(ROOT / "benchmark_ohlcv.csv", parse_dates=["date"])
    bars.columns = bars.columns.str.lower()
    prices = {
        symbol: frame.set_index("date").dropna(subset=["close"]).sort_index()
        for symbol, frame in bars.groupby("symbol")
    }
    start_date = prices["SPY"].index[0].date()
    first_fold_cutoff = train[-1].cutoff.date()
    hmm = fit_ppo_regime_hmm(prices, start_date=start_date, cutoff=first_fold_cutoff)
    regimes = weekly_regime_probabilities(
        hmm,
        prices,
        start_date=start_date,
        completed_through=weeks[-1].cutoff.date(),
        weekly_cutoffs=[w.cutoff.date() for w in weeks],
    )
    spy = prices["SPY"]
    vix = prices["^VIX"]
    rows = []
    for w in weeks:
        price_history = spy.loc[: w.cutoff, "close"]
        vix_history = vix.loc[: w.cutoff, "close"]
        rows.append(
            [
                *regimes[w.cutoff.date()],
                price_history.iloc[-1] / price_history.iloc[-21] - 1,
                np.log(vix_history.iloc[-1]),
                np.log(vix_history.iloc[-1] / vix_history.iloc[-6]),
            ]
        )
    benchmark = np.array(
        [np.log(spy.at[w.end, "open"] / spy.at[w.start, "open"]) for w in weeks]
    )
    return np.array(rows), benchmark, first_fold_cutoff.isoformat()


def download_archive():
    """Recreate the public benchmark input with the range used in the study."""
    import yfinance as yf

    with tempfile.TemporaryDirectory(prefix="ppo-market-cache-") as cache:
        yf.set_tz_cache_location(cache)
        data = yf.download(
            ["SPY", "^VIX"],
            start="2016-01-01",
            end="2026-10-03",
            auto_adjust=True,
            progress=False,
            timeout=15,
            threads=False,
        )
    if data.empty or data["Close"].notna().sum().min() < 2500:
        raise ValueError("missing SPY or VIX history")
    data.stack(level="Ticker", future_stack=True).rename_axis(
        ["date", "symbol"]
    ).reset_index().to_csv(ROOT / "benchmark_ohlcv.csv", index=False)


if __name__ == "__main__":
    download_archive()
