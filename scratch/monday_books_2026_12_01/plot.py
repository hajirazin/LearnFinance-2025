"""Research charts in the weekly performance style, with ending value on top."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT.parent / "ppo_feature_research_2026_11_30" / "benchmark_ohlcv.csv"
START = pd.Timestamp("2026-01-05")
GRID = "#EDF1F3"
MODELS = (
    ("patchtst", "PatchTST", "#003D4F", "-"),
    ("lstm", "LSTM", "#2F6B3A", "-"),
    ("temporal", "PPO temporal", "#CC850A", "-"),
    ("SPY", "SPY", "#F2617A", "--"),
)


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 11,
            "text.color": "#000000",
            "axes.labelcolor": "#000000",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": GRID,
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "savefig.facecolor": "#FFFFFF",
            "svg.fonttype": "none",
            "text.parse_math": False,
        }
    )


def spy_friday_value(fridays: pd.DatetimeIndex, capital: float = 10_000.0) -> pd.Series:
    """Buy SPY at the 5 January 2026 open and mark it on each book Friday."""
    frame = pd.read_csv(BENCHMARK, parse_dates=["date"])
    spy = frame.loc[frame["symbol"].eq("SPY")].set_index("date").sort_index()
    if spy.index.has_duplicates:
        raise ValueError("SPY benchmark has duplicate dates")
    start_open = float(spy.loc[START, "Open"])
    closes = spy["Close"].reindex(fridays)
    if start_open <= 0 or not closes.notna().all() or not (closes > 0).all():
        raise ValueError("SPY is missing an open or a Friday close used by the books")
    return capital * closes / start_open


def wealth_frame(returns: pd.DataFrame, suffix: str) -> pd.DataFrame:
    fridays = pd.to_datetime(returns["friday"])
    columns = {}
    for key, _label, _color, _style in MODELS:
        if key == "SPY":
            values = spy_friday_value(pd.DatetimeIndex(fridays)).to_numpy()
        else:
            values = (1 + returns[f"{key}_{suffix}"]).cumprod().to_numpy() * 10_000
        columns[key] = values
    frame = pd.DataFrame(columns, index=fridays)
    start = pd.DataFrame({key: [10_000.0] for key, *_rest in MODELS}, index=[START])
    return pd.concat([start, frame])


def draw_wealth(nav: pd.DataFrame, title: str, note: str, stem: str) -> None:
    set_style()
    fig, (ax, drawdown) = plt.subplots(
        2, 1, figsize=(16, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.76, bottom=0.18, hspace=0.20)
    fig.text(0.08, 0.95, title, fontsize=26, fontweight="bold")
    fig.text(
        0.08,
        0.911,
        "January 5 to September 25, 2026   |   $10,000 start   |   Same top 25, hold through rank 35   |   Zero trading costs",
        fontsize=12,
    )
    for index, (key, label, color, _style) in enumerate(MODELS):
        ending = float(nav[key].iloc[-1])
        total = ending / 10_000 - 1
        x = 0.08 + index * 0.22
        fig.text(x, 0.861, label, fontsize=12)
        fig.text(
            x,
            0.820,
            f"${ending:,.0f}   {total:+.1%}",
            fontsize=18,
            fontweight="bold",
            color=color,
        )
    for key, label, color, style in MODELS:
        curve = nav[key].to_numpy()
        ax.plot(
            nav.index, curve, label=label, color=color, linestyle=style, linewidth=2.4
        )
        ax.plot(
            nav.index[-1],
            curve[-1],
            marker="D",
            markersize=6,
            markerfacecolor="#FFFFFF",
            markeredgecolor=color,
            linestyle="none",
        )
        drawdown.plot(
            nav.index,
            curve / pd.Series(curve).cummax().to_numpy() - 1,
            color=color,
            linestyle=style,
            linewidth=1.8,
        )
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"${value:,.0f}"))
    ax.set_ylabel("Portfolio value (USD)")
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=10)
    ax.axhline(10_000, color=GRID, linewidth=1, zorder=0)
    drawdown.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    drawdown.set_ylabel("Drawdown\n(weekly marks)")
    drawdown.xaxis.set_major_locator(mdates.MonthLocator())
    drawdown.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for axis in (ax, drawdown):
        axis.grid(axis="y", color=GRID, linewidth=1)
    notes = [
        "Each book starts at the January 5 open. Later Mondays mark the existing shares, then rebalance with that amount.",
        note,
        "SPY is buy-and-hold from the January 5 open, marked on the same Fridays. No fees, cash interest, or added capital.",
        "48-name research cohort. The three scores use one selection rule and one weighting rule. Gross of commissions.",
    ]
    for y, line in zip((0.125, 0.097, 0.069, 0.041), notes, strict=True):
        fig.text(0.08, y, line, fontsize=10)
    fig.savefig(ROOT / f"{stem}.png", dpi=180)
    fig.savefig(ROOT / f"{stem}.svg")
    plt.close(fig)


def draw_rank(rank: pd.DataFrame) -> None:
    set_style()
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.subplots_adjust(left=0.08, right=0.96, top=0.78, bottom=0.16)
    fig.text(0.08, 0.94, "2026 cumulative rank IC", fontsize=26, fontweight="bold")
    fig.text(
        0.08,
        0.895,
        "Same 2026 weeks as the books   |   Higher is better   |   Checkpoint was chosen on 2025",
        fontsize=12,
    )
    colors = {"patchtst": "#003D4F", "lstm": "#2F6B3A", "temporal": "#CC850A"}
    labels = {"patchtst": "PatchTST", "lstm": "LSTM", "temporal": "PPO temporal"}
    dates = pd.to_datetime(rank["friday"])
    for index, name in enumerate(("patchtst", "lstm", "temporal")):
        cumulative = rank[name].cumsum()
        mean = float(rank[name].mean())
        color = colors[name]
        x = 0.08 + index * 0.22
        fig.text(x, 0.845, labels[name], fontsize=12)
        fig.text(
            x,
            0.800,
            f"{cumulative.iloc[-1]:+.2f}   mean {mean:+.3f}",
            fontsize=18,
            fontweight="bold",
            color=color,
        )
        ax.plot(dates, cumulative, label=labels[name], color=color, linewidth=2.4)
    ax.axhline(0, color=GRID, linewidth=1)
    ax.set_ylabel("Cumulative weekly Spearman rank IC")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    fig.text(
        0.08,
        0.04,
        "The number on top is the sum of weekly rank IC, then the average week. Validation preferred the temporal encoder; 2026 preferred PatchTST.",
        fontsize=10,
    )
    fig.savefig(ROOT / "rank_ic.png", dpi=180)
    fig.savefig(ROOT / "rank_ic.svg")
    plt.close(fig)


def main() -> None:
    returns = pd.read_csv(ROOT / "weekly_returns.csv")
    for suffix, title, note, stem in (
        (
            "equal",
            "Same top-25 book, equal weight",
            "Equal weight. The only difference among the three lines is which model ranked the names.",
            "nav_equal",
        ),
        (
            "hrp",
            "Same top-25 book, HRP",
            "HRP on the prior 252 daily returns. The only difference among the three lines is which model ranked the names.",
            "nav_hrp",
        ),
    ):
        nav = wealth_frame(returns, suffix)
        if not (nav.iloc[0] == 10_000).all():
            raise ValueError("every line must start at 10,000")
        draw_wealth(nav, title, note, stem)
        print(suffix)
        print(nav.iloc[-1].round(2).to_string())
    draw_rank(pd.read_csv(ROOT / "rank_ic_weekly.csv"))


if __name__ == "__main__":
    main()
