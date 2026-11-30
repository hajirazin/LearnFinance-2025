"""Render coefficient, feature-correlation and matched-refit study graphs."""

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
INK = "#152735"
MUTED = "#4a5f6d"
GRID = "#dce5e9"
BLUE = "#185786"
GREEN = "#0a735f"
ORANGE = "#b3562e"
DIVERGING = LinearSegmentedColormap.from_list(
    "rank_correlation", ["#184d78", "#f8fafb", "#a84427"]
)
LABELS = {
    "close_return": "Close-to-close return",
    "intraday_range": "Intraday high–low range",
    "intraday_return": "Open-to-close return",
    "volume_change": "Volume change",
    "overnight_gap": "Overnight gap (derived)",
    "relative_volume": "Relative volume",
    "log_dollar_volume": "Log dollar volume",
    "momentum_5d": "Momentum · 5d",
    "momentum_20d": "Momentum · 20d",
    "momentum_12_1": "Momentum · 12–1m",
    "volatility_20d": "Volatility · 20d",
    "volatility_63d": "Volatility · 63d",
    "drawdown_63d": "Drawdown · 63d",
    "downside_volatility_20d": "Downside volatility · 20d",
    "illiquidity_20d": "Illiquidity · 20d",
    "universe_beta_126d": "Universe beta · 126d",
    "universe_correlation_126d": "Universe correlation · 126d",
    "news_sentiment_rank": "Sentiment rank",
    "raw_news_sentiment": "Raw sentiment",
    "log_article_count": "Log article count",
    "news_recency": "News recency",
    "news_dispersion": "Sentiment dispersion",
    "news_confidence": "Sentiment confidence",
    "log_news_source_count": "Log source count",
    "has_news": "News presence",
    "up_fraction_20d": "Fraction with positive 20d momentum",
    "median_volatility_20d": "Median stock volatility · 20d",
    "median_momentum_20d": "Median stock momentum · 20d",
    "median_raw_news_sentiment": "Median raw sentiment",
    "fraction_with_news": "Fraction with news",
    "p_calm": "HMM calm probability",
    "p_stress": "HMM stress probability",
    "spy_return_20d": "SPY return · 20d",
    "vix_level": "Log VIX level",
    "vix_change_5d": "VIX change · 5d",
}


def read(name):
    return json.loads((ROOT / f"{name}.json").read_text())


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=165, facecolor="white")
    plt.close(fig)


def pair_matrix(keys, rows):
    positions = {key: i for i, key in enumerate(keys)}
    values = np.full((len(keys), len(keys)), np.nan)
    np.fill_diagonal(values, 1)
    for pair in rows:
        i, j = positions[pair["first"]], positions[pair["second"]]
        values[i, j] = values[j, i] = pair["rho"]
    if not np.isfinite(values).all():
        raise ValueError("correlation artifact has missing pairs")
    return values


def triangle(ax, keys, values, *, label_at=0, tick_size=9, value_size=8):
    labels = [LABELS[k] for k in keys]
    masked = np.ma.masked_where(np.triu(np.ones(values.shape, dtype=bool), k=1), values)
    heat = ax.imshow(masked, vmin=-1, vmax=1, cmap=DIVERGING, interpolation="none")
    ax.set_xticks(range(len(keys)), labels, rotation=53, ha="right", fontsize=tick_size)
    ax.set_yticks(range(len(keys)), labels, fontsize=tick_size)
    ax.tick_params(length=0, pad=4)
    ax.set_xticks(np.arange(-0.5, len(keys), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(keys), 1), minor=True)
    ax.grid(which="minor", color="#e6edef", linewidth=0.45)
    ax.tick_params(which="minor", length=0)
    for i, row in enumerate(values):
        for j, value in enumerate(row[:i]):
            if abs(value) >= label_at:
                label = (
                    f"{value:.4f}" if 0.9995 <= abs(value) < 0.99995 else f"{value:.2f}"
                )
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    color="white" if abs(value) > 0.74 else INK,
                    fontsize=value_size,
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    return heat


def heading(fig, title, subtitle):
    fig.text(0.045, 0.966, title, fontsize=22, weight="bold", color=INK, va="top")
    fig.text(0.045, 0.919, subtitle, fontsize=11, color=MUTED, va="top")


def rank_correlation(ranking):
    keys = ranking["normalization_channels"]
    fig = plt.figure(figsize=(10.5, 8.9))
    heading(
        fig,
        "Temporal ranking inputs",
        "Spearman correlation across sampled training stock-days",
    )
    ax = fig.add_axes([0.235, 0.255, 0.63, 0.61])
    heat = triangle(
        ax, keys, pair_matrix(keys, ranking["diagnostics"]["spearman_pairs"])
    )
    colorbar = fig.colorbar(heat, cax=fig.add_axes([0.88, 0.39, 0.023, 0.37]))
    colorbar.set_label("Spearman ρ")
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    fig.text(
        0.045,
        0.073,
        "Exact identity for log returns   Overnight gap = close-to-close − open-to-close.",
        fontsize=10,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.045,
        0.044,
        "Volatility and downside volatility show the strongest pairwise overlap (ρ = 0.87).",
        fontsize=10,
        color=MUTED,
    )
    save(fig, "temporal_correlation")


def rank_coefficients(ranking):
    keys = ranking["normalization_channels"]
    coefficients = ranking["diagnostics"]["ridge_coefficients_by_zscore"]
    fig, axes = plt.subplots(1, 2, figsize=(11.1, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.245, right=0.965, top=0.815, bottom=0.17, wspace=0.13)
    heading(
        fig,
        "Which inputs the Ridge diagnostic leaned on",
        "Weekly open-to-open log-return target · L2 penalty α = 100 · Training fold only",
    )
    for ax, window in zip(axes, (5, 20), strict=True):
        values = [coefficients[f"{key}_{window}"] * 100 for key in keys]
        colors = [
            "#9baab2" if key == "overnight_gap" else BLUE if value < 0 else ORANGE
            for key, value in zip(keys, values, strict=True)
        ]
        ax.barh(range(len(keys)), values, color=colors, height=0.60, zorder=2)
        ax.axvline(0, color=INK, linewidth=1)
        ax.set_title(
            f"{window}-session average", loc="left", fontsize=12, weight="bold"
        )
        ax.set_yticks(range(len(keys)), [LABELS[key] for key in keys], fontsize=9)
        ax.set_xlim(-1.85, 1.85)
        ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
        ax.set_xlabel("Log-return effect (percentage points)", fontsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.tick_params(length=0, pad=6)
        for i, value in enumerate(values):
            ax.text(
                value + (0.055 if value >= 0 else -0.055),
                i,
                f"{value:+.2f}",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=8,
                color=MUTED,
            )
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].invert_yaxis()
    fig.text(
        0.045,
        0.062,
        "Per +1 training standard deviation of the clipped feature average, with other inputs held fixed.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.035,
        "Bars are fitted coefficients without intervals. Gray marks the derived overnight gap.",
        color=MUTED,
        fontsize=10,
    )
    save(fig, "temporal_ridge_coefficients")


def temporal_target_correlations(evidence, test, keys):
    from analysis_utils import add_holm, paired_blocks, rank_ic
    from data import CHANNELS

    if tuple(keys) != CHANNELS:
        raise ValueError("ranking correlation columns differ from the study inventory")
    by_window = {5: [], 20: []}
    for week in test:
        observed = np.flatnonzero(week.eligible & np.isfinite(week.returns))
        prices = evidence.windows(week, observed)
        label = np.log1p(week.returns[observed])
        for window, rows in by_window.items():
            averages = prices[:, -window:].mean(axis=1)
            rows.append([rank_ic(values, label) for values in averages.T])
    contrasts = {
        f"{key}_{window}": paired_blocks(np.asarray(rows)[:, i])
        for window, rows in by_window.items()
        for i, key in enumerate(keys)
    }
    add_holm(contrasts)
    (FIGURES / "temporal_target_correlations.json").write_text(
        json.dumps(contrasts, indent=2, allow_nan=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 7.0), sharex=True)
    fig.subplots_adjust(left=0.245, right=0.96, top=0.81, bottom=0.16, wspace=0.12)
    heading(
        fig,
        "How each temporal input related to future returns",
        "Mean weekly stock rank correlation against realized open-to-open returns · 90 held-out weeks",
    )
    for ax, window in zip(axes, (5, 20), strict=True):
        rows = [
            (
                LABELS[key] if window == 5 else "",
                contrasts[f"{key}_{window}"],
                "baseline" if key == "overnight_gap" else "main",
            )
            for key in keys
        ]
        ax.set_title(
            f"{window}-session average", loc="left", weight="bold", fontsize=12
        )
        forest(ax, rows, factor=1, xlabel="Mean weekly Spearman rank IC")
    fig.text(
        0.045,
        0.062,
        "One feature at a time. Dots show means and bars show 95% moving-block intervals before adjustment.",
        fontsize=10,
        color=MUTED,
    )
    selected = sum(row["holm_p_8_week"] < 0.05 for row in contrasts.values())
    fig.text(
        0.045,
        0.032,
        f"{selected} of {len(contrasts)} univariate comparisons passed Holm at 5%. "
        "Use matched refits to decide which channels earn their place.",
        fontsize=10,
        color=MUTED,
    )
    save(fig, "temporal_target_correlation")


def global_rank_matrix(keys, train):
    from data import GLOBAL
    from market import REGIME, market_features
    from news import NEWS_GLOBAL

    regime, _, _ = market_features(train, train)
    with np.load(ROOT / "news_cache.npz") as data:
        expected = [str(w.cutoff.date()) for w in train]
        if list(data["dates"][: len(train)]) != expected:
            raise ValueError("news cache and training weeks are misaligned")
        news = data["market"][: len(train)]
    if tuple(keys) != GLOBAL + NEWS_GLOBAL + REGIME:
        raise ValueError("global correlation columns differ from the study inventory")
    market = np.stack([week.market for week in train])
    return spearmanr(np.column_stack([market, news, regime]), axis=0).statistic


def policy_asset_correlation(allocation, verification):
    audit = allocation["normalization_audit"]
    keys = audit["asset_features"]["names"]
    fig = plt.figure(figsize=(13.6, 11.4))
    heading(
        fig,
        "Allocation inputs across stocks",
        "Spearman correlation across training stock-weeks · Cell values shown for |ρ| ≥ 0.65",
    )
    ax = fig.add_axes([0.19, 0.26, 0.718, 0.605])
    heat = triangle(
        ax,
        keys,
        pair_matrix(keys, audit["asset_spearman"]),
        label_at=0.65,
        tick_size=9,
        value_size=7.5,
    )
    # Price and liquidity fields occupy the first 12 positions, then news.
    ax.axhline(11.5, color=INK, linewidth=0.8)
    ax.axvline(11.5, color=INK, linewidth=0.8)
    colorbar = fig.colorbar(heat, cax=fig.add_axes([0.875, 0.425, 0.018, 0.34]))
    colorbar.set_label("Spearman ρ")
    colorbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    conditional = verification["news_overlap"]["correlations"][0]
    fig.text(
        0.045,
        0.092,
        f"Count and recency   ρ = {conditional['all_train_stock_weeks']:.2f} pooled · "
        f"{conditional['weeks_with_news_for_stock']:.2f} among stock-weeks with news",
        color=INK,
        fontsize=11,
        weight="bold",
    )
    fig.text(
        0.045,
        0.064,
        "News presence is exactly recoverable from positive article count. "
        "Policy-dependent weights and latent embeddings are outside the matrix.",
        color=MUTED,
        fontsize=10,
    )
    save(fig, "allocation_asset_correlation")


def policy_global_correlation(allocation, train):
    keys = allocation["normalization_audit"]["global_features"]["names"]
    fig = plt.figure(figsize=(11.5, 8.7))
    heading(
        fig,
        "Allocation inputs across market weeks",
        "Spearman correlation across the 260 training weeks · Stock and cash holdings evolve separately by policy",
    )
    ax = fig.add_axes([0.27, 0.31, 0.58, 0.555])
    heat = triangle(ax, keys, global_rank_matrix(keys, train), tick_size=8.8)
    cbar = fig.colorbar(heat, cax=fig.add_axes([0.83, 0.44, 0.019, 0.33]))
    cbar.set_label("Spearman ρ")
    cbar.set_ticks([-1, -0.5, 0, 0.5, 1])
    fig.text(
        0.045,
        0.063,
        "Correlations describe overlapping market inputs. The portfolio refits test their incremental value.",
        color=MUTED,
        fontsize=10,
    )
    save(fig, "allocation_global_correlation")


def forest(ax, rows, *, factor, xlabel):
    colors = {"main": BLUE, "budget": GREEN, "baseline": MUTED}
    for i, (label, metrics, study) in enumerate(rows):
        mean, lo, hi = (metrics["8"][key] * factor for key in ("mean", "lo", "hi"))
        ax.errorbar(
            mean,
            i,
            xerr=[[mean - lo], [hi - mean]],
            fmt="o",
            color=colors[study],
            capsize=3,
            markersize=5,
            linewidth=1.5,
            zorder=2,
        )
    ax.axvline(0, color=INK, linewidth=1)
    ax.set_yticks(range(len(rows)), [label for label, _, _ in rows], fontsize=9.5)
    ax.set_ylim(len(rows) - 0.42, -0.58)
    ax.set_xlabel(xlabel, color=INK, fontsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)


def refit_results(core, initial, budget, verification):
    rank = core["paired_ic"]
    rank_rows = [
        ("Close only vs four channels", rank["close_only_vs_current"], "main"),
        (
            "Add intraday range to close",
            rank["close_plus_intraday_range_vs_close_only"],
            "main",
        ),
        (
            "Add intraday return to close",
            rank["close_plus_intraday_return_vs_close_only"],
            "main",
        ),
        (
            "Add volume change to close",
            rank["close_plus_volume_change_vs_close_only"],
            "main",
        ),
        (
            "Remove range from four",
            rank["current_minus_intraday_range_vs_current"],
            "main",
        ),
        (
            "Remove intraday return from four",
            rank["current_minus_intraday_return_vs_current"],
            "main",
        ),
        (
            "Remove volume change from four",
            rank["current_minus_volume_change_vs_current"],
            "main",
        ),
    ]
    short = initial["paired_net"]
    longer = budget["paired_net"]
    allocation_rows = [
        ("Broad vs current · first pass", short["full_vs_canonical_inputs"], "main"),
        (
            "Broad vs current · larger budget",
            longer["full_vs_canonical_inputs"],
            "budget",
        ),
        ("Omit all news · first pass", short["full_minus_news_vs_full"], "main"),
        ("Omit all news · larger budget", longer["full_minus_news_vs_full"], "budget"),
        (
            "Omit signed tone · first pass",
            short["full_minus_news_tone_vs_full"],
            "main",
        ),
        (
            "Omit signed tone · larger budget",
            verification["exploratory_no_tone_vs_full_at_larger_budget"],
            "budget",
        ),
        (
            "Learned sizing vs equal weight",
            budget["matched_baskets"]["canonical_inputs_vs_equal"],
            "baseline",
        ),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(12.4, 10.2))
    fig.subplots_adjust(left=0.31, right=0.955, top=0.855, bottom=0.11, hspace=0.56)
    heading(
        fig,
        "What changed when the models were refit",
        "Paired differences on 90 test weeks · Dots show the mean, bars show 95% moving-block intervals",
    )
    axes[0].set_title(
        "Temporal ranking · three seeds", loc="left", weight="bold", fontsize=12
    )
    forest(axes[0], rank_rows, factor=1, xlabel="Change in weekly Spearman rank IC")
    axes[1].set_title(
        "Allocation policy · cost included", loc="left", weight="bold", fontsize=12
    )
    forest(
        axes[1],
        allocation_rows,
        factor=10_000,
        xlabel="Change in weekly net log return (basis points)",
    )
    fig.text(
        0.045,
        0.055,
        "Intervals use eight-week blocks and are unadjusted. "
        "After Holm correction, no ranking comparison passed 5%.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.029,
        "The first-pass broad-policy gain faded at the larger budget. "
        "The larger-budget all-news omission had Holm p = 0.062.",
        color=MUTED,
        fontsize=10,
    )
    save(fig, "paired_refit_results")


def main():
    from data import load_evidence, split

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK}
    )
    FIGURES.mkdir(exist_ok=True)
    ranking = read("ranking_results")
    allocation = read("allocation_market_results")
    verification = read("verification")
    rank_correlation(ranking)
    rank_coefficients(ranking)
    policy_asset_correlation(allocation, verification)
    evidence = load_evidence()
    train, _, test = split(evidence.weeks)
    policy_global_correlation(allocation, train)
    temporal_target_correlations(evidence, test, ranking["normalization_channels"])
    refit_results(
        read("ranking_core_results"),
        allocation,
        read("allocation_budget_results"),
        verification,
    )


if __name__ == "__main__":
    main()
