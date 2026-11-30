"""Verify saved weekly metrics, normalization, coverage, and redundancy."""

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from brain_api.core.ppo_discovery.evaluator import evaluate_policy_weeks

from analysis_utils import paired_blocks
from data import NEW, OLD, ROOT, load_evidence, split
from news import NEWS_ASSET

RANKING = ("ranking", "ranking_core")
ALLOCATION = (
    "allocation",
    "allocation_market",
    "allocation_budget",
    "allocation_tone",
)


def read_result(name):
    detail = json.loads((ROOT / f"{name}_results.json").read_text())
    weekly = pd.read_csv(ROOT / f"{name}_weekly.csv", index_col="start")
    if (
        len(weekly) != 90
        or not weekly.index.is_unique
        or not weekly.index.is_monotonic_increasing
    ):
        raise ValueError(f"{name} has incomplete weekly evidence")
    return detail, weekly


def normalization_check(audit):
    means = np.asarray(audit["normalized_mean"])
    scales = np.asarray(audit["normalized_std"])
    desired = (~np.asarray(audit["constant"])).astype(int)
    mean_error = float(np.abs(means).max())
    std_error = float(np.abs(scales - desired).max())
    if max(mean_error, std_error) > 1e-6:
        raise ValueError("training normalization has material error")
    return max(mean_error, std_error)


def confirm_ranking(name):
    metrics, weekly = read_result(name)
    checked = {}
    for arm, estimates in metrics["arms"].items():
        independently = weekly[[f"{arm}_ic", f"{arm}_mae", f"{arm}_gross_top15"]].mean()
        expected = [
            estimates[k]
            for k in (
                "mean_rank_ic",
                "mean_log_return_mae",
                "top15_mean_gross_weekly_return",
            )
        ]
        np.testing.assert_allclose(independently, expected, atol=1e-12, rtol=0)
        checked[arm] = float(independently.iloc[0])
    return {
        "weeks": len(weekly),
        "rank_ic_recomputed": checked,
        "normalization_max_error": normalization_check(metrics["normalization_audit"]),
    }


def confirm_allocation(name):
    metrics, weekly = read_result(name)
    seed_path = ROOT / f"{name}_seed_weekly.csv"
    if seed_path.exists():
        seed_weeks = pd.read_csv(seed_path, index_col="start")
        if not seed_weeks.index.equals(weekly.index):
            raise ValueError(f"{name} per-seed weeks are misaligned")
    else:
        seed_metrics = json.loads((ROOT / f"{name}_partial.json").read_text())[
            "net_returns"
        ]
        seed_weeks = pd.DataFrame(
            {
                f"{arm}_seed_{seed}": values
                for arm, vectors in seed_metrics.items()
                for seed, values in zip(
                    metrics["budget"]["seeds"], vectors, strict=True
                )
            },
            index=weekly.index,
        )
        seed_weeks.to_csv(seed_path)
    for arm, details in metrics["arms"].items():
        series = seed_weeks[[f"{arm}_seed_{seed}" for seed in details["by_seed"]]]
        for seed, expected in details["by_seed"].items():
            measured = evaluate_policy_weeks(series[f"{arm}_seed_{seed}"])
            np.testing.assert_allclose(
                list(measured.values()),
                [expected[key] for key in measured],
                atol=1e-12,
                rtol=0,
            )
        np.testing.assert_allclose(series.mean(axis=1), weekly[arm], atol=1e-12, rtol=0)
    for family in ("paired_net", "matched_baskets"):
        for contrast, expected in metrics[family].items():
            arm, reference = contrast.split("_vs_", 1)
            np.testing.assert_allclose(
                (weekly[arm] - weekly[reference]).mean(),
                expected["8"]["mean"],
                atol=1e-12,
                rtol=0,
            )
    return {
        "weeks": len(weekly),
        "seeds": metrics["budget"]["seeds"],
        "arm_count_including_benchmarks": len(metrics["arms"]),
        "normalization_max_error": max(
            normalization_check(metrics["normalization_audit"][key])
            for key in ("asset_features", "global_features", "embeddings")
        ),
    }


def news_overlap():
    e = load_evidence()
    train, _, _ = split(e.weeks)
    with np.load(ROOT / "news_cache.npz") as cache:
        all_rows = cache["asset"]
        if not np.array_equal(all_rows[:, :, 2] > 0, all_rows[:, :, 7] > 0):
            raise ValueError("has_news is not an exact transform of article count")
        observations = np.concatenate(
            [
                raw[week.eligible]
                for week, raw in zip(train, all_rows[: len(train)], strict=True)
            ]
        )
    active = observations[observations[:, 7] > 0]
    pairs = (
        ("log_article_count", "news_recency"),
        ("log_article_count", "log_news_source_count"),
        ("news_sentiment_rank", "raw_news_sentiment"),
    )
    return {
        "presence_matches_positive_article_count": True,
        "news_active_train_rows": len(active),
        "news_active_with_multiple_sources": int(
            (
                active[:, NEWS_ASSET.index("log_news_source_count")]
                > np.log1p(1) + 1e-6
            ).sum()
        ),
        "correlations": [
            {
                "features": [a, b],
                "all_train_stock_weeks": float(
                    spearmanr(
                        observations[:, NEWS_ASSET.index(a)],
                        observations[:, NEWS_ASSET.index(b)],
                    ).statistic
                ),
                "weeks_with_news_for_stock": float(
                    spearmanr(
                        active[:, NEWS_ASSET.index(a)], active[:, NEWS_ASSET.index(b)]
                    ).statistic
                ),
            }
            for a, b in pairs
        ],
    }


def source_hashes():
    paths = (
        OLD / "daily_ohlcv_2016_2025.csv",
        OLD / "rolling_mad/retained_symbols.json",
        NEW / "all_adjusted_ohlcv.csv",
        ROOT / "benchmark_ohlcv.csv",
    )
    values = {}
    for path in paths:
        with path.open("rb") as handle:
            values[str(path.relative_to(ROOT.parents[1]))] = hashlib.file_digest(
                handle, "sha256"
            ).hexdigest()
    return values


def main():
    summary = {
        "ranking_audits": {name: confirm_ranking(name) for name in RANKING},
        "allocation_audits": {name: confirm_allocation(name) for name in ALLOCATION},
        "news_overlap": news_overlap(),
        "source_sha256": source_hashes(),
    }
    baseline, full = read_result("allocation_budget")
    tone, reduced = read_result("allocation_tone")
    if not full.index.equals(reduced.index):
        raise ValueError("tone and full runs share different dates")
    if (
        baseline["budget"]["steps"] != tone["budget"]["steps"]
        or baseline["budget"]["seeds"] != tone["budget"]["seeds"]
    ):
        raise ValueError("tone and full runs used different budgets or seeds")
    summary["exploratory_no_tone_vs_full_at_larger_budget"] = paired_blocks(
        reduced["full_minus_news_tone"] - full["full"]
    )
    (ROOT / "verification.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
