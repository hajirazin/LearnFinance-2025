"""Simultaneous paired bounds on performance lost by choosing each feature set."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BLOCKS = (4, 8, 13)
RESAMPLES = 20_000
CONFIDENCE = 0.95


def regret_bounds(observations, block, resamples=RESAMPLES, confidence=CONFIDENCE):
    """Bound mean performance gap from the best candidate, including selection."""
    values = np.asarray(observations, dtype=float)
    weeks, candidates = values.shape
    if not np.isfinite(values).all() or not 1 <= block <= weeks or candidates < 2:
        raise ValueError("need complete, matched candidate outcomes and a valid block")
    mean = values.mean(axis=0)
    first, second = np.triu_indices(candidates, k=1)
    observed_diffs = mean[second] - mean[first]

    # Resample the same circular blocks for every candidate. Each original
    # week has the same probability of entering each resampled position.
    rng = np.random.default_rng(42)
    starts = rng.integers(weeks, size=(resamples, (weeks + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % weeks).reshape(resamples, -1)
    boot = values[indices[:, :weeks]].mean(axis=1)
    centered_diffs = (boot[:, second] - boot[:, first]) - observed_diffs
    error = centered_diffs.std(axis=0, ddof=1)
    variable = error > np.finfo(float).eps
    critical = (
        np.quantile(
            np.max(np.abs(centered_diffs[:, variable]) / error[variable], axis=1),
            confidence,
        )
        if variable.any()
        else 0.0
    )

    # Entry i,j is the performance of j minus the performance of i.
    diff = mean[None, :] - mean[:, None]
    radius = np.zeros_like(diff)
    radius[first, second] = radius[second, first] = critical * error
    return {
        "mean": mean,
        "observed_gap": diff.max(axis=1),
        "lower_bound": (diff - radius).max(axis=1),
        "upper_bound": (diff + radius).max(axis=1),
    }


def summarize(observations, features, unit, multiplier):
    if (
        not observations.index.is_unique
        or not observations.index.is_monotonic_increasing
    ):
        raise ValueError("comparison weeks must be unique and chronological")
    if set(observations.columns) != set(features):
        raise ValueError("feature inventory does not match comparison candidates")
    by_block = {
        str(block): {
            name: {
                field: float(metrics[i] * multiplier)
                for field, metrics in bounds.items()
            }
            for i, name in enumerate(observations.columns)
        }
        for block in BLOCKS
        for bounds in [regret_bounds(observations, block)]
    }
    eight_week = by_block["8"]
    frontier = []
    smallest_upper = np.inf
    for name in sorted(
        features,
        key=lambda key: (len(features[key]), eight_week[key]["upper_bound"]),
    ):
        upper = eight_week[name]["upper_bound"]
        if upper < smallest_upper:
            frontier.append(
                {
                    "candidate": name,
                    "features": len(features[name]),
                    "required_tolerance": upper,
                }
            )
            smallest_upper = upper
    return {
        "weeks": len(observations),
        "unit": unit,
        "feature_inventory": features,
        "by_block_weeks": by_block,
        "possible_best_at_eight_weeks": [
            name for name, arm in eight_week.items() if arm["lower_bound"] <= 0
        ],
        "simplicity_performance_frontier_at_eight_weeks": frontier,
    }


def read(name):
    metrics = json.loads((ROOT / f"{name}_results.json").read_text())
    weeks = pd.read_csv(ROOT / f"{name}_weekly.csv", index_col="start")
    return metrics, weeks


def main():
    ranking, rank_weeks = read("ranking_core")
    rank_features = {
        name: row["active_channels"] for name, row in ranking["arms"].items()
    }
    rank_weeks = rank_weeks[[f"{name}_ic" for name in rank_features]].copy()
    rank_weeks.columns = list(rank_features)

    budget, budget_weeks = read("allocation_budget")
    tone, tone_weeks = read("allocation_tone")
    for field in ("steps", "seeds"):
        if budget["budget"][field] != tone["budget"][field]:
            raise ValueError(f"policy comparisons use different {field}")
    if not budget_weeks.index.equals(tone_weeks.index):
        raise ValueError("policy comparisons use different weeks")
    allocation_features = {
        name: row["active_features"]
        for run in (budget, tone)
        for name, row in run["arms"].items()
        if "active_features" in row
    }
    allocation_weeks = budget_weeks.join(tone_weeks[["full_minus_news_tone"]])
    allocation_weeks = allocation_weeks[list(allocation_features)]

    result = {
        "confidence": CONFIDENCE,
        "resamples": RESAMPLES,
        "scope": "Retrospective, frozen candidate outcomes averaged over three seeds",
        "ranking": summarize(rank_weeks, rank_features, "weekly rank IC", 1),
        "allocation": summarize(
            allocation_weeks,
            allocation_features,
            "weekly net log return basis points",
            10_000,
        ),
    }
    (ROOT / "feature_selection_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
