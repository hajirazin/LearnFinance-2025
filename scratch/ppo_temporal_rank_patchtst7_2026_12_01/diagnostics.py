"""Which of the seven inputs agree with next-week return rank.

Each feature is z-scored inside its week before Spearman, coefficients,
or ANOVA. That puts close, volume, news, and the four price transforms
on one cross-sectional scale. The neural encoder uses a different
normalization: each channel over its own 250 sessions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import f as f_distribution

from brain_api.core.ppo_discovery.pretraining import _average_ranks, rank_ic

KEEP_P_VALUE = 0.05


@dataclass(frozen=True)
class FeatureAssessment:
    names: tuple[str, ...]
    mean_weekly_spearman: dict[str, float]
    coefficient: dict[str, float]
    standard_error: dict[str, float]
    anova_f: dict[str, float]
    anova_p: dict[str, float]
    holm_p: dict[str, float]
    kept: tuple[str, ...]
    condition_number: float
    observations: int
    weeks: int
    residual_degrees: int

    def as_dict(self) -> dict:
        return {
            "mean_weekly_spearman": self.mean_weekly_spearman,
            "standardized_coefficient": self.coefficient,
            "standard_error": self.standard_error,
            "anova_f": self.anova_f,
            "anova_p": self.anova_p,
            "holm_p": self.holm_p,
            "kept": list(self.kept),
            "condition_number": self.condition_number,
            "observations": self.observations,
            "weeks": self.weeks,
            "residual_degrees_of_freedom": self.residual_degrees,
            "selection_rule": (
                "Keep a feature when its Holm-adjusted Type II p-value is below "
                "5%. Type II compares the week-demeaned regression with and "
                "without that feature. If none qualify, keep the feature with "
                "the largest absolute mean weekly Spearman."
            ),
        }


def holm(p_values: np.ndarray) -> np.ndarray:
    """Monotone step-down Holm adjustment."""
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Holm requires finite p-values")
    order = np.argsort(values, kind="mergesort")
    adjusted = np.empty(len(values), dtype=np.float64)
    running = 0.0
    count = len(values)
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (count - rank) * values[index]))
        adjusted[index] = running
    return adjusted


def _residual_sum_of_squares(design, outcome, coefficient=None) -> float:
    if coefficient is None:
        coefficient = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ coefficient
    return float(np.sum(residual**2))


def _zscore_rows(values: np.ndarray) -> np.ndarray:
    center = values.mean(axis=0)
    scale = values.std(axis=0, ddof=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    scored = (values - center) / scale
    scored[:, scale <= 1e-12] = 0.0
    return scored


def assess_features(
    raw_by_week: list[np.ndarray],
    target_by_week: list[np.ndarray],
    names: tuple[str, ...],
) -> FeatureAssessment:
    """Spearman, standardized coefficients, and Type II ANOVA on weekly ranks."""
    if len(raw_by_week) != len(target_by_week) or len(raw_by_week) < 2:
        raise ValueError("feature assessment needs at least two matched weeks")
    weekly_spearman = []
    design_rows = []
    target_rows = []
    for raw, target in zip(raw_by_week, target_by_week, strict=True):
        if raw.ndim != 2 or raw.shape[1] != len(names) or len(raw) != len(target):
            raise ValueError(
                "each week needs one row per asset and one column per feature"
            )
        if len(raw) < 3 or not np.isfinite(raw).all() or not np.isfinite(target).all():
            raise ValueError(
                "feature rows and targets must be finite, with at least three names"
            )
        ranks = _average_ranks(np.asarray(target, dtype=np.float64))
        weekly_spearman.append(
            [rank_ic(raw[:, column], target) for column in range(raw.shape[1])]
        )
        design_rows.append(_zscore_rows(raw))
        target_rows.append(_zscore_rows(ranks.reshape(-1, 1)).ravel())
    design = np.concatenate(design_rows)
    outcome = np.concatenate(target_rows)
    singular = np.linalg.svd(design, compute_uv=False)
    condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
    if not np.isfinite(condition) or condition > 1e8:
        raise ValueError(f"feature design is rank deficient (condition {condition})")
    coefficient = np.linalg.lstsq(design, outcome, rcond=None)[0]
    full_rss = _residual_sum_of_squares(design, outcome, coefficient)
    width = design.shape[1]
    degrees = design.shape[0] - len(raw_by_week) - width
    if degrees < 1:
        raise ValueError("not enough observations for an ANOVA residual")
    sigma2 = full_rss / degrees
    covariance = sigma2 * np.linalg.inv(design.T @ design)
    standard_error = np.sqrt(np.clip(np.diag(covariance), 0, None))
    anova_f = []
    anova_p = []
    for column in range(width):
        reduced = np.delete(design, column, axis=1)
        reduced_rss = _residual_sum_of_squares(reduced, outcome)
        partial = max(0.0, reduced_rss - full_rss)
        statistic = partial / sigma2
        anova_f.append(float(statistic))
        anova_p.append(float(f_distribution.sf(statistic, 1, degrees)))
    adjusted = holm(np.asarray(anova_p))
    mean_spearman = np.mean(weekly_spearman, axis=0)
    kept = tuple(
        name
        for name, p_value in zip(names, adjusted, strict=True)
        if p_value < KEEP_P_VALUE
    )
    if not kept:
        kept = (names[int(np.argmax(np.abs(mean_spearman)))],)
    return FeatureAssessment(
        names=names,
        mean_weekly_spearman={
            name: float(value) for name, value in zip(names, mean_spearman, strict=True)
        },
        coefficient={
            name: float(value) for name, value in zip(names, coefficient, strict=True)
        },
        standard_error={
            name: float(value)
            for name, value in zip(names, standard_error, strict=True)
        },
        anova_f={name: value for name, value in zip(names, anova_f, strict=True)},
        anova_p={name: value for name, value in zip(names, anova_p, strict=True)},
        holm_p={
            name: float(value) for name, value in zip(names, adjusted, strict=True)
        },
        kept=kept,
        condition_number=condition,
        observations=int(design.shape[0]),
        weeks=len(raw_by_week),
        residual_degrees=int(degrees),
    )
