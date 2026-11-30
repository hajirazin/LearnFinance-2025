"""Training-fold normalization and paired dependent-week inference."""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import spearmanr


@dataclass
class Normalizer:
    lower: np.ndarray
    upper: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    constant: np.ndarray

    @classmethod
    def fit(cls, X):
        if X.ndim != 2 or not np.isfinite(X).all() or not len(X):
            raise ValueError("fit requires finite eligible training observations")
        lower, upper = np.quantile(X, [0.005, 0.995], axis=0)
        clipped = np.clip(X, lower, upper)
        scale = clipped.std(axis=0)
        constant = scale <= 1e-12
        return cls(
            lower, upper, clipped.mean(axis=0), np.where(constant, 1, scale), constant
        )

    def apply(self, X):
        if not np.isfinite(X).all():
            raise ValueError("only finite eligible inputs may be normalized")
        return ((np.clip(X, self.lower, self.upper) - self.center) / self.scale).astype(
            np.float32
        )

    def audit(self, X):
        normalized = self.apply(X)
        return {
            **{name: value.tolist() for name, value in asdict(self).items()},
            "fitted_rows": len(X),
            "normalized_mean": normalized.mean(axis=0, dtype=np.float64).tolist(),
            "normalized_std": normalized.std(axis=0, dtype=np.float64).tolist(),
        }


def rank_ic(score, actual):
    if np.ptp(score) == 0 or np.ptp(actual) == 0:
        return 0.0
    return float(spearmanr(score, actual).statistic)


def paired_blocks(values, lengths=(4, 8, 13), resamples=5000):
    samples = np.asarray(values, dtype=float)
    if not np.isfinite(samples).all() or len(samples) < max(lengths):
        raise ValueError("paired inference requires complete aligned weeks")
    output = {}
    for length in lengths:
        rng = np.random.default_rng(42)
        starts = rng.integers(
            len(samples) - length + 1,
            size=(resamples, (len(samples) + length - 1) // length),
        )
        indices = (starts[:, :, None] + np.arange(length)).reshape(resamples, -1)
        draw = samples[indices[:, : len(samples)]].mean(axis=1)
        lo, hi = np.quantile(draw, [0.025, 0.975])
        null_draw = draw - draw.mean()
        p = (1 + np.count_nonzero(np.abs(null_draw) >= abs(samples.mean()))) / (
            1 + resamples
        )
        output[str(length)] = {
            "mean": float(samples.mean()),
            "lo": float(lo),
            "hi": float(hi),
            "p_value": float(p),
        }
    return output


def add_holm(results):
    ordered = sorted(results.values(), key=lambda row: row["8"]["p_value"])
    adjusted = 0.0
    for remaining, row in zip(range(len(ordered), 0, -1), ordered, strict=True):
        adjusted = max(adjusted, min(1.0, remaining * row["8"]["p_value"]))
        row["holm_p_8_week"] = adjusted
