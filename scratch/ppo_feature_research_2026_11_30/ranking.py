"""PPO price-encoder feature ablations on matched weekly stock outcomes."""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from torch import nn

from brain_api.core.ppo_discovery.temporal_encoder import (
    PPODiscoveryTemporalEncoder,
    sinusoidal_positions,
)

from analysis_utils import Normalizer, add_holm, paired_blocks, rank_ic
from data import CHANNELS, ROOT, load_evidence, split

BASE = ("close_return", "intraday_range", "intraday_return", "volume_change")
GROUPS = {
    "liquidity": ("relative_volume", "log_dollar_volume"),
    "momentum": ("momentum_20d",),
    "risk": ("volatility_20d", "drawdown_63d", "downside_volatility_20d"),
}
ALL = BASE + sum(GROUPS.values(), ())
ARMS = {
    "current": BASE,
    "close_only": BASE[:1],
    "full": ALL,
    **{f"current_plus_{g}": BASE + cols for g, cols in GROUPS.items()},
    **{
        f"full_minus_{g}": tuple(c for c in ALL if c not in cols)
        for g, cols in GROUPS.items()
    },
}


CORE_ARMS = {
    "current": BASE,
    "close_only": BASE[:1],
    **{f"close_plus_{c}": (BASE[0], c) for c in BASE[1:]},
    **{f"current_minus_{c}": tuple(x for x in BASE if x != c) for c in BASE[1:]},
}


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal = PPODiscoveryTemporalEncoder(
            d_model=32,
            n_layers=1,
            ffn_dim=64,
            dropout=0.10,
        )
        self.temporal.projection = nn.Linear(5 * len(CHANNELS), 32)
        self.head = nn.Linear(32, 1)

    def embeddings(self, history):
        # Sequential patches and mean pooling match PPO's price encoder.
        temporal = self.temporal
        patched = history.reshape(len(history), temporal.n_patches, -1)
        tokens = temporal.projection(patched)
        positions = sinusoidal_positions(
            temporal.n_patches, tokens.size(-1), tokens.device
        )
        tokens = temporal.dropout(tokens + positions)
        return temporal.encoder(tokens).mean(dim=1)

    def forward(self, x):
        return self.head(self.embeddings(x)).squeeze(-1)


def inputs(evidence, week, indices, scaler, mask):
    windows = evidence.windows(week, indices)
    x = scaler.apply(windows.reshape(-1, len(CHANNELS))).reshape(windows.shape)
    return torch.from_numpy(x * mask)


def eligible(week):
    return np.flatnonzero(week.eligible & np.isfinite(week.returns))


def scores(model, evidence, weeks, scaler, mask, *, embeddings=False):
    rows = []
    predictions = np.full((len(weeks), len(evidence.symbols)), np.nan, dtype=np.float32)
    encoded = (
        np.zeros((*predictions.shape, 32), dtype=np.float32) if embeddings else None
    )
    model.eval()
    with torch.no_grad():
        for i, week in enumerate(weeks):
            idx = np.flatnonzero(week.eligible)
            x = inputs(evidence, week, idx, scaler, mask)
            if embeddings:
                values = torch.cat([model.embeddings(part) for part in x.split(128)])
                encoded[i, idx] = values.numpy()
                pred = model.head(values).squeeze(-1).numpy()
            else:
                pred = torch.cat([model(part) for part in x.split(128)]).numpy()
            predictions[i, idx] = pred
            actual = week.returns[idx]
            best = np.argsort(-pred, kind="stable")[:15]
            finite = np.isfinite(actual)
            if not finite[best].all():
                raise ValueError(f"top-15 outcome missing for {week.start.date()}")
            y = np.log1p(actual[finite])
            rows.append(
                (
                    rank_ic(pred[finite], y),
                    np.abs(pred[finite] - y).mean(),
                    actual[best].mean(),
                )
            )
    return np.asarray(rows), predictions, encoded


def train(evidence, train_weeks, development, scaler, mask, seed, epochs, samples):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Ranker()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    loss = nn.SmoothL1Loss(beta=0.01)
    best_ic = -np.inf
    best_state = None
    for epoch in range(epochs):
        model.train()
        x, y = [], []
        for w in train_weeks:
            choices = eligible(w)
            idx = rng.choice(choices, size=min(len(choices), samples), replace=False)
            x.append(inputs(evidence, w, idx, scaler, mask))
            y.append(np.log1p(w.returns[idx]))
        x, y = torch.cat(x), torch.from_numpy(np.concatenate(y)).float()
        for indices in np.array_split(
            rng.permutation(len(y)), int(np.ceil(len(y) / 96))
        ):
            opt.zero_grad()
            loss(model(x[indices]), y[indices]).backward()
            opt.step()
        # Evaluate all weeks on an identical, fixed sample of stocks for checkpoint selection.
        mean_ic = np.mean(
            [
                rank_ic(pred, target)
                for pred, target in validation_predictions(model, development)
            ]
        )
        if mean_ic > best_ic:
            best_ic = mean_ic
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
        print(f"  epoch {epoch + 1} validation IC {mean_ic:+.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, best_ic


def validation_predictions(model, development):
    model.eval()
    with torch.no_grad():
        for x, y in development:
            yield model(x).numpy(), y


def diagnostics(evidence, train_weeks, raw):
    x = []
    y = []
    for week in train_weeks:
        idx = eligible(week)
        history = evidence.windows(week, idx)
        x.append(
            np.column_stack(
                [history[:, -5:].mean(axis=1), history[:, -20:].mean(axis=1)]
            )
        )
        y.append(np.log1p(week.returns[idx]))
    x, y = np.concatenate(x), np.concatenate(y)
    scaler = Normalizer.fit(x)
    model = Ridge(alpha=100).fit(scaler.apply(x), y)
    stride = max(1, len(raw) // 100_000)
    correlations = spearmanr(raw[::stride], axis=0).statistic
    pairs = [
        {"first": a, "second": b, "rho": float(correlations[i, j])}
        for i, a in enumerate(CHANNELS)
        for j, b in enumerate(CHANNELS)
        if j > i
    ]
    return {
        "overnight_identity_max_abs_error": float(
            np.nanmax(
                np.abs(
                    evidence.daily[:, :, 0]
                    - evidence.daily[:, :, 2]
                    - evidence.daily[:, :, 4]
                )
            )
        ),
        "spearman_pairs": sorted(pairs, key=lambda p: -abs(p["rho"])),
        "ridge_coefficients_by_zscore": dict(
            zip(
                [f"{name}_{period}" for period in (5, 20) for name in CHANNELS],
                model.coef_.tolist(),
                strict=True,
            )
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--samples-per-week", type=int, default=24)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--core-ablation", action="store_true")
    args = parser.parse_args()
    arms = CORE_ARMS if args.core_ablation else ARMS
    output = "ranking_core" if args.core_ablation else "ranking"
    torch.set_num_threads(4)
    evidence = load_evidence()
    train_weeks, dev_weeks, test_weeks = split(evidence.weeks)
    fit_raw = evidence.daily[: train_weeks[-1].anchor + 1].reshape(-1, len(CHANNELS))
    fit_raw = fit_raw[np.isfinite(fit_raw).all(axis=1)].astype(float)
    scaler = Normalizer.fit(fit_raw)
    diag = diagnostics(evidence, train_weeks, fit_raw)
    summary = {
        "archive": evidence.archive_audit,
        "budget": vars(args),
        "folds": {
            name: {
                "weeks": len(fold),
                "start": str(fold[0].start.date()),
                "last_end": str(fold[-1].end.date()),
            }
            for name, fold in zip(
                ("train", "development", "test"),
                (train_weeks, dev_weeks, test_weeks),
                strict=True,
            )
        },
        "normalization_channels": CHANNELS,
        "normalization_audit": scaler.audit(fit_raw),
        "diagnostics": diag,
        "arms": {},
    }
    dev_choices = [
        np.random.default_rng(i).choice(eligible(w), size=64, replace=False)
        for i, w in enumerate(dev_weeks)
    ]
    all_results = {}
    for name, channels in arms.items():
        mask = np.asarray([c in channels for c in CHANNELS], dtype=np.float32)
        development = [
            (inputs(evidence, w, idx, scaler, mask), np.log1p(w.returns[idx]))
            for w, idx in zip(dev_weeks, dev_choices, strict=True)
        ]
        results, checkpoint_ics = [], []
        for seed in args.seeds:
            print(f"ranking {name}, seed {seed}", flush=True)
            model, checkpoint_ic = train(
                evidence,
                train_weeks,
                development,
                scaler,
                mask,
                seed,
                args.epochs,
                args.samples_per_week,
            )
            week_metrics, _, _ = scores(model, evidence, test_weeks, scaler, mask)
            results.append(week_metrics)
            checkpoint_ics.append(checkpoint_ic)
            if name == "current" and seed == args.seeds[0] and not args.core_ablation:
                # Freeze a common encoder for the downstream allocation comparisons.
                ppo_weeks = train_weeks + dev_weeks + test_weeks
                _, predictions, embeddings = scores(
                    model, evidence, ppo_weeks, scaler, mask, embeddings=True
                )
                np.savez_compressed(
                    ROOT / "encoder_cache.npz",
                    dates=[str(w.cutoff.date()) for w in ppo_weeks],
                    symbols=evidence.symbols,
                    score=predictions,
                    embeddings=embeddings,
                )
        all_results[name] = np.mean(results, axis=0)
        summary["arms"][name] = {
            "active_channels": channels,
            "validation_ic_by_seed": checkpoint_ics,
            "test_means_by_seed": dict(
                zip(args.seeds, np.mean(results, axis=1).tolist(), strict=True)
            ),
            "mean_rank_ic": float(all_results[name][:, 0].mean()),
            "mean_log_return_mae": float(all_results[name][:, 1].mean()),
            "top15_mean_gross_weekly_return": float(all_results[name][:, 2].mean()),
        }
        (ROOT / f"{output}_results.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False)
        )
    contrasts = {
        name: (
            "full"
            if name.startswith("full_minus_")
            else "close_only"
            if name.startswith("close_plus_")
            else "current"
        )
        for name in arms
        if name != "current"
    }
    summary["paired_ic"] = {
        f"{name}_vs_{comparator}": paired_blocks(
            all_results[name][:, 0] - all_results[comparator][:, 0]
        )
        for name, comparator in contrasts.items()
    }
    add_holm(summary["paired_ic"])
    summary["paired_top15_gross"] = {
        f"{name}_vs_{comparator}": paired_blocks(
            all_results[name][:, 2] - all_results[comparator][:, 2]
        )
        for name, comparator in contrasts.items()
    }
    add_holm(summary["paired_top15_gross"])
    (ROOT / f"{output}_results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False)
    )
    pd.DataFrame(
        {
            "start": [w.start.date() for w in test_weeks],
            **{
                f"{name}_{metric}": rows[:, i]
                for name, rows in all_results.items()
                for i, metric in enumerate(("ic", "mae", "gross_top15"))
            },
        }
    ).to_csv(ROOT / f"{output}_weekly.csv", index=False)


if __name__ == "__main__":
    main()
