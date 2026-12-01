"""Compare the PPO temporal ranker with a seven-feature ranking model.

The current arm is the production forecaster setup: four encoder channels,
train-fold channel scaling, Smooth L1 on the next-week open log return, and
checkpoint selection by validation rank IC. The new arms keep that encoder
and that checkpoint rule. They replace the inputs with the seven weekly
PatchTST features, normalize every channel inside the 250-session window,
and train with ListNet on within-week ranks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from brain_api.core.ppo_discovery.pretraining import rank_ic

from cohort import feature_names, load_cohort
from diagnostics import assess_features
from model import TemporalRanker, listnet_loss, smooth_l1_loss

ROOT = Path(__file__).resolve().parent
EPOCHS = 12
PATIENCE = 4
SEED = 42
TOP_K = 5
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0


@dataclass
class FoldResult:
    name: str
    channels: tuple[str, ...]
    loss: str
    validation_rank_ic: float
    test_rank_ic: list[float]
    test_top5: list[float]


def _history(week, source: str, columns: tuple[int, ...]) -> torch.Tensor:
    window = {"ppo": week.ppo, "seven": week.seven, "survivors": week.survivors}[source]
    if columns != tuple(range(window.shape[-1])):
        window = window[:, :, list(columns)]
    return torch.from_numpy(np.ascontiguousarray(window)).float()


def _epoch_metrics(
    model, weeks, source: str, columns, loss_name: str
) -> tuple[float, float]:
    model.eval()
    ics = []
    losses = []
    with torch.no_grad():
        for week in weeks:
            pred = model(_history(week, source, columns))
            target = torch.from_numpy(week.target).float()
            ics.append(rank_ic(pred.numpy(), week.target))
            loss = (
                listnet_loss(pred, target)
                if loss_name == "listnet"
                else smooth_l1_loss(pred, target)
            )
            losses.append(float(loss))
    return float(np.mean(ics)), float(np.mean(losses))


def train_arm(
    train,
    validation,
    source: str,
    columns: tuple[int, ...],
    loss_name: str,
    seed: int = SEED,
) -> tuple[TemporalRanker, float]:
    torch.manual_seed(seed)
    model = TemporalRanker(len(columns))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    best_ic = -np.inf
    best_loss = np.inf
    best_state = None
    patience = 0
    for epoch in range(EPOCHS):
        model.train()
        for week in train:
            optimizer.zero_grad()
            pred = model(_history(week, source, columns))
            target = torch.from_numpy(week.target).float()
            loss = (
                listnet_loss(pred, target)
                if loss_name == "listnet"
                else smooth_l1_loss(pred, target)
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
        val_ic, val_loss = _epoch_metrics(model, validation, source, columns, loss_name)
        print(
            f"  epoch {epoch + 1} validation rank IC {val_ic:+.4f} validation loss {val_loss:.4f}",
            flush=True,
        )
        improved = val_ic > best_ic + 1e-8 or (
            abs(val_ic - best_ic) <= 1e-8 and val_loss < best_loss
        )
        if improved:
            best_ic = val_ic
            best_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, float(best_ic)


def score_arm(model, weeks, source: str, columns) -> tuple[list[float], list[float]]:
    model.eval()
    ics = []
    top = []
    with torch.no_grad():
        for week in weeks:
            pred = model(_history(week, source, columns)).numpy()
            ics.append(rank_ic(pred, week.target))
            chosen = np.argsort(-pred, kind="mergesort")[:TOP_K]
            top.append(float(np.expm1(week.target[chosen]).mean()))
    return ics, top


def block_interval(
    values: np.ndarray, block: int = 8, resamples: int = 4000
) -> dict[str, float]:
    samples = np.asarray(values, dtype=np.float64)
    if len(samples) < block:
        raise ValueError("the test fold is shorter than one bootstrap block")
    rng = np.random.default_rng(SEED)
    starts = rng.integers(
        len(samples), size=(resamples, int(np.ceil(len(samples) / block)))
    )
    offsets = (starts[..., None] + np.arange(block)) % len(samples)
    draw = samples[offsets.reshape(resamples, -1)[:, : len(samples)]].mean(axis=1)
    low, high = np.quantile(draw, [0.025, 0.975])
    return {"mean": float(samples.mean()), "low": float(low), "high": float(high)}


def run() -> dict:
    torch.set_num_threads(4)
    print("loading cohort", flush=True)
    cohort = load_cohort()
    names = feature_names()
    print(
        f"symbols={len(cohort.symbols)} train={len(cohort.train)} "
        f"validation={len(cohort.validation)} test={len(cohort.test)}",
        flush=True,
    )
    assessment = assess_features(
        [week.latest_seven for week in cohort.train],
        [week.target for week in cohort.train],
        names,
    )
    arms = [
        (
            "ppo_current",
            "ppo",
            tuple(range(4)),
            "smooth_l1",
            ("close_return", "intraday_range", "intraday_return", "volume_change"),
        ),
        ("patchtst7_rank", "seven", tuple(range(7)), "listnet", names),
    ]
    if assessment.kept != names:
        arms.append(
            (
                "selected_rank",
                "seven",
                tuple(names.index(name) for name in assessment.kept),
                "listnet",
                assessment.kept,
            )
        )
    results = []
    for name, source, columns, loss_name, channels in arms:
        print(f"training {name}: {channels}", flush=True)
        model, val_ic = train_arm(
            cohort.train, cohort.validation, source, columns, loss_name
        )
        test_ic, test_top = score_arm(model, cohort.test, source, columns)
        results.append(FoldResult(name, channels, loss_name, val_ic, test_ic, test_top))
    current = results[0]
    contrasts = {
        other.name: {
            "rank_ic": block_interval(
                np.subtract(other.test_rank_ic, current.test_rank_ic)
            ),
            "top5_simple_return": block_interval(
                np.subtract(other.test_top5, current.test_top5)
            ),
        }
        for other in results[1:]
    }
    payload = {
        "question": (
            "Does the PPO temporal encoder rank next-week opens better when it "
            "sees the seven normalized PatchTST features and is trained with a ranking loss?"
        ),
        "seed": SEED,
        "epochs_cap": EPOCHS,
        "patience": PATIENCE,
        "symbols": list(cohort.symbols),
        "folds": {
            name: {
                "weeks": len(getattr(cohort, name)),
                "first": str(getattr(cohort, name)[0].start.date()),
                "last": str(getattr(cohort, name)[-1].start.date()),
            }
            for name in ("train", "validation", "test")
        },
        "news_missing_fraction": cohort.news_missing / cohort.news_cells,
        "ppo_channel_scaler": {
            "mean": cohort.ppo_mean.tolist(),
            "scale": cohort.ppo_scale.tolist(),
        },
        "normalization": {
            "patchtst_window": "each of the seven channels is centered and scaled inside its own 250 sessions",
            "association_study": "each of the seven latest values is z-scored inside its week",
            "ppo_baseline": "train-fold mean and population standard deviation per channel",
        },
        "feature_assessment_train_only": assessment.as_dict(),
        "arms": {
            result.name: {
                "channels": list(result.channels),
                "loss": result.loss,
                "checkpoint": "validation mean weekly Spearman rank IC",
                "validation_rank_ic": result.validation_rank_ic,
                "test_mean_rank_ic": float(np.mean(result.test_rank_ic)),
                "test_mean_top5_simple_return": float(np.mean(result.test_top5)),
            }
            for result in results
        },
        "contrast_versus_ppo_current": contrasts,
        "archive": cohort.archive,
    }
    (ROOT / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame(
        {
            "start": [week.start.date() for week in cohort.test],
            **{f"{result.name}_rank_ic": result.test_rank_ic for result in results},
            **{f"{result.name}_top5": result.test_top5 for result in results},
        }
    ).to_csv(ROOT / "test_weeks.csv", index=False)
    return payload


if __name__ == "__main__":
    run()
