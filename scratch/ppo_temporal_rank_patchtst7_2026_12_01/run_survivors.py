"""Train the temporal ranker on the six ANOVA survivors.

The current arm stays the production forecaster: four encoder channels,
train-fold scaling, and Smooth L1. The survivor arm uses the six inputs
that cleared the Holm screen. Each of those six is normalized inside its
own 250-session window, and the loss is ListNet on within-week ranks.
Both arms see the same names and the same weeks. The checkpoint is the
best validation rank IC.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cohort import load_cohort, survivor_names
from run_experiment import (
    EPOCHS,
    PATIENCE,
    FoldResult,
    block_interval,
    score_arm,
    train_arm,
)

ROOT = Path(__file__).resolve().parent
SEEDS = (42, 123, 2026)


def run() -> dict:
    torch.set_num_threads(4)
    print("loading cohort", flush=True)
    cohort = load_cohort()
    names = survivor_names()
    print(
        f"symbols={len(cohort.symbols)} train={len(cohort.train)} "
        f"validation={len(cohort.validation)} test={len(cohort.test)}",
        flush=True,
    )
    arms = [
        (
            "ppo_current",
            "ppo",
            tuple(range(4)),
            "smooth_l1",
            ("close_return", "intraday_range", "intraday_return", "volume_change"),
        ),
        ("survivors_rank", "survivors", tuple(range(6)), "listnet", names),
    ]
    by_seed = {name: [] for name, *_rest in arms}
    channels_by_arm = {}
    loss_by_arm = {}
    for seed in SEEDS:
        for name, source, columns, loss_name, channels in arms:
            print(f"training {name} seed {seed}: {channels}", flush=True)
            model, validation_ic = train_arm(
                cohort.train, cohort.validation, source, columns, loss_name, seed
            )
            test_ic, test_top = score_arm(model, cohort.test, source, columns)
            by_seed[name].append(
                FoldResult(name, channels, loss_name, validation_ic, test_ic, test_top)
            )
            channels_by_arm[name] = channels
            loss_by_arm[name] = loss_name
    averaged = {
        name: FoldResult(
            name,
            channels_by_arm[name],
            loss_by_arm[name],
            float(np.mean([row.validation_rank_ic for row in rows])),
            np.mean([row.test_rank_ic for row in rows], axis=0).tolist(),
            np.mean([row.test_top5 for row in rows], axis=0).tolist(),
        )
        for name, rows in by_seed.items()
    }
    current, survivor = averaged["ppo_current"], averaged["survivors_rank"]
    payload = {
        "question": (
            "Does the temporal encoder rank next-week opens better when its "
            "inputs are the six features that survived the rank ANOVA?"
        ),
        "seeds": list(SEEDS),
        "seed_average": "each test week is the mean of the three seeds before the block interval",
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
        "normalization": {
            "survivors": "each of the six channels is centered and scaled inside its own 250 sessions",
            "ppo_baseline": "train-fold mean and population standard deviation per channel",
        },
        "arms": {
            name: {
                "channels": list(channels_by_arm[name]),
                "loss": loss_by_arm[name],
                "checkpoint": "validation mean weekly Spearman rank IC",
                "validation_rank_ic_by_seed": [
                    row.validation_rank_ic for row in by_seed[name]
                ],
                "validation_rank_ic": averaged[name].validation_rank_ic,
                "test_mean_rank_ic_by_seed": [
                    float(np.mean(row.test_rank_ic)) for row in by_seed[name]
                ],
                "test_mean_rank_ic": float(np.mean(averaged[name].test_rank_ic)),
                "test_mean_top5_by_seed": [
                    float(np.mean(row.test_top5)) for row in by_seed[name]
                ],
                "test_mean_top5_simple_return": float(
                    np.mean(averaged[name].test_top5)
                ),
            }
            for name in averaged
        },
        "contrast_versus_ppo_current": {
            "rank_ic": block_interval(
                np.subtract(survivor.test_rank_ic, current.test_rank_ic)
            ),
            "top5_simple_return": block_interval(
                np.subtract(survivor.test_top5, current.test_top5)
            ),
        },
    }
    (ROOT / "survivor_model.json").write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame(
        {
            "start": [week.start.date() for week in cohort.test],
            "ppo_current_rank_ic": current.test_rank_ic,
            "survivors_rank_ic": survivor.test_rank_ic,
            "ppo_current_top5": current.test_top5,
            "survivors_top5": survivor.test_top5,
        }
    ).to_csv(ROOT / "survivor_weeks.csv", index=False)
    print(json.dumps(payload["arms"], indent=2), flush=True)
    print(json.dumps(payload["contrast_versus_ppo_current"], indent=2), flush=True)
    return payload


if __name__ == "__main__":
    run()
