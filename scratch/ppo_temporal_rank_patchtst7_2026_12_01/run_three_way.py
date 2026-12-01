"""Three-seed comparison of the current encoder, seven PatchTST inputs, and six ANOVA survivors.

Seeds 7, 19, and 101 are new. The earlier survivor check used 42, 123, and 2026.
All three arms see the same names and weeks. The current arm keeps Smooth L1
and train-fold channel scaling. The other two use ListNet and per-window
normalization. Each test week is averaged across seeds before the block interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cohort import feature_names, load_cohort, survivor_names
from run_experiment import (
    EPOCHS,
    PATIENCE,
    FoldResult,
    block_interval,
    score_arm,
    train_arm,
)

ROOT = Path(__file__).resolve().parent
SEEDS = (7, 19, 101)


def run() -> dict:
    torch.set_num_threads(4)
    print("loading cohort", flush=True)
    cohort = load_cohort()
    arms = [
        (
            "current_four",
            "ppo",
            tuple(range(4)),
            "smooth_l1",
            ("close_return", "intraday_range", "intraday_return", "volume_change"),
        ),
        ("patchtst_seven", "seven", tuple(range(7)), "listnet", feature_names()),
        ("anova_six", "survivors", tuple(range(6)), "listnet", survivor_names()),
    ]
    print(
        f"symbols={len(cohort.symbols)} train={len(cohort.train)} "
        f"validation={len(cohort.validation)} test={len(cohort.test)} seeds={SEEDS}",
        flush=True,
    )
    by_seed = {name: [] for name, *_rest in arms}
    meta = {}
    for seed in SEEDS:
        for name, source, columns, loss_name, channels in arms:
            print(f"training {name} seed {seed}", flush=True)
            model, validation_ic = train_arm(
                cohort.train, cohort.validation, source, columns, loss_name, seed
            )
            test_ic, test_top = score_arm(model, cohort.test, source, columns)
            by_seed[name].append(
                FoldResult(name, channels, loss_name, validation_ic, test_ic, test_top)
            )
            meta[name] = (channels, loss_name)
    averaged = {}
    for name, rows in by_seed.items():
        channels, loss_name = meta[name]
        averaged[name] = FoldResult(
            name,
            channels,
            loss_name,
            float(np.mean([row.validation_rank_ic for row in rows])),
            np.mean([row.test_rank_ic for row in rows], axis=0).tolist(),
            np.mean([row.test_top5 for row in rows], axis=0).tolist(),
        )
    current = averaged["current_four"]
    contrasts = {
        name: {
            "rank_ic": block_interval(
                np.subtract(row.test_rank_ic, current.test_rank_ic)
            ),
            "top5_simple_return": block_interval(
                np.subtract(row.test_top5, current.test_top5)
            ),
        }
        for name, row in averaged.items()
        if name != "current_four"
    }
    contrasts["patchtst_seven_minus_anova_six"] = {
        "rank_ic": block_interval(
            np.subtract(
                averaged["patchtst_seven"].test_rank_ic,
                averaged["anova_six"].test_rank_ic,
            )
        )
    }
    payload = {
        "question": "Which temporal ranker is best: the current four channels, the seven PatchTST inputs, or the six ANOVA survivors?",
        "seeds": list(SEEDS),
        "previous_seeds_not_reused": [42, 123, 2026],
        "epochs_cap": EPOCHS,
        "patience": PATIENCE,
        "primary_metric": "mean weekly Spearman rank IC on the held-out weeks, averaged across seeds",
        "folds": {
            name: {
                "weeks": len(getattr(cohort, name)),
                "first": str(getattr(cohort, name)[0].start.date()),
                "last": str(getattr(cohort, name)[-1].start.date()),
            }
            for name in ("train", "validation", "test")
        },
        "arms": {
            name: {
                "channels": list(meta[name][0]),
                "loss": meta[name][1],
                "validation_rank_ic_by_seed": [
                    row.validation_rank_ic for row in by_seed[name]
                ],
                "validation_rank_ic": averaged[name].validation_rank_ic,
                "test_rank_ic_by_seed": [
                    float(np.mean(row.test_rank_ic)) for row in by_seed[name]
                ],
                "test_rank_ic": float(np.mean(averaged[name].test_rank_ic)),
                "test_top5_by_seed": [
                    float(np.mean(row.test_top5)) for row in by_seed[name]
                ],
                "test_top5": float(np.mean(averaged[name].test_top5)),
            }
            for name in averaged
        },
        "contrasts": contrasts,
    }
    (ROOT / "three_way.json").write_text(json.dumps(payload, indent=2) + "\n")
    pd.DataFrame(
        {
            "start": [week.start.date() for week in cohort.test],
            **{f"{name}_rank_ic": row.test_rank_ic for name, row in averaged.items()},
            **{f"{name}_top5": row.test_top5 for name, row in averaged.items()},
        }
    ).to_csv(ROOT / "three_way_weeks.csv", index=False)
    print(json.dumps(payload["arms"], indent=2), flush=True)
    print(json.dumps(contrasts, indent=2), flush=True)
    return payload


if __name__ == "__main__":
    run()
