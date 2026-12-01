"""Train PatchTST, LSTM, and the PPO temporal encoder, then mark four 2026 books.

Training uses weeks that start in 2022, 2023, and 2024. The checkpoint is
2025 rank IC. The books start at 10,000 on the first Monday of 2026 and
are marked at each holding week's Friday close.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from brain_api.core.ppo_discovery.pretraining import rank_ic

from books import WeekBook, equal_weights, hrp_weights, run_book
from models import (
    LSTMForecaster,
    PatchTSTForecaster,
    score_weeks,
    temporal_forecaster,
    train_forecaster,
)
from panel import load_weeks

ROOT = Path(__file__).resolve().parent
SEED = 11


def _books(weeks, score_rows) -> list[WeekBook]:
    return [
        WeekBook(
            week.monday,
            week.friday,
            week.monday_open,
            week.friday_close,
            scores,
            week.daily_returns,
        )
        for week, scores in zip(weeks, score_rows, strict=True)
    ]


def run() -> dict:
    print("loading weeks", flush=True)
    train, validation, test = load_weeks()
    print(
        f"train={len(train)} validation={len(validation)} test={len(test)} "
        f"first={test[0].monday.date()} last_friday={test[-1].friday.date()}",
        flush=True,
    )
    specs = {
        "patchtst": (PatchTSTForecaster(), "seven"),
        "lstm": (LSTMForecaster(), "seven"),
        "temporal": (temporal_forecaster(), "ppo"),
    }
    rank_rows = {"friday": [week.friday.date() for week in test]}
    saved_scores = {}
    validation_ic = {}
    for name, (model, source) in specs.items():
        print(f"training {name}", flush=True)
        validation_ic[name] = train_forecaster(model, train, validation, source, SEED)
        saved_scores[name] = score_weeks(model, test, source)
        rank_rows[name] = [
            rank_ic(
                np.array([scores[symbol] for symbol in week.symbols]),
                week.target,
            )
            for week, scores in zip(test, saved_scores[name], strict=True)
        ]

    def hrp(names, week):
        return hrp_weights(names, week.daily_returns)

    def equal(names, _week):
        return equal_weights(names)

    strategies = {
        "patchtst_equal": ("patchtst", equal),
        "lstm_equal": ("lstm", equal),
        "temporal_equal": ("temporal", equal),
        "patchtst_hrp": ("patchtst", hrp),
        "lstm_hrp": ("lstm", hrp),
        "temporal_hrp": ("temporal", hrp),
    }
    ledgers = {}
    for name, (score_name, weight_fn) in strategies.items():
        ledgers[name] = run_book(_books(test, saved_scores[score_name]), weight_fn)
    rank_frame = pd.DataFrame(rank_rows)
    rank_frame.to_csv(ROOT / "rank_ic_weekly.csv", index=False)
    returns = pd.DataFrame(
        {name: ledger["weekly_return"].to_numpy() for name, ledger in ledgers.items()}
    )
    returns.insert(0, "friday", ledgers["patchtst_hrp"]["friday"])
    returns.to_csv(ROOT / "weekly_returns.csv", index=False)
    finals = {
        name: {
            "final_friday_nav": float(ledger["friday_close_nav"].iloc[-1]),
            "final_friday": str(ledger["friday"].iloc[-1]),
            "weeks": int(len(ledger)),
        }
        for name, ledger in ledgers.items()
    }
    summary = {
        "seed": SEED,
        "book": "top 25, hold through rank 35, same rule for every score",
        "validation_rank_ic": validation_ic,
        "test_mean_rank_ic": {name: float(np.mean(rank_rows[name])) for name in specs},
        "final_friday": finals,
        "temporal_minus_patchtst": {
            "equal_weight": finals["temporal_equal"]["final_friday_nav"]
            - finals["patchtst_equal"]["final_friday_nav"],
            "hrp": finals["temporal_hrp"]["final_friday_nav"]
            - finals["patchtst_hrp"]["final_friday_nav"],
        },
    }
    (ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    from plot import main as draw_charts

    draw_charts()
    print(json.dumps(summary, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run()
