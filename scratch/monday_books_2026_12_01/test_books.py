"""Compounding and weight rules for the Monday books."""

import pandas as pd

from books import WeekBook, equal_weights, run_book, score_weights


def _week(monday, friday, opens, closes, scores) -> WeekBook:
    return WeekBook(
        pd.Timestamp(monday),
        pd.Timestamp(friday),
        opens,
        closes,
        scores,
        pd.DataFrame(),
    )


def test_equal_weight_book_compounds_from_ten_thousand():
    first = _week(
        "2026-01-05",
        "2026-01-09",
        {"AAA": 10.0, "BBB": 20.0},
        {"AAA": 11.0, "BBB": 20.0},
        {"AAA": 2.0, "BBB": 1.0},
    )
    second = _week(
        "2026-01-12",
        "2026-01-16",
        {"AAA": 12.0, "BBB": 20.0},
        {"AAA": 12.0, "BBB": 22.0},
        {"AAA": 2.0, "BBB": 1.0},
    )
    # Only two names, so sticky top-25 keeps both.
    ledger = run_book([first, second], lambda names, _week: equal_weights(names))
    assert ledger["monday_open_nav"].iloc[0] == 10_000
    assert ledger["friday_close_nav"].iloc[0] == 10_500
    assert ledger["monday_open_nav"].iloc[1] == 11_000
    assert (
        abs(score_weights(["AAA", "BBB"], {"AAA": 1.0, "BBB": 1.0})["AAA"] - 0.5)
        < 1e-12
    )
