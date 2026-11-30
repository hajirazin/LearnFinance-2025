"""Canonical Monday requirements shared by historical allocator callers."""

from brain_api.core.weekly_decision import (
    monday_cutoff_for_actor_friday,
    monday_window_bounds,
)
from brain_api.news.models import NewsWindow


def monday_windows_for_actor_cutoffs(cutoffs) -> list[NewsWindow]:
    return [
        NewsWindow(
            *monday_window_bounds(monday_cutoff_for_actor_friday(cutoff.date()).date())
        )
        for cutoff in cutoffs
    ]
