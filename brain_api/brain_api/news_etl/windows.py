"""Coverage windows for Monday signals and PatchTST session-close features."""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from brain_api.core.weekly_decision import canonical_monday_windows_contained_in
from brain_api.news.models import HISTORICAL_PATCHTST_NEWS_REVISION_POLICY, NewsWindow
from brain_api.news.patchtst import session_news_window
from brain_api.news.session_preparation import missing_session_news
from brain_api.news.store import NewsStore

NewsPurpose = Literal["monday", "patchtst"]


def requested_windows(
    start: datetime, end: datetime, purpose: NewsPurpose
) -> list[NewsWindow]:
    if start.tzinfo is None or end.tzinfo is None or start >= end:
        raise ValueError("News range must have ordered timezone-aware bounds")
    if purpose == "monday":
        return [
            NewsWindow(lo, hi)
            for lo, hi in canonical_monday_windows_contained_in(start, end)
        ]
    from brain_api.core.patchtst.calendar import load_patchtst_calendar

    calendar = load_patchtst_calendar("us", start.date(), end.date())
    return [
        window
        for close in calendar.closes
        if start < close <= end
        and (window := session_news_window(close)).start_exclusive >= start
    ]


def missing_session_windows(
    store: NewsStore, symbols: Sequence[str], windows: Sequence[NewsWindow]
) -> list[tuple[str, NewsWindow]]:
    return missing_session_news(
        store,
        symbols,
        windows,
        revision_policy=HISTORICAL_PATCHTST_NEWS_REVISION_POLICY,
    )
