"""Session-close requirements around the shared news preparation workflow."""

from collections.abc import Sequence
from datetime import datetime
from functools import partial

import pandas as pd

from brain_api.news.models import NEWS_ARCHIVE_START_ISO, NewsRevisionPolicy, NewsWindow
from brain_api.news.patchtst import load_session_sentiment, session_news_window
from brain_api.news.preparation import prepare_news
from brain_api.news.store import NewsStore


def missing_session_news(
    store: NewsStore,
    symbols: Sequence[str],
    windows: Sequence[NewsWindow],
    *,
    revision_policy: NewsRevisionPolicy = "point_in_time",
) -> list[tuple[str, NewsWindow]]:
    if not windows or not symbols:
        return []
    closes = pd.Series([window.end_inclusive for window in windows])
    sentiments = load_session_sentiment(
        store, symbols, closes, revision_policy=revision_policy
    )
    return [
        (symbol, windows[index])
        for index in range(len(windows))
        for symbol in sentiments.columns[sentiments.iloc[index].isna()]
    ]


def prepare_session_news(
    *,
    symbols,
    closes,
    store,
    revision_policy: NewsRevisionPolicy = "point_in_time",
    check_cancelled=None,
    on_progress=None,
):
    # Pre-archive warmup remains unavailable, exactly as in historical input loading.
    # Callers supply the sessions used by their context windows, excluding price warmup.
    archive = datetime.fromisoformat(NEWS_ARCHIVE_START_ISO)
    windows = [
        window
        for close in closes
        if (window := session_news_window(close)).start_exclusive >= archive
    ]
    return prepare_news(
        symbols=symbols,
        windows=windows,
        store=store,
        find_missing=partial(missing_session_news, revision_policy=revision_policy),
        check_cancelled=check_cancelled,
        on_progress=on_progress,
    )
