"""Prepare US completed-session sentiment before the weekly trading window."""

from datetime import UTC, date, datetime, timedelta

from brain_api.core.patchtst.calendar import load_patchtst_calendar
from brain_api.news.patchtst import load_session_sentiment, session_news_window
from brain_api.news.preparation import prepare_news
from brain_api.news.store import NewsStore
from brain_api.news_etl.windows import missing_session_windows


def refresh_patchtst_news(store: NewsStore, *, session_date: date) -> str | None:
    from brain_api.universe.halal import get_halal_universe
    from brain_api.universe.halal_new import get_halal_new_universe

    calendar = load_patchtst_calendar(
        "us", session_date - timedelta(days=9), session_date
    )
    if session_date not in calendar.sessions.date:
        return None
    broad = {item["symbol"] for item in get_halal_new_universe()["stocks"]}
    legacy = {item["symbol"] for item in get_halal_universe()["stocks"]}
    symbols = sorted(broad | legacy)
    if not symbols:
        raise ValueError("PatchTST news refresh resolved no symbols")
    closed = calendar.closes[calendar.closes <= datetime.now(UTC)]
    if closed.empty or closed.index[-1].date() != session_date:
        raise ValueError(f"US session {session_date} has not closed")
    result = prepare_news(
        symbols=symbols,
        windows=[session_news_window(close) for close in closed],
        store=store,
        find_missing=missing_session_windows,
    )
    latest = load_session_sentiment(store, symbols, closed.iloc[-1:]).iloc[0].dropna()
    if len(set(latest.index) & broad) < 15 or len(set(latest.index) & legacy) < 10:
        raise ValueError(
            f"Insufficient compatible US PatchTST news coverage at {session_date}"
        )
    return result.news_commit
