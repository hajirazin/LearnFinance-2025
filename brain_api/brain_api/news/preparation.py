"""Shared HF-first preparation of externally requested news requirements."""

from __future__ import annotations

import fcntl
import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from brain_api.core.config import get_hf_news_sentiment_repo
from brain_api.news.errors import NewsCoverageMissing, NewsWindowNotClosed
from brain_api.news.models import NewsWindow
from brain_api.news.service import NewsService
from brain_api.news.store import NewsStore, utcnow
from brain_api.news.sync import NewsSyncError, sync_news

logger = logging.getLogger(__name__)
SYMBOL_BATCH_SIZE = 40
MissingNewsCheck = Callable[
    [NewsStore, Sequence[str], Sequence[NewsWindow]], list[tuple[str, NewsWindow]]
]
_locks: dict[Path, threading.Lock] = {}
_registry_lock = threading.Lock()
_assessment_only = ContextVar("news_assessment_only", default=False)


@contextmanager
def assess_news_only():
    """Keep nested universe-screening calls observational during preflight."""
    token = _assessment_only.set(True)
    try:
        yield
    finally:
        _assessment_only.reset(token)


@dataclass(frozen=True)
class NewsPreparationResult:
    news_commit: str | None
    windows_total: int
    windows_done: int
    events_prepared: int


def exact_missing_windows(store, symbols, windows):
    """Use the existing exact-window coverage contract."""
    return [
        (symbol, NewsWindow(start, end))
        for symbol, start, end in store.missing_coverage(symbols, windows)
    ]


@contextmanager
def _ownership(store, check_cancelled):
    path = store.db_path.resolve()
    with _registry_lock:
        lock = _locks.setdefault(path, threading.Lock())
    while not lock.acquire(timeout=0.1):
        check_cancelled()
    try:
        with path.with_suffix(".prepare.lock").open("a") as handle:
            while True:
                check_cancelled()
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    except BaseException as exc:
        logger.error(
            "news preparation failed store=%s error_type=%s",
            path.name,
            type(exc).__name__,
        )
        raise
    finally:
        lock.release()


def prepare_news(
    *,
    symbols: Sequence[str],
    windows: Sequence[NewsWindow],
    store: NewsStore,
    service: NewsService | None = None,
    shared: bool = True,
    find_missing: MissingNewsCheck = exact_missing_windows,
    check_cancelled: Callable[[], None] | None = None,
    on_progress: Callable[[dict], None] | None = None,
) -> NewsPreparationResult:
    """Restore, fill uncovered requirements, validate, then publish.

    Window construction and consumer-specific usability checks belong to callers.
    The injected missing-cell check preserves existing coverage semantics without
    introducing model identities into preparation. Local-only jobs retain their
    existing ``shared=False`` behavior. No reader may infer success from a job
    being accepted; this function returns only after verification/publication.
    """
    ordered_symbols = sorted(set(symbols))
    ordered_windows = sorted(
        set(windows), key=lambda w: (w.end_inclusive, w.start_exclusive)
    )
    now = utcnow()
    if any(w.end_inclusive > now for w in ordered_windows):
        raise NewsWindowNotClosed("cannot prepare a news window ending in the future")
    total = len(ordered_symbols) * len(ordered_windows)
    if not total:
        return NewsPreparationResult(None, total, total, 0)

    def cancelled():
        if check_cancelled is not None:
            check_cancelled()

    def progress(**details):
        if on_progress is not None:
            on_progress(details)

    cancelled()
    if _assessment_only.get():
        missing = find_missing(store, ordered_symbols, ordered_windows)
        if missing:
            symbol, window = missing[0]
            raise NewsCoverageMissing(
                f"Missing compatible news coverage for {len(missing)} cells; "
                f"first {symbol}@{window.end_inclusive.isoformat()}. "
                "Preflight assesses stored evidence without fetching or scoring."
            )
        return NewsPreparationResult(None, total, total, 0)
    with _ownership(store, cancelled):
        if (
            shared
            and os.environ.get("STORAGE_BACKEND", "").strip().lower() == "hf_first"
            and not get_hf_news_sentiment_repo()
        ):
            raise NewsSyncError(
                "HF-first news preparation requires HF_NEWS_SENTIMENT_REPO"
            )
        progress(phase="restoring_news", windows_total=total)
        commit = sync_news(store) if shared else None
        cancelled()
        missing = set(find_missing(store, ordered_symbols, ordered_windows))
        done = total - len(missing)
        events = 0
        logger.info(
            "news preparation skip-summary pending_cells=%s done=%s/%s",
            len(missing),
            done,
            total,
        )
        progress(
            phase="preparing_news",
            windows_done=done,
            windows_total=total,
            events_scored=0,
        )
        # Create/load the scorer only after shared evidence has been restored.
        materializer = service
        for window in ordered_windows:
            pending = [s for s in ordered_symbols if (s, window) in missing]
            for offset in range(0, len(pending), SYMBOL_BATCH_SIZE):
                cancelled()
                batch = pending[offset : offset + SYMBOL_BATCH_SIZE]
                remaining = {s for s, _ in find_missing(store, batch, [window])}
                batch = [s for s in batch if s in remaining]
                if not batch:
                    continue
                materializer = materializer or NewsService(store)
                _coverage, prepared_events = materializer.materialize(batch, window)
                if find_missing(store, batch, [window]):
                    raise NewsCoverageMissing(
                        f"News coverage cells remain unusable after fetching at {window.end_inclusive.isoformat()}"
                    )
                events += len(prepared_events)
                done += len(batch)
                logger.info(
                    "news preparation window_end=%s batch=%s events=%s done=%s/%s",
                    window.end_inclusive.isoformat(),
                    len(batch),
                    len(prepared_events),
                    done,
                    total,
                )
                progress(
                    phase="preparing_news",
                    windows_done=done,
                    windows_total=total,
                    events_scored=events,
                    last_completed_symbol=batch[-1],
                    last_completed_window_end=window.end_inclusive,
                )
        cancelled()
        unresolved = find_missing(store, ordered_symbols, ordered_windows)
        if unresolved:
            raise NewsCoverageMissing(
                f"{len(unresolved)} news coverage cells remain unusable after fetching"
            )
        progress(
            phase="publishing_news",
            windows_done=total,
            windows_total=total,
            events_scored=events,
        )
        # Publication finishes its local bookkeeping even if cancellation arrives
        # during the remote commit. Subsequent caller cancellation cannot undo it.
        cancelled()
        if shared:
            commit = sync_news(store, publish=True)
        logger.info(
            "news preparation completed windows=%s events=%s news_commit=%s",
            total,
            events,
            commit,
        )
        return NewsPreparationResult(commit, total, total, events)
