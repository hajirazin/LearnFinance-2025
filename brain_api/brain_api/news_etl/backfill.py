"""Canonical Monday-window backfill into the local DuckDB news store."""

from __future__ import annotations

import fcntl
import logging
from collections.abc import Sequence
from datetime import datetime

from brain_api.news.preparation import exact_missing_windows, prepare_news
from brain_api.news.service import NewsService
from brain_api.news.store import NewsStore
from brain_api.news_etl.jobs import (
    get_or_create_job,
    job_windows_total,
    mark_job,
    news_job_id,
)
from brain_api.news_etl.windows import (
    NewsPurpose,
    missing_session_windows,
    requested_windows,
)

logger = logging.getLogger(__name__)


def run_backfill(
    *,
    symbols: Sequence[str],
    start: datetime,
    end: datetime,
    store: NewsStore,
    service: NewsService | None = None,
    shared: bool = False,
    purpose: NewsPurpose = "monday",
) -> str:
    """Run one worker per job, including across API requests and processes."""
    job_id = news_job_id(start=start, end=end, symbols=symbols, purpose=purpose)
    lock_path = store.db_path.parent / f"backfill-{job_id}.lock"
    with lock_path.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info(
                "news backfill already running job_id=%s; duplicate skipped", job_id
            )
            return job_id
        try:
            return _run_backfill(
                symbols=symbols,
                start=start,
                end=end,
                store=store,
                service=service,
                shared=shared,
                purpose=purpose,
            )
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _run_backfill(
    *,
    symbols: Sequence[str],
    start: datetime,
    end: datetime,
    store: NewsStore,
    service: NewsService | None,
    shared: bool,
    purpose: NewsPurpose,
) -> str:
    """Materialize uncovered Monday or PatchTST session windows."""
    service = service or NewsService(store)
    ordered_symbols = sorted(set(symbols))
    windows = requested_windows(start, end, purpose)
    windows_total = job_windows_total(
        ordered_symbols, start=start, end=end, purpose=purpose
    )
    job = get_or_create_job(
        store,
        start=start,
        end=end,
        symbols=ordered_symbols,
        windows_total=windows_total,
        purpose=purpose,
    )
    job = mark_job(store, job, status="running", error=None)

    def progress(details):
        nonlocal job
        updates = {key: value for key, value in details.items() if key != "phase"}
        job = mark_job(store, job, **updates)

    try:
        prepare_news(
            symbols=ordered_symbols,
            windows=windows,
            store=store,
            service=service,
            shared=shared,
            find_missing=(
                missing_session_windows
                if purpose == "patchtst"
                else exact_missing_windows
            ),
            on_progress=progress,
        )
        mark_job(store, job, status="complete")
        logger.info(
            "news backfill end job_id=%s events_scored=%s",
            job.job_id,
            job.events_scored,
        )
    except Exception as exc:
        logger.error("news backfill failed job_id=%s err=%s", job.job_id, exc)
        mark_job(store, job, status="failed", error=str(exc))
        raise
    return job.job_id
