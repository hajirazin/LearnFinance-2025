"""Prepare historical news inside the existing durable SAC training job."""

from datetime import datetime

from brain_api.core.training_utils import TrainingCancelledError
from brain_api.news.preparation import prepare_news
from brain_api.news.store import NewsStore
from brain_api.news_etl.windows import requested_windows
from brain_api.routes.training.job_registry import cancel_job, fail_job, update_progress


def can_prepare_training_news(readiness):
    """Missing news is repairable; all other readiness failures remain blocking."""
    return bool(
        readiness.news_backfill_start
        and readiness.news_backfill_end
        and not readiness.errors
        and all(issue.source == "news" for issue in readiness.missing)
    )


def run_training_with_prepared_news(*, train, readiness, **kwargs):
    from brain_api.main import shutdown_event

    job_id = kwargs["job_id"]

    def cancelled():
        if shutdown_event.is_set():
            raise TrainingCancelledError("SAC news preparation cancelled")

    try:
        cancelled()
        commit = None
        if can_prepare_training_news(readiness):
            windows = requested_windows(
                datetime.fromisoformat(readiness.news_backfill_start),
                datetime.fromisoformat(readiness.news_backfill_end),
                "monday",
            )
            result = prepare_news(
                symbols=kwargs["symbols"],
                windows=windows,
                store=NewsStore(kwargs["storage"].base_path),
                check_cancelled=cancelled,
                on_progress=lambda details: update_progress(job_id, details),
            )
            commit = result.news_commit
        cancelled()
        train(**kwargs, news_commit=commit)
    except TrainingCancelledError:
        cancel_job(job_id)
    except Exception as exc:
        fail_job(job_id, str(exc))
