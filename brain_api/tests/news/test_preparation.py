"""Shared preparation uses disposable stores and fake external boundaries."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Event

import pytest

from brain_api.news import preparation, sync
from brain_api.news.alpaca_provider import WindowBatchFetch
from brain_api.news.errors import NewsCoverageMissing, NewsWindowNotClosed
from brain_api.news.models import NewsWindow, ProviderArticle
from brain_api.news.service import NewsService
from brain_api.news.store import NewsStore
from brain_api.news.sync import NewsSyncError
from tests.news.test_batch_materialize import FakeScorer

END = datetime(2026, 8, 24, 13, tzinfo=UTC)
WINDOW = NewsWindow(END - timedelta(days=7), END)


class Provider:
    def __init__(self):
        self.calls = []

    def fetch_window_batch(self, symbols, window):
        self.calls.append((list(symbols), window))
        created = window.start_exclusive + timedelta(hours=1)
        return WindowBatchFetch(
            {
                s: [
                    ProviderArticle(
                        "article", s, created, created, "benzinga", "Same", "news"
                    )
                ]
                for s in symbols
            },
            1,
            True,
        )


def service(store):
    provider, scorer = Provider(), FakeScorer()
    return NewsService(store, provider=provider, scorer=scorer), provider, scorer


def test_published_evidence_restores_without_provider_or_scorer(shared_hub, tmp_path):
    first = NewsStore(tmp_path / "publisher")
    sync.sync_news(first, seed=True)
    first_service, provider, scorer = service(first)
    published = preparation.prepare_news(
        symbols=["AAA", "BBB"], windows=[WINDOW], store=first, service=first_service
    )
    assert len(provider.calls) == 1
    assert scorer.texts_seen == ["Same news"]
    second = NewsStore(tmp_path / "reader")
    second_service, provider, scorer = service(second)
    restored = preparation.prepare_news(
        symbols=["AAA", "BBB"], windows=[WINDOW], store=second, service=second_service
    )
    assert restored.news_commit == published.news_commit
    assert restored.windows_done == 2
    assert provider.calls == []
    assert scorer.texts_seen == []
    assert len(second_service.query(["AAA", "BBB"], WINDOW)[1]) == 2


def test_only_missing_cells_are_fetched_in_batches_of_40(tmp_path):
    store = NewsStore(tmp_path)
    news, provider, scorer = service(store)
    preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news, shared=False
    )
    symbols = ["AAA", *[f"S{i:03}" for i in range(81)]]
    result = preparation.prepare_news(
        symbols=symbols, windows=[WINDOW], store=store, service=news, shared=False
    )
    assert [len(s) for s, _ in provider.calls] == [1, 40, 40, 1]
    assert all("AAA" not in s for s, _ in provider.calls[1:])
    assert result.windows_done == len(symbols)
    assert scorer.texts_seen == ["Same news"]
    preparation.prepare_news(
        symbols=symbols, windows=[WINDOW], store=store, service=news, shared=False
    )
    assert len(provider.calls) == 4


def test_restore_failure_does_not_fall_back_to_provider(tmp_path, monkeypatch):
    store = NewsStore(tmp_path)
    news, provider, scorer = service(store)

    def fail(*args, **kwargs):
        raise NewsSyncError("HF unavailable")

    monkeypatch.setattr(preparation, "sync_news", fail)
    with pytest.raises(NewsSyncError, match="HF unavailable"):
        preparation.prepare_news(
            symbols=["AAA"], windows=[WINDOW], store=store, service=news
        )
    assert not provider.calls and not scorer.texts_seen


def test_failed_publication_retries_without_fetching_or_scoring(
    shared_hub, tmp_path, monkeypatch
):
    store = NewsStore(tmp_path)
    sync.sync_news(store, seed=True)
    news, provider, scorer = service(store)
    calls = []

    def flaky_sync(store, *, publish=False):
        calls.append(publish)
        if publish and calls.count(True) == 1:
            raise NewsSyncError("upload failed")
        return sync.sync_news(store, publish=publish)

    monkeypatch.setattr(preparation, "sync_news", flaky_sync)
    with pytest.raises(NewsSyncError, match="upload failed"):
        preparation.prepare_news(
            symbols=["AAA"], windows=[WINDOW], store=store, service=news
        )
    assert store.get_coverage("AAA", WINDOW) is not None
    result = preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news
    )
    assert result.news_commit
    assert len(provider.calls) == 1
    assert scorer.texts_seen == ["Same news"]


def test_future_windows_fail_before_restore_or_fetch(tmp_path, monkeypatch):
    store = NewsStore(tmp_path)
    news, provider, _ = service(store)
    monkeypatch.setattr(
        preparation, "sync_news", lambda *a, **kw: pytest.fail("unexpected sync")
    )
    future = NewsWindow(
        datetime(2099, 1, 1, tzinfo=UTC), datetime(2099, 1, 2, tzinfo=UTC)
    )
    with pytest.raises(NewsWindowNotClosed):
        preparation.prepare_news(
            symbols=["AAA"], windows=[future], store=store, service=news
        )
    assert not provider.calls


def test_materialize_cannot_claim_success_without_coverage(tmp_path):
    store = NewsStore(tmp_path)

    class BrokenService:
        def materialize(self, symbols, window):
            return [], []

    with pytest.raises(NewsCoverageMissing):
        preparation.prepare_news(
            symbols=["AAA"],
            windows=[WINDOW],
            store=store,
            service=BrokenService(),
            shared=False,
        )


def test_different_window_jobs_never_materialize_concurrently(tmp_path):
    store = NewsStore(tmp_path)
    news, provider, _ = service(store)
    entered, release, queued = Event(), Event(), Event()
    original = provider.fetch_window_batch

    def blocking(symbols, window):
        if window == WINDOW:
            entered.set()
            assert release.wait(5)
        else:
            assert release.is_set()
        return original(symbols, window)

    provider.fetch_window_batch = blocking
    other = NewsWindow(
        WINDOW.start_exclusive - timedelta(days=7), WINDOW.start_exclusive
    )

    def second():
        queued.set()
        return preparation.prepare_news(
            symbols=["AAA"], windows=[other], store=store, service=news, shared=False
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            preparation.prepare_news,
            symbols=["AAA"],
            windows=[WINDOW],
            store=store,
            service=news,
            shared=False,
        )
        assert entered.wait(5)
        later = pool.submit(second)
        assert queued.wait(5)
        release.set()
        assert first.result().windows_done == later.result().windows_done == 1


def test_cancellation_preserves_completed_batches(tmp_path):
    store = NewsStore(tmp_path)
    news, provider, _ = service(store)

    def cancel():
        if provider.calls:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        preparation.prepare_news(
            symbols=[f"S{i:03}" for i in range(41)],
            windows=[WINDOW],
            store=store,
            service=news,
            shared=False,
            check_cancelled=cancel,
        )
    assert len(provider.calls) == 1
    assert len(store.covered_symbols([f"S{i:03}" for i in range(41)], WINDOW)) == 40


def test_repeat_request_reuses_partitions_without_upload(
    shared_hub, tmp_path, monkeypatch
):
    store = NewsStore(tmp_path)
    sync.sync_news(store, seed=True)
    news, provider, scorer = service(store)
    preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news
    )
    download = sync._download
    requests = []

    def manifest_only(repo, revision, name, token):
        requests.append(name)
        assert name.endswith("manifest.json"), "unchanged partition downloaded again"
        return download(repo, revision, name, token)

    monkeypatch.setattr(sync, "_download", manifest_only)
    monkeypatch.setattr(
        shared_hub,
        "create_commit",
        lambda *a, **kw: pytest.fail("unchanged data uploaded"),
    )
    preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news
    )
    assert requests
    assert len(provider.calls) == 1
    assert scorer.texts_seen == ["Same news"]


@pytest.mark.parametrize("status", [409, 412])
def test_publication_conflict_retries_parent_commit_without_reingestion(
    shared_hub, tmp_path, monkeypatch, status
):
    from huggingface_hub.errors import HfHubHTTPError
    from requests import Response

    store = NewsStore(tmp_path)
    sync.sync_news(store, seed=True)
    news, provider, scorer = service(store)
    commit = shared_hub.create_commit
    parents = []

    def conflict_once(*args, **kwargs):
        parents.append(kwargs["parent_commit"])
        if len(parents) == 1:
            shared_hub.sha = "concurrent-parent"
            response = Response()
            response.status_code = status
            raise HfHubHTTPError("conflicting publication", response=response)
        return commit(*args, **kwargs)

    monkeypatch.setattr(shared_hub, "create_commit", conflict_once)
    result = preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news
    )
    assert result.news_commit == shared_hub.sha
    assert parents == ["1", "concurrent-parent"]
    assert len(provider.calls) == 1
    assert scorer.texts_seen == ["Same news"]


@pytest.mark.parametrize("stage", ["provider", "scoring"])
def test_failed_batch_is_explicit_and_retry_reuses_completed_work(
    tmp_path, monkeypatch, stage
):
    from brain_api.news.errors import NewsProviderError, SentimentScoringError

    store = NewsStore(tmp_path)
    news, provider, scorer = service(store)
    first = preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news, shared=False
    )
    assert first.windows_done == 1
    original = (
        provider.fetch_window_batch if stage == "provider" else scorer.score_texts
    )
    calls = []

    def fail_once(*args):
        calls.append(1)
        if len(calls) == 1:
            error = NewsProviderError if stage == "provider" else SentimentScoringError
            raise error("temporary failure")
        return original(*args)

    if stage == "provider":
        monkeypatch.setattr(provider, "fetch_window_batch", fail_once)
    else:
        # A new text must miss the existing successful score cache.
        from dataclasses import replace

        fetch = provider.fetch_window_batch

        def different_text(symbols, window):
            result = fetch(symbols, window)
            return WindowBatchFetch(
                {
                    s: [replace(a, headline="Different") for a in articles]
                    for s, articles in result.articles_by_symbol.items()
                },
                1,
                True,
            )

        monkeypatch.setattr(provider, "fetch_window_batch", different_text)
        monkeypatch.setattr(scorer, "score_texts", fail_once)
    with pytest.raises(
        (NewsProviderError, SentimentScoringError), match="temporary failure"
    ):
        preparation.prepare_news(
            symbols=["AAA", "BBB"],
            windows=[WINDOW],
            store=store,
            service=news,
            shared=False,
        )
    assert store.get_coverage("AAA", WINDOW) is not None
    assert store.get_coverage("BBB", WINDOW) is None
    result = preparation.prepare_news(
        symbols=["AAA", "BBB"],
        windows=[WINDOW],
        store=store,
        service=news,
        shared=False,
    )
    assert result.windows_done == 2
    assert all("AAA" not in symbols for symbols, _ in provider.calls[1:])


def test_overlapping_requests_recheck_after_wait_and_do_not_score_twice(tmp_path):
    store = NewsStore(tmp_path)
    first_service, first_provider, first_scorer = service(store)
    second_service, second_provider, second_scorer = service(store)
    scoring, release, waiting = Event(), Event(), Event()
    original = first_scorer.score_texts

    def blocked_score(texts):
        scoring.set()
        assert release.wait(5)
        return original(texts)

    first_scorer.score_texts = blocked_score
    checks = []

    def check_waiter():
        checks.append(1)
        if len(checks) >= 2:
            waiting.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            preparation.prepare_news,
            symbols=["AAA"],
            windows=[WINDOW],
            store=store,
            service=first_service,
            shared=False,
        )
        assert scoring.wait(5)
        second = pool.submit(
            preparation.prepare_news,
            symbols=["AAA"],
            windows=[WINDOW],
            store=store,
            service=second_service,
            shared=False,
            check_cancelled=check_waiter,
        )
        try:
            assert waiting.wait(5), (
                "second request did not wait for preparation ownership"
            )
            assert not second.done()
        finally:
            release.set()
        assert first.result().windows_done == second.result().windows_done == 1
    assert len(first_provider.calls) == 1
    assert second_provider.calls == []
    assert first_scorer.texts_seen == ["Same news"]
    assert second_scorer.texts_seen == []


def test_cancellation_before_publication_keeps_dirty_work_for_retry(
    shared_hub, tmp_path
):
    from brain_api.core.training_utils import TrainingCancelledError

    store = NewsStore(tmp_path)
    initial = sync.sync_news(store, seed=True)
    news, provider, scorer = service(store)
    cancel = Event()

    def progress(details):
        if details["phase"] == "publishing_news":
            cancel.set()

    def cancelled():
        if cancel.is_set():
            raise TrainingCancelledError("shutdown")

    with pytest.raises(TrainingCancelledError):
        preparation.prepare_news(
            symbols=["AAA"],
            windows=[WINDOW],
            store=store,
            service=news,
            on_progress=progress,
            check_cancelled=cancelled,
        )
    assert shared_hub.sha == initial
    assert store.get_coverage("AAA", WINDOW) is not None
    result = preparation.prepare_news(
        symbols=["AAA"], windows=[WINDOW], store=store, service=news
    )
    assert result.news_commit != initial
    assert len(provider.calls) == 1
    assert scorer.texts_seen == ["Same news"]
