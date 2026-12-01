"""Exercise consumer input loading against real disposable news evidence."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd

from brain_api.core.patchtst import weekly_data
from brain_api.core.patchtst.calendar import training_calendar
from brain_api.core.patchtst.config import US_WEEKLY_CONFIG
from brain_api.news import preparation
from brain_api.news.patchtst import load_session_sentiment
from brain_api.news.store import NewsStore
from tests.news.test_preparation import service


def test_direct_patchtst_inputs_prepare_missing_session_news(tmp_path, monkeypatch):
    store = NewsStore(tmp_path)
    news, provider, scorer = service(store)
    monkeypatch.setattr(preparation, "NewsService", lambda store: news)
    start, end = date(2026, 8, 24), date(2026, 8, 28)
    config = replace(US_WEEKLY_CONFIG, context_calendar_days=7)
    calendar = training_calendar("us", start, end)
    prices = {
        "AAA": pd.DataFrame(
            {"close": 100 + np.arange(len(calendar.sessions)), "volume": 1000.0},
            index=calendar.sessions,
        )
    }
    inputs = weekly_data.load_weekly_training_inputs(
        ["AAA"], start, end, config, lambda *a: prices, store=store
    )
    assert provider.calls, (
        "direct training must prepare missing news before building features"
    )
    assert scorer.texts_seen == ["Same news"]
    sentiment = load_session_sentiment(store, ["AAA"], calendar.closes.iloc[-1:])
    np.testing.assert_allclose(
        inputs.features["AAA"][-1, config.feature_names.index("news_sentiment")],
        sentiment.iloc[-1, 0],
    )
    first_calls = list(provider.calls)
    weekly_data.load_weekly_training_inputs(
        ["AAA"], start, end, config, lambda *a: prices, store=store
    )
    assert provider.calls == first_calls


def test_direct_sac_api_prepares_historical_news_before_fit(tmp_path, monkeypatch):
    from datetime import datetime
    from types import SimpleNamespace

    from fastapi.testclient import TestClient

    from brain_api.core.sac.readiness import SACReadinessIssue, SACTrainingReadiness
    from brain_api.main import app
    from brain_api.news.models import NewsWindow
    from brain_api.routes.training.sac import full
    from tests.news.test_preparation import WINDOW

    store = NewsStore(tmp_path)
    news, provider, scorer = service(store)
    monkeypatch.setattr(preparation, "NewsService", lambda store: news)
    bucket = SimpleNamespace(
        bucket_name="sac_halal",
        symbols_resolver=lambda: ["AAA"],
        symbol_validator=None,
        local_storage_class=lambda: SimpleNamespace(base_path=tmp_path),
    )
    monkeypatch.setattr(full, "get_bucket", lambda *a: bucket)
    monkeypatch.setattr(full, "get_prior_metadata_for_bucket", lambda **kw: None)
    monkeypatch.setattr(full, "try_load_existing_train_metadata", lambda **kw: None)
    monkeypatch.setattr(
        full,
        "resolve_sac_training_window",
        lambda: (date(2020, 1, 1), date(2026, 8, 28)),
    )
    monkeypatch.setattr(full, "sac_compute_version", lambda *a, **kw: "test-version")

    def assess(universe, *, force):
        missing = (
            []
            if store.get_coverage("AAA", WINDOW)
            else [SACReadinessIssue("news", "missing", "AAA")]
        )
        return SACTrainingReadiness.from_issues(
            universe=universe,
            symbols=["AAA"],
            missing=missing,
            errors=[],
            news_backfill_start=WINDOW.start_exclusive.isoformat(),
            news_backfill_end=WINDOW.end_inclusive.isoformat(),
        )

    monkeypatch.setattr(full, "assess_sac_training_readiness", assess)
    fits = []

    def fit(**kwargs):
        window = NewsWindow(
            datetime.fromisoformat(WINDOW.start_exclusive.isoformat()),
            WINDOW.end_inclusive,
        )
        assert len(news.query(["AAA"], window)[1]) == 1
        fits.append(kwargs["symbols"])

    monkeypatch.setattr(full, "_run_sac_full_training", fit)
    response = TestClient(app).post("/train/sac/full", json={"universe": "halal"})
    assert response.status_code == 202, response.text
    assert fits == [["AAA"]]
    assert len(provider.calls) == 1
    assert scorer.texts_seen == ["Same news"]


def test_sac_ppo_and_patchtst_reuse_shared_evidence(shared_hub, tmp_path, monkeypatch):
    from datetime import timedelta
    from types import SimpleNamespace

    from fastapi import HTTPException
    from fastapi.testclient import TestClient

    from brain_api.core.patchtst import weekly_inference
    from brain_api.main import app
    from brain_api.news.models import NewsWindow
    from brain_api.news.sync import sync_news
    from brain_api.routes.news import endpoints
    from brain_api.services import ppo_discovery_state as ppo_discovery
    from tests.news.test_preparation import WINDOW

    publisher = NewsStore(tmp_path / "publisher")
    publisher_service, _, _ = service(publisher)
    sync_news(publisher, seed=True)
    preparation.prepare_news(
        symbols=["AAA"],
        windows=[
            WINDOW,
            NewsWindow(
                WINDOW.start_exclusive - timedelta(days=400), WINDOW.end_inclusive
            ),
        ],
        store=publisher,
        service=publisher_service,
    )
    reader = NewsStore(tmp_path / "reader")
    reader_service, provider, scorer = service(reader)
    monkeypatch.setattr(endpoints, "get_news_service", lambda *a, **kw: reader_service)
    monkeypatch.setattr(
        ppo_discovery, "get_news_service", lambda *a, **kw: reader_service
    )
    monkeypatch.setattr(
        ppo_discovery,
        "resolve_universe_snapshot",
        lambda *a, **kw: SimpleNamespace(sorted_symbols=("AAA",)),
    )

    def stop_after_news(**kwargs):
        raise HTTPException(503, "stubbed model boundary reached")

    monkeypatch.setattr(
        ppo_discovery, "load_current_artifacts_for_bucket", stop_after_news
    )
    client = TestClient(app)
    sac_news = client.post(
        "/news/windows/materialize",
        json={
            "symbols": ["AAA"],
            "start_exclusive": WINDOW.start_exclusive.isoformat(),
            "end_inclusive": WINDOW.end_inclusive.isoformat(),
        },
    )
    assert sac_news.status_code == 200, sac_news.text
    assert sac_news.json()["events"][0]["sentiment_score"] == 0.2
    ppo_state = client.post(
        "/signals/ppo-discovery/state",
        json={
            "as_of": WINDOW.end_inclusive.isoformat(),
            "run_id": "test",
            "attempt": 1,
            "current_weights": {"CASH": 1.0},
            "universe": "halal_new",
        },
    )
    assert ppo_state.status_code == 503
    assert ppo_state.json()["detail"] == "stubbed model boundary reached"

    cutoff = date(2026, 8, 21)
    calendar = weekly_inference.inference_calendar("us", cutoff)
    sessions = calendar.sessions[calendar.sessions <= pd.Timestamp(cutoff)]
    prices = {
        "AAA": pd.DataFrame(
            {"close": 100.0 + np.arange(len(sessions)) * 0.1, "volume": 10000.0},
            index=sessions,
        )
    }
    monkeypatch.setattr(
        weekly_inference, "load_prices_yfinance", lambda *a, **kw: prices
    )
    monkeypatch.setattr(
        weekly_inference, "predict_weekly_returns", lambda *a: np.array([0.05])
    )
    predictions = weekly_inference.run_weekly_batch(
        ["AAA"],
        cutoff,
        SimpleNamespace(
            config=US_WEEKLY_CONFIG, version="test", model=None, feature_scaler=None
        ),
        base_path=tmp_path / "reader",
    )
    assert predictions.predictions[0].predicted_weekly_return_pct == 5.0
    assert provider.calls == []
    assert scorer.texts_seen == []


def test_training_without_usable_prices_does_not_prepare_news(monkeypatch):
    import pytest

    from brain_api.core.portfolio_rl import data_loading

    monkeypatch.setattr(
        data_loading,
        "_store",
        lambda *a: pytest.fail("no news is consumed without usable price weeks"),
    )
    for frame in (
        None,
        pd.DataFrame(),
        pd.DataFrame({"close": [100.0]}, index=pd.to_datetime(["2026-08-21"])),
    ):
        assert (
            data_loading.build_rl_training_signals(
                {"AAA": frame}, ["AAA"], date(2026, 8, 1), date(2026, 8, 28)
            )
            == {}
        )
