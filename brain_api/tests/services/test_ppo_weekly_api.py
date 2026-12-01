"""The weekly API persists full evidence and returns only a compact decision."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from tests.services.ppo_weekly_helpers import BODY, RUN

from brain_api.core.ppo_discovery import inference
from brain_api.main import app
from brain_api.routes.inference import ppo_discovery_weekly as route
from brain_api.services import ppo_discovery_weekly as weekly


def test_weekly_route_keeps_state_server_side_and_retries_reuse_it(
    weekly_case, monkeypatch
):
    case = weekly_case
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "state" not in payload and "price_history" not in payload
    assert len(response.content) < 256 * 1024
    assert payload["state_digest"] == case.state.state_digest
    assert payload["model_version"] == "v-one"
    receipt = case.service.decisions.load(RUN, 1)
    assert receipt["state"]["price_history"] == case.state.to_dict()["price_history"]
    record = case.service.experience.load(payload["experience_record_id"])
    assert record.attempt == 1
    assert record.state_digest == payload["state_digest"]
    assert record.state["digest"] == payload["state_digest"]
    assert record.week_end == "2026-09-07"
    record.reward, record.actual_weights = (
        0.02,
        {"CASH": 0.5, case.state.symbols[0]: 0.5},
    )
    case.service.experience.update(record)
    case.loader.side_effect = AssertionError("cached decisions must not reload current")
    case.prepare.side_effect = AssertionError(
        "cached decisions must not refetch evidence"
    )
    restarted = weekly.PPOWeeklyService(base_path=case.tmp_path)
    monkeypatch.setattr(route, "get_weekly_service", lambda: restarted)
    again = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert again.status_code == 200, again.text
    assert again.json() == payload
    assert case.service.experience.load(payload["experience_record_id"]).reward == 0.02
    assert len(case.policy_calls) == 1
    assert case.prepare.call_args.kwargs["artifacts"] is case.loader.return_value


def test_identity_conflict_is_409_without_replacing_saved_decision(weekly_case):
    case = weekly_case
    assert (
        case.client.post("/inference/ppo-discovery/weekly", json=BODY).status_code
        == 200
    )
    changed = {**BODY, "current_weights": {"CASH": 0.9, "S00": 0.1}}
    response = case.client.post("/inference/ppo-discovery/weekly", json=changed)
    assert response.status_code == 409
    assert len(case.policy_calls) == 1


def test_experience_failure_retries_from_saved_decision(weekly_case, monkeypatch):
    case = weekly_case
    store = case.service.experience.store
    calls = []

    def interrupted(record):
        calls.append(record)
        if len(calls) == 1:
            raise OSError("write failed")
        return store(record)

    monkeypatch.setattr(case.service.experience, "store", interrupted)
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 503
    assert case.service.decisions.load(RUN, 1) is not None
    again = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert again.status_code == 200, again.text
    assert (
        len(case.policy_calls) == case.loader.call_count == case.prepare.call_count == 1
    )


def test_duplicate_requests_are_serialized(weekly_case):
    case = weekly_case
    request = weekly.PPOWeeklyRequest.model_validate(BODY)
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(case.service.run, request)
        b = pool.submit(case.service.run, request)
        assert a.result().model_dump() == b.result().model_dump()
    assert case.prepare.call_count == len(case.policy_calls) == 1


def test_stale_attempt_cannot_overwrite_newer_experience(weekly_case):
    case = weekly_case
    assert (
        case.client.post("/inference/ppo-discovery/weekly", json=BODY).status_code
        == 200
    )
    assert (
        case.client.post(
            "/inference/ppo-discovery/weekly", json={**BODY, "attempt": 2}
        ).status_code
        == 200
    )
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 409
    assert case.service.experience.load(RUN + ":ppo_discovery").attempt == 2


def test_large_error_inputs_are_not_echoed_into_responses(weekly_case):
    response = weekly_case.client.post(
        "/inference/ppo-discovery/weekly",
        json={**BODY, "state": {"price_history": ["x" * 10000] * 100}},
    )
    assert response.status_code == 422
    assert len(response.content) < 4096
    weekly_case.loader.assert_not_called()


@pytest.mark.parametrize("count", [418, 512])
def test_full_roster_uses_real_preparation_and_persists_same_mathematics(
    weekly_case, monkeypatch, count
):
    from datetime import date, datetime

    import pandas as pd

    from brain_api.core.ppo_discovery.schemas import CanonicalPPOState
    from brain_api.core.ppo_discovery.synthetic import synthetic_ohlcv
    from brain_api.core.ppo_discovery.universe_snapshot import build_universe_snapshot
    from brain_api.news.alpaca_provider import WindowBatchFetch
    from brain_api.news.service import NewsService
    from brain_api.news.store import NewsStore
    from brain_api.services import ppo_discovery_state as preparation

    case = weekly_case
    symbols = [f"S{i:03d}" for i in range(count)]
    snapshot = build_universe_snapshot(
        symbols, retrieved_at=datetime.fromisoformat(BODY["as_of"])
    )
    frame = synthetic_ohlcv()
    frame.index = pd.bdate_range(end="2026-08-28", periods=len(frame))
    prices = dict.fromkeys(symbols, frame)
    fetches = []

    class EmptyProvider:
        def fetch_window_batch(self, requested, window):
            fetches.append(list(requested))
            return WindowBatchFetch({}, 1, True)

    news = NewsService(NewsStore(case.tmp_path), provider=EmptyProvider())
    monkeypatch.setattr(preparation, "get_news_service", lambda *a: news)
    monkeypatch.setattr(
        preparation, "resolve_universe_snapshot", lambda *a, **kw: snapshot
    )
    monkeypatch.setattr(
        preparation,
        "load_prices_yfinance",
        lambda requested, *a: dict.fromkeys(requested, frame),
    )
    monkeypatch.setattr(
        preparation.RegimeHMMArtifact,
        "from_dict",
        lambda payload: SimpleNamespace(training_cutoff_date=date(2026, 8, 14)),
    )
    monkeypatch.setattr(
        preparation, "live_regime_probabilities", lambda *a, **kw: (0.4, 0.3)
    )
    monkeypatch.setattr(
        weekly, "prepare_ppo_discovery_state", preparation.prepare_ppo_discovery_state
    )
    artifacts = case.loader.return_value
    artifacts.regime_hmm = {"schema_version": 3}
    artifacts.feature_scalers = {
        "encoder_channels": {
            "mean": [0.01, 0.02, 0.03, 0.04],
            "scale": [0.5, 0.6, 0.7, 0.8],
        }
    }
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 200, response.text
    allocation = response.json()
    assert len(response.content) < 256 * 1024
    assert max(map(len, fetches)) <= 40
    assert sorted(s for batch in fetches for s in batch) == symbols
    receipt = case.service.decisions.load(RUN, 1)
    stored_state = CanonicalPPOState.from_dict(receipt["state"])
    assert stored_state.price_history.shape == (512, 250, 4)
    assert stored_state.asset_mask.sum() == count
    assert all(
        not features.has_news and features.query_complete
        for features in stored_state.news_by_symbol.values()
    )
    expected = inference.run_ppo_discovery_inference(
        stored_state, expected_digest=stored_state.state_digest, artifacts=artifacts
    )
    assert allocation["state_digest"] == expected.state_digest
    assert allocation["percentage_weights"] == expected.percentage_weights
    assert allocation["selected_symbols"] == list(expected.selected_symbols)
    assert allocation["explanations"] == expected.explanations
    assert case.loader.call_count == 1
    assert prices  # Synthetic provider boundary; no production prices or model weights.


@pytest.mark.parametrize(
    "stage,status",
    [
        ("model", 503),
        ("news", 422),
        ("prices", 422),
        ("digest", 422),
        ("disk", 503),
        ("large", 422),
    ],
)
def test_failure_stages_never_return_a_tradable_allocation(
    weekly_case, monkeypatch, stage, status
):
    from brain_api.core.ppo_discovery.schemas import PPODiscoveryError
    from brain_api.news.errors import NewsCoverageMissing

    case = weekly_case
    if stage == "model":
        case.loader.side_effect = FileNotFoundError("no current")
    elif stage == "news":
        case.prepare.side_effect = NewsCoverageMissing("missing news")
    elif stage == "prices":
        case.prepare.side_effect = PPODiscoveryError(
            "held asset missing execution price"
        )
    elif stage == "digest":
        case.state.price_history[0, 0, 0] += 1
    elif stage == "disk":
        monkeypatch.setattr(
            case.service.decisions,
            "save",
            Mock(side_effect=OSError("disk unavailable")),
        )
    else:
        monkeypatch.setattr(
            inference, "build_explanations", lambda *a: {"large": "x" * 300000}
        )
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == status, response.text
    assert len(response.content) < 4096
    assert case.service.experience.load(RUN + ":ppo_discovery") is None
    assert case.service.decisions.load(RUN, 1) is None


def test_all_cash_is_a_valid_stored_decision(weekly_case, monkeypatch):
    class CashPolicy:
        def infer_decision(self, state):
            return {"CASH": 1.0}, ()

    monkeypatch.setattr(
        inference, "load_policy_from_artifacts", lambda *a: CashPolicy()
    )
    response = weekly_case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 200, response.text
    assert response.json()["k"] == 0
    assert response.json()["percentage_weights"] == {"CASH": 1.0}
    assert (
        weekly_case.service.experience.load(
            response.json()["experience_record_id"]
        ).attempt
        == 1
    )


def test_invalid_context_is_not_saved(weekly_case):
    case = weekly_case
    case.state.as_of = "2026-08-24T13:00:00+00:00"
    from brain_api.core.ppo_discovery.schemas import (
        sha256_digest,
        state_to_digest_payload,
    )

    case.state.state_digest = sha256_digest(state_to_digest_payload(case.state))
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 422
    assert case.service.decisions.load(RUN, 1) is None


def test_equivalent_timezones_use_the_same_monday_identity(weekly_case):
    case = weekly_case
    shifted = {**BODY, "as_of": "2026-09-01T03:00:00+14:00"}
    response = case.client.post("/inference/ppo-discovery/weekly", json=shifted)
    assert response.status_code == 200, response.text
    record = case.service.experience.load(response.json()["experience_record_id"])
    assert record.week_start == "2026-08-31"
    assert (
        case.client.post("/inference/ppo-discovery/weekly", json=BODY).json()
        == response.json()
    )
    assert len(case.policy_calls) == 1


def test_split_apis_are_deprecated_until_retirement_gate_is_verified():
    paths = app.openapi()["paths"]
    assert paths["/signals/ppo-discovery/state"]["post"]["deprecated"] is True
    assert paths["/inference/ppo-discovery"]["post"]["deprecated"] is True
    assert not paths["/inference/ppo-discovery/weekly"]["post"].get("deprecated", False)


def test_corrupt_experience_is_not_reported_as_durable_success(weekly_case):
    case = weekly_case
    response = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert response.status_code == 200
    record = case.service.experience.load(response.json()["experience_record_id"])
    record.state["price_history"][0][0][0] += 1
    case.service.experience.update(record)
    again = case.client.post("/inference/ppo-discovery/weekly", json=BODY)
    assert again.status_code == 409
    assert len(case.policy_calls) == 1
