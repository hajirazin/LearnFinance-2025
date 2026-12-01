"""Combined PPO activity keeps tensor state out of Temporal."""

from contextlib import contextmanager

import httpx
import pytest
from temporalio.exceptions import ApplicationError

from activities import ppo_discovery_inference as module
from models.ppo_discovery import PPOWeeklyInferenceResponse

PAYLOAD = {
    "model_type": "ppo_discovery",
    "model_version": "v1",
    "universe": "halal_new",
    "selected_symbols": [],
    "selection_order": [],
    "k": 0,
    "percentage_weights": {"CASH": 1.0},
    "state_digest": "sha256:a",
    "evidence_manifest_sha256": "sha256:b",
    "decision_ref": "ppo_discovery:abc:1",
    "experience_record_id": "paper:halal_new:2026-08-31:ppo_discovery",
}


@pytest.fixture
def call_activity(monkeypatch):
    calls = []

    @contextmanager
    def heartbeat(*details):
        calls.append({"heartbeat": details})
        yield

    monkeypatch.setattr(module, "heartbeat_until_done", heartbeat)
    real_client = httpx.Client

    def run(status=200, payload=None):
        def handle(request):
            import json

            calls.append(
                {"path": request.url.path, "body": json.loads(request.content)}
            )
            return httpx.Response(status, json=PAYLOAD if payload is None else payload)

        monkeypatch.setattr(
            module.httpx,
            "Client",
            lambda **kw: real_client(
                base_url="http://test", transport=httpx.MockTransport(handle)
            ),
        )
        result = module.prepare_and_infer_ppo_discovery(
            "2026-08-31T09:00:00-04:00", "paper:halal_new:2026-08-31", 1, {"CASH": 1.0}
        )
        return result, calls

    return run


def test_activity_calls_only_combined_api(call_activity):
    result, calls = call_activity()
    assert isinstance(result, PPOWeeklyInferenceResponse)
    posts = [c for c in calls if "path" in c]
    assert len(posts) == 1
    assert posts[0]["path"] == "/inference/ppo-discovery/weekly"
    assert "state" not in posts[0]["body"]
    assert result.decision_ref == PAYLOAD["decision_ref"]


@pytest.mark.parametrize("status", [409, 422])
def test_permanent_failure_has_small_non_retryable_details(call_activity, status):
    with pytest.raises(ApplicationError) as error:
        call_activity(status, {"detail": "x" * 1_000_000})
    assert error.value.non_retryable
    assert len(str(error.value)) < 4096


def test_transient_failure_can_retry(call_activity):
    with pytest.raises(ApplicationError) as error:
        call_activity(503, {"detail": "temporary"})
    assert not error.value.non_retryable


def test_large_allocation_does_not_reenter_temporal(call_activity):
    with pytest.raises(ApplicationError) as error:
        call_activity(
            payload={
                **PAYLOAD,
                "explanations": {"unexpected_tensor": ["x" * 10000] * 100},
            }
        )
    assert error.value.non_retryable
    assert len(str(error.value)) < 4096


def test_missing_persistence_references_is_not_a_success(call_activity):
    payload = {k: v for k, v in PAYLOAD.items() if k != "decision_ref"}
    with pytest.raises(ApplicationError) as error:
        call_activity(payload=payload)
    assert error.value.non_retryable
