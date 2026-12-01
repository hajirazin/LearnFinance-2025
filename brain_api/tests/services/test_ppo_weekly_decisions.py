"""Decision receipts are immutable, isolated, and safe to retry."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from brain_api.storage.ppo_discovery.decisions import (
    PPODiscoveryDecisionStorage,
    PPOWeeklyConflict,
)

RUN = "paper:halal_new:2026-08-31"


def test_receipt_roundtrip_and_immutable_attempt(tmp_path):
    store = PPODiscoveryDecisionStorage(tmp_path)
    receipt = {
        "run_id": RUN,
        "attempt": 1,
        "request_sha256": "same",
        "state": {"price_history": [1.0]},
        "allocation": {"state_digest": "abc"},
    }
    with store.lock_run(RUN):
        ref = store.save(RUN, 1, receipt)
        assert store.load(RUN, 1) == receipt
        assert store.save(RUN, 1, receipt) == ref
        with pytest.raises(PPOWeeklyConflict):
            store.save(RUN, 1, {**receipt, "request_sha256": "different"})
    assert ref.startswith("ppo_discovery:")
    assert "/" not in ref
    assert store.latest_attempt(RUN) == 1
    assert store.load(RUN, 2) is None


def test_tampered_receipt_is_explicit(tmp_path):
    store = PPODiscoveryDecisionStorage(tmp_path)
    store.save(RUN, 1, {"run_id": RUN, "attempt": 1, "state": {"value": 1}})
    path = next((tmp_path / "ppo_discovery" / "decisions").rglob("attempt-1.json"))
    payload = json.loads(path.read_text())
    payload["record"]["state"]["value"] = 2
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        store.load(RUN, 1)


def test_same_run_serializes_across_attempts(tmp_path):
    store = PPODiscoveryDecisionStorage(tmp_path)
    first, release, second = Event(), Event(), Event()

    def owner():
        with store.lock_run(RUN):
            first.set()
            assert release.wait(5)

    def waiter():
        with store.lock_run(RUN):
            second.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(owner)
        assert first.wait(5)
        b = pool.submit(waiter)
        try:
            assert not second.wait(0.1)
        finally:
            release.set()
        a.result(5)
        b.result(5)
    assert second.is_set()
