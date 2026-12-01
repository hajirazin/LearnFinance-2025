"""The real Temporal activity calls the real weekly HTTP route without a socket."""

from contextlib import contextmanager

import pytest
from temporalio.contrib.pydantic import pydantic_data_converter
from tests.services.ppo_weekly_helpers import BODY

from brain_api.core.ppo_discovery.synthetic import make_synthetic_state


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [418, 512])
async def test_actual_activity_api_bridge_has_only_small_temporal_payloads(
    weekly_case, monkeypatch, count
):
    from pathlib import Path

    # The activity is the repository's actual worker implementation.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "temporal"))
    from activities import ppo_discovery_inference as activity

    case = weekly_case
    state = make_synthetic_state(count)
    case.prepare.return_value = state
    calls = []

    @contextmanager
    def heartbeat(*details):
        calls.append(details)
        yield

    monkeypatch.setattr(activity, "heartbeat_until_done", heartbeat)
    monkeypatch.setattr(activity.httpx, "Client", lambda **kw: case.client)
    result = activity.prepare_and_infer_ppo_discovery(
        BODY["as_of"], BODY["run_id"], BODY["attempt"], BODY["current_weights"]
    )
    assert result.experience_record_id == BODY["run_id"] + ":ppo_discovery"
    assert result.decision_ref
    assert calls
    args = await pydantic_data_converter.encode(
        [BODY["as_of"], BODY["run_id"], BODY["attempt"], BODY["current_weights"]]
    )
    outputs = await pydantic_data_converter.encode([result])
    for payload in [*args, *outputs]:
        assert len(payload.SerializeToString()) < 256 * 1024
        assert b"price_history" not in payload.data
    # The large tensor still exists in the API's audit store at full precision.
    receipt = case.service.decisions.load(BODY["run_id"], 1)
    assert receipt["state"]["price_history"] == state.to_dict()["price_history"]
    assert "state" not in result.model_dump()
    assert case.loader.call_count == 1
