"""The combined path has no tensor handoff; legacy histories remain replayable."""

import asyncio

import pytest
from temporalio import workflow
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Replayer

from tests.harness import worker_with_activities
from tests.harness.ppo_discovery import ppo_activities
from workflows.us_ppo_discovery_allocation import USPPODiscoveryAllocationWorkflow


@pytest.mark.parametrize("legacy", [True, False])
async def test_ppo_weekly_complete_workflow_and_replay(monkeypatch, legacy):
    calls = []
    cls = USPPODiscoveryAllocationWorkflow
    with monkeypatch.context() as context:
        if legacy:
            context.setattr(workflow, "patched", lambda _: False)
        async with worker_with_activities([cls], ppo_activities(calls)) as env:
            handle = await env.client.start_workflow(
                cls.run, id=f"ppo-combined-replay-{legacy}", task_queue="test-queue"
            )
            result = await asyncio.wait_for(handle.result(), timeout=15)
            history = await handle.fetch_history()
    assert result["skipped"] is False
    if legacy:
        assert calls[:3] == ["build", "infer", "store"]
        assert "combined" not in calls
    else:
        assert calls[0] == "combined"
        assert not {"build", "infer", "store"}.intersection(calls)
    scheduled = []
    for event in history.events:
        if event.HasField("activity_task_scheduled_event_attributes"):
            attrs = event.activity_task_scheduled_event_attributes
            scheduled.append(attrs.activity_type.name)
            assert all(
                len(p.SerializeToString()) < 256 * 1024 for p in attrs.input.payloads
            )
            if not legacy:
                decoded = await pydantic_data_converter.decode(attrs.input.payloads)
                assert "price_history" not in str(decoded)
        if event.HasField("activity_task_completed_event_attributes"):
            payloads = event.activity_task_completed_event_attributes.result.payloads
            assert all(len(p.SerializeToString()) < 256 * 1024 for p in payloads)
    assert "generate_orders_ppo_discovery" in scheduled
    if not legacy:
        assert scheduled.count("prepare_and_infer_ppo_discovery") == 1
    replay = await Replayer(
        workflows=[cls], data_converter=pydantic_data_converter
    ).replay_workflow(history)
    assert replay.replay_failure is None
