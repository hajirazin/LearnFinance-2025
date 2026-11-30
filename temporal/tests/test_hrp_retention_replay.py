"""Replay both pre-marker and patched histories without calling any real APIs."""

import pytest
from temporalio import workflow
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Replayer

from tests.harness import (
    make_india_alpha_hrp_activities,
    make_us_alpha_hrp_activities,
    worker_with_activities,
)
from tests.harness.double_hrp import _make_us_double_hrp_activities
from tests.test_india_double_hrp import _make_double_hrp_activities
from workflows.india_double_hrp import IndiaDoubleHRPWorkflow
from workflows.india_weekly_allocation import IndiaWeeklyAllocationWorkflow
from workflows.us_alpha_hrp import USAlphaHRPWorkflow
from workflows.us_double_hrp import USDoubleHRPWorkflow


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize(
    "strategy", ["us-alpha", "india-alpha", "us-double", "india-double"]
)
async def test_replay_policy_histories(
    strategy,
    legacy,
    monkeypatch,
    universe_data,
    hrp_portfolio_no_open,
    patchtst_scores,
    stage2_alloc,
    sticky_cold_start,
    record_final_resp,
    alpha_orders_buys_only,
    submit_resp,
    summary_resp,
    email_resp,
):
    common = dict(
        universe_data=universe_data,
        stage2=stage2_alloc,
        sticky=sticky_cold_start,
        record_final=record_final_resp,
        summary=summary_resp,
        email=email_resp,
    )
    trading = dict(
        orders=alpha_orders_buys_only,
        submit_resp=submit_resp,
    )
    if strategy == "us-alpha":
        cls = USAlphaHRPWorkflow
        activities = make_us_alpha_hrp_activities(
            **common,
            **trading,
            scores=patchtst_scores,
            hrp_portfolio=hrp_portfolio_no_open,
        )
    elif strategy == "india-alpha":
        cls = IndiaWeeklyAllocationWorkflow
        activities = make_india_alpha_hrp_activities(**common, scores=patchtst_scores)
    elif strategy == "us-double":
        cls = USDoubleHRPWorkflow
        activities = _make_us_double_hrp_activities(
            **common,
            **trading,
            dhrp_portfolio=hrp_portfolio_no_open,
            stage1=stage2_alloc.model_copy(update={"lookback_days": 756}),
        )
    else:
        cls = IndiaDoubleHRPWorkflow
        activities = _make_double_hrp_activities(
            **common,
            legacy_selection=legacy,
            stage1=stage2_alloc.model_copy(update={"lookback_days": 756}),
        )

    # Generate the original branch with no patch marker, then replay with the
    # real patched implementation. Completed activities must never rerun.
    with monkeypatch.context() as context:
        if legacy:
            context.setattr(workflow, "patched", lambda _: False)
        async with worker_with_activities([cls], activities) as env:
            handle = await env.client.start_workflow(
                cls.run,
                id=f"replay-{strategy}-{legacy}",
                task_queue="test-queue",
            )
            result = await handle.result()
            history = await handle.fetch_history()

    scheduled = [
        event.activity_task_scheduled_event_attributes
        for event in history.events
        if event.HasField("activity_task_scheduled_event_attributes")
    ]
    marker_names = [
        event.marker_recorded_event_attributes.marker_name
        for event in history.events
        if event.HasField("marker_recorded_event_attributes")
    ]
    assert ("core_patch" in marker_names) is (not legacy)
    selection = next(
        event
        for event in scheduled
        if event.activity_type.name in ("select_sticky_top_n", "select_rank_band_top_n")
    )
    arguments = await pydantic_data_converter.decode(selection.input.payloads)
    expected_partition = {
        "us-alpha": "halal_new_alpha",
        "india-alpha": "halal_india_alpha",
        "us-double": "halal_new" if legacy else "halal_new_double_hrp_rank_band",
        "india-double": (
            "halal_india_double_hrp" if legacy else "halal_india_double_hrp_rank_band"
        ),
    }[strategy]
    assert arguments[1] == expected_partition
    assert arguments[-2] == 15
    assert arguments[-1] == (
        1.0 if legacy and "double" in strategy else 20 if legacy else 25
    )
    if "alpha" in strategy:
        assert result["hold_threshold"] == (20 if legacy else 25)
    assert len(result["selected_symbols"]) == 15
    replayed = await Replayer(
        workflows=[cls], data_converter=pydantic_data_converter
    ).replay_workflow(history)
    assert replayed.replay_failure is None
