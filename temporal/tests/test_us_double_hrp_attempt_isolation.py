"""US Double HRP orchestration and order-safety tests."""

from concurrent.futures import ThreadPoolExecutor

import pytest
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from tests.harness.double_hrp import (
    _make_us_double_hrp_activities,
    dhrp_orders_buys_only,
    dhrp_orders_sell_and_buy,
    dhrp_portfolio_no_open,
    dhrp_portfolio_with_open,
    email_resp,
    record_final_resp,
    stage1_alloc,
    stage2_alloc,
    sticky_resp,
    submit_resp,
    summary_resp,
    universe_data,
)
from workflows.us_double_hrp import USDoubleHRPWorkflow

__all__ = [
    "universe_data",
    "dhrp_portfolio_no_open",
    "dhrp_portfolio_with_open",
    "stage1_alloc",
    "stage2_alloc",
    "sticky_resp",
    "record_final_resp",
    "dhrp_orders_buys_only",
    "dhrp_orders_sell_and_buy",
    "submit_resp",
    "summary_resp",
    "email_resp",
]


class TestUSDoubleHRPAttemptIsolation:
    @pytest.mark.asyncio
    async def test_resolve_next_attempt_called_with_dhrp_account(
        self,
        universe_data,
        dhrp_portfolio_no_open,
        stage1_alloc,
        stage2_alloc,
        sticky_resp,
        record_final_resp,
        dhrp_orders_buys_only,
        submit_resp,
        summary_resp,
        email_resp,
    ):
        resolve_calls: list[dict] = []

        activities = _make_us_double_hrp_activities(
            universe_data=universe_data,
            dhrp_portfolio=dhrp_portfolio_no_open,
            stage1=stage1_alloc,
            stage2=stage2_alloc,
            sticky=sticky_resp,
            record_final=record_final_resp,
            orders=dhrp_orders_buys_only,
            submit_resp=submit_resp,
            summary=summary_resp,
            email=email_resp,
            resolve_calls=resolve_calls,
        )

        async with (
            await WorkflowEnvironment.start_time_skipping(
                data_converter=pydantic_data_converter
            ) as env,
            Worker(
                env.client,
                task_queue="test-queue",
                workflows=[USDoubleHRPWorkflow],
                activities=activities,
                activity_executor=ThreadPoolExecutor(),
            ),
        ):
            await env.client.execute_workflow(
                USDoubleHRPWorkflow.run,
                id="test-us-double-hrp-attempt-isolation",
                task_queue="test-queue",
            )

        assert len(resolve_calls) == 1
        assert resolve_calls[0]["accounts"] == ["dhrp"], (
            "USDoubleHRPWorkflow must scope attempt resolution to its own "
            "Alpaca account; otherwise it would collide with sac/hrp orders."
        )
