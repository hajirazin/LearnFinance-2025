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


class TestUSDoubleHRPHappyPath:
    @pytest.mark.asyncio
    async def test_full_workflow_happy_path(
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
        hrp_calls: list[dict] = []
        sticky_calls: list[dict] = []
        record_final_calls: list[dict] = []
        email_calls: list[dict] = []
        order_calls: list[dict] = []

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
            hrp_calls=hrp_calls,
            sticky_calls=sticky_calls,
            record_final_calls=record_final_calls,
            email_calls=email_calls,
            order_calls=order_calls,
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
            result = await env.client.execute_workflow(
                USDoubleHRPWorkflow.run,
                id="test-us-double-hrp-happy",
                task_queue="test-queue",
            )

        assert result["skipped"] is False
        assert len(order_calls) == 1
        assert order_calls[0]["portfolio"] == dhrp_portfolio_no_open.model_dump()
        assert order_calls[0]["allocation"] == stage2_alloc.model_dump()
        assert result["universe_symbols"] == 20
        assert result["stage1_symbols_used"] == 20
        assert result["stage2_symbols_used"] == 15
        assert result["top_n"] == 15
        assert len(result["selected_symbols"]) == 15
        assert result["kept_count"] == 0
        assert result["fillers_count"] == 15
        assert result["email"]["is_success"] is True

        # Assert order_details and prior_allocation reach the email
        # activity. The harness binds against ``send_us_double_hrp_email``'s
        # signature so we read by name; new optional kwargs added to
        # the activity later won't shift any indices here.
        assert len(email_calls) == 1
        assert email_calls[0]["hold_threshold"] == 25
        captured = email_calls[0]
        order_details = captured["order_details"]
        prior_allocation = captured["prior_allocation"]

        # Pydantic models may be deserialized as dicts when the mock
        # uses ``*args``; normalize the lookup either way.
        def _attr(obj, name):
            return obj[name] if isinstance(obj, dict) else getattr(obj, name)

        assert isinstance(order_details, list)
        assert len(order_details) >= 1
        assert "live Alpaca account: dhrp" in _attr(prior_allocation, "source_label")
        assert _attr(prior_allocation, "weights"), "prior allocation must not be empty"

        assert len(hrp_calls) == 2
        assert hrp_calls[0]["lookback_days"] == 756
        assert hrp_calls[0]["symbols"] == [s["symbol"] for s in universe_data["stocks"]]
        assert hrp_calls[1]["lookback_days"] == 252
        assert hrp_calls[1]["symbols"] == sticky_resp.selected

        assert len(sticky_calls) == 1
        assert sticky_calls[0]["universe"] == "halal_new_double_hrp_rank_band"
        assert sticky_calls[0]["scores"] == stage1_alloc.percentage_weights
        assert sticky_calls[0]["top_n"] == 15
        assert sticky_calls[0]["hold_threshold"] == 25
        assert len(sticky_calls[0]["year_week"]) == 6

        assert len(record_final_calls) == 1
        assert record_final_calls[0]["universe"] == "halal_new_double_hrp_rank_band"
        assert record_final_calls[0]["n_weights"] == 15
        assert record_final_calls[0]["year_week"] == sticky_calls[0]["year_week"], (
            "record_final_weights must use the same year_week as sticky selection"
        )


class TestUSDoubleHRPSkipPath:
    @pytest.mark.asyncio
    async def test_skip_when_open_orders(
        self,
        universe_data,
        dhrp_portfolio_with_open,
        stage1_alloc,
        stage2_alloc,
        sticky_resp,
        record_final_resp,
        dhrp_orders_buys_only,
        submit_resp,
        summary_resp,
        email_resp,
    ):
        hrp_calls: list[dict] = []
        sticky_calls: list[dict] = []
        record_final_calls: list[dict] = []
        submit_calls: list = []

        activities = _make_us_double_hrp_activities(
            universe_data=universe_data,
            dhrp_portfolio=dhrp_portfolio_with_open,
            stage1=stage1_alloc,
            stage2=stage2_alloc,
            sticky=sticky_resp,
            record_final=record_final_resp,
            orders=dhrp_orders_buys_only,
            submit_resp=submit_resp,
            summary=summary_resp,
            email=email_resp,
            hrp_calls=hrp_calls,
            sticky_calls=sticky_calls,
            record_final_calls=record_final_calls,
            submit_calls=submit_calls,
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
            result = await env.client.execute_workflow(
                USDoubleHRPWorkflow.run,
                id="test-us-double-hrp-skip",
                task_queue="test-queue",
            )

        assert result["skipped"] is True
        assert result["skip_reason"] == "open_orders"
        assert result["email"]["is_success"] is True

        # No allocation/sticky/orders should have been triggered.
        assert hrp_calls == []
        assert sticky_calls == []
        assert record_final_calls == []
        assert submit_calls == []


class TestUSDoubleHRPSellWaitBuy:
    @pytest.mark.asyncio
    async def test_terminal_sells_then_buys(
        self,
        universe_data,
        dhrp_portfolio_no_open,
        stage1_alloc,
        stage2_alloc,
        sticky_resp,
        record_final_resp,
        dhrp_orders_sell_and_buy,
        submit_resp,
        summary_resp,
        email_resp,
    ):
        submit_calls: list = []
        status_call_count = {"n": 0}

        def status_fn(account, client_order_ids):
            status_call_count["n"] += 1
            return [
                {"client_order_id": cid, "status": "filled"} for cid in client_order_ids
            ]

        activities = _make_us_double_hrp_activities(
            universe_data=universe_data,
            dhrp_portfolio=dhrp_portfolio_no_open,
            stage1=stage1_alloc,
            stage2=stage2_alloc,
            sticky=sticky_resp,
            record_final=record_final_resp,
            orders=dhrp_orders_sell_and_buy,
            submit_resp=submit_resp,
            summary=summary_resp,
            email=email_resp,
            submit_calls=submit_calls,
            check_order_statuses_fn=status_fn,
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
            result = await env.client.execute_workflow(
                USDoubleHRPWorkflow.run,
                id="test-us-double-hrp-sellwaitbuy",
                task_queue="test-queue",
            )

        assert result["skipped"] is False
        # submit_orders_dhrp called twice: sells first, then buys.
        assert len(submit_calls) == 2

        def _orders_of(call):
            # The activity receives dict-typed payloads (no type hints), but
            # GenerateOrdersResponse.orders carries OrderModel instances when
            # type-annotated. Support both for robustness.
            if hasattr(call, "orders"):
                return [
                    o.side if hasattr(o, "side") else o["side"] for o in call.orders
                ]
            return [o["side"] for o in call["orders"]]

        first_sides = set(_orders_of(submit_calls[0]))
        second_sides = set(_orders_of(submit_calls[1]))
        assert first_sides == {"sell"}
        assert second_sides == {"buy"}
        # Single status poll is enough since first response is already terminal.
        assert status_call_count["n"] == 1
