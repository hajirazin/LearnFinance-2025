"""Every supported weekly PPO handoff has headroom below Temporal's limit."""

import pytest
from temporalio.contrib.pydantic import pydantic_data_converter

from models.forecast_email import (
    AlpacaPortfolioResponse,
    GenerateOrdersResponse,
    OrderHistoryItem,
    OrderModel,
    OrderSubmitResult,
    OrderSummary,
    PositionModel,
    StoreExperienceResponse,
    SubmitOrdersResponse,
    UpdateExecutionResponse,
    WeeklyReportEmailResponse,
    WeeklySummaryResponse,
)
from models.ppo_discovery import PPOWeeklyInferenceResponse
from tests.harness.ppo_discovery import allocation_payload


@pytest.mark.parametrize("count", [418, 512])
async def test_all_ppo_weekly_arguments_results_and_final_result_fit(count):
    run_id = "paper:halal_new:2026-08-31"
    symbols = [f"S{i:03d}" for i in range(count)]
    selected = symbols[:15]
    allocation = PPOWeeklyInferenceResponse(
        **{
            **allocation_payload(run_id),
            "selected_symbols": selected,
            "selection_order": selected,
            "k": 15,
            "percentage_weights": {**{s: 0.98 / 15 for s in selected}, "CASH": 0.02},
            "explanations": {
                "held_symbols": symbols,
                "exclusions": {
                    s: "synthetic missing compatible history" for s in symbols[15:]
                },
                "per_asset": [
                    {
                        "symbol": s,
                        "weight": 0.98 / 15,
                        "model_inputs": {f"feature-{j}": 0.123456789 for j in range(9)},
                    }
                    for s in selected
                ],
            },
        }
    )
    portfolio = AlpacaPortfolioResponse(
        cash=0,
        positions=[
            PositionModel(symbol=s, qty=1.123456789, market_value=10000 / count)
            for s in symbols
        ],
        open_orders_count=0,
    )
    orders = GenerateOrdersResponse(
        orders=[
            OrderModel(
                client_order_id=f"{run_id}:attempt-1:{s}:SELL",
                symbol=s,
                side="sell",
                qty=1.123456789,
                type="market",
                time_in_force="day",
            )
            for s in symbols
        ],
        summary=OrderSummary(
            buys=0,
            sells=count,
            total_buy_value=0,
            total_sell_value=10000,
            turnover_pct=100,
            skipped_small_orders=0,
        ),
        prices_used={s: 100.123456789 for s in symbols},
        atr_used={s: 2.123456789 for s in symbols},
    )
    history = [
        OrderHistoryItem(
            id=f"id-{s}",
            client_order_id=o.client_order_id,
            symbol=s,
            side="sell",
            status="filled",
            filled_qty="1.123456789",
            filled_avg_price="100.123456789",
        )
        for s, o in zip(symbols, orders.orders, strict=True)
    ]
    submit = SubmitOrdersResponse(
        account="ppo_discovery",
        orders_submitted=count,
        orders_failed=0,
        results=[
            OrderSubmitResult(
                id=f"id-{s}",
                client_order_id=o.client_order_id,
                symbol=s,
                status="filled",
            )
            for s, o in zip(symbols, orders.orders, strict=True)
        ],
    )
    summary = WeeklySummaryResponse(
        summary={f"para_{i}": "s" * 8000 for i in range(4)},
        provider="stub",
        model_used="stub",
        tokens_used=0,
    )
    email = WeeklyReportEmailResponse(
        is_success=True, subject="PPO weekly", body="h" * 65536
    )
    update = UpdateExecutionResponse(
        run_id=run_id,
        updated=True,
        orders_filled=count,
        orders_partial=0,
        orders_expired=0,
    )
    stored = StoreExperienceResponse(
        record_id=allocation.experience_record_id,
        stored=True,
        model_type="ppo_discovery",
    )
    groups = [
        ["2026-08-31T09:00:00-04:00", run_id, 1, {s: 1 / count for s in symbols}],
        [allocation],
        [portfolio],
        [allocation, portfolio, run_id, 1, "all"],
        [orders],
        [history],
        [submit],
        [run_id, orders, history, portfolio],
        [update],
        [stored],
        [{"records_labeled": 1, "records_skipped": 0, "errors": []}],
        [summary],
        [allocation, summary, "2026-08-31", False, ""],
        [email],
        [
            {
                "run_id": run_id,
                "attempt": 1,
                "k": 15,
                "selected_symbols": selected,
                "model_version": "v1",
                "skipped": False,
                "submit": submit.model_dump(),
                "email": {"is_success": True, "subject": "PPO weekly"},
            }
        ],
    ]
    for group in groups:
        payloads = await pydantic_data_converter.encode(group)
        sizes = [len(p.SerializeToString()) for p in payloads]
        assert all(size < 256 * 1024 for size in sizes), sizes
        assert sum(sizes) < 1024 * 1024, sizes
        assert all(b"price_history" not in p.data for p in payloads)
