"""Tests for US Double HRP Temporal workflow.

Covers:
- Happy path: stage1 + sticky + stage2 + record_final + sell-wait-buy + email
- Skip path: open orders on dhrp account -> no HRP/sticky/orders, email skipped=True
- Sell-wait-buy interaction: terminal sells -> single poll, buys submitted second
- Attempt isolation: resolve_next_attempt called with accounts=['dhrp']
"""

import inspect

import pytest
from temporalio import activity

from activities.reporting import send_us_double_hrp_email
from models import (
    AlpacaPortfolioResponse,
    GenerateOrdersResponse,
    HRPAllocationResponse,
    MarketClockResponse,
    OrderModel,
    OrderSummary,
    PositionModel,
    RankBandTopNResponse,
    RecordFinalWeightsResponse,
    SkippedOrdersResponse,
    SkippedSubmitResponse,
    SubmitOrdersResponse,
    WeeklyReportEmailResponse,
    WeeklySummaryResponse,
)

_DEFAULT_CLOCK_OPEN = MarketClockResponse(
    timestamp="2026-05-11T13:30:00+00:00",
    is_open=True,
    next_open="2026-05-12T13:30:00+00:00",
    next_close="2026-05-11T20:00:00+00:00",
)


@pytest.fixture
def universe_data():
    """Simulate a halal_new universe response (~410 in production)."""
    return {
        "stocks": [{"symbol": f"SYM{i}"} for i in range(20)],
        "total_stocks": 20,
        "source": "halal_new",
    }


@pytest.fixture
def dhrp_portfolio_no_open():
    return AlpacaPortfolioResponse(
        cash=10000.0,
        positions=[PositionModel(symbol="AAPL", qty=10.0, market_value=1750.0)],
        open_orders_count=0,
    )


@pytest.fixture
def dhrp_portfolio_with_open():
    return AlpacaPortfolioResponse(
        cash=10000.0,
        positions=[PositionModel(symbol="AAPL", qty=10.0, market_value=1750.0)],
        open_orders_count=2,
    )


@pytest.fixture
def stage1_alloc():
    weights = {f"SYM{i}": round(20.0 - i * 0.8, 2) for i in range(20)}
    return HRPAllocationResponse(
        percentage_weights=weights,
        symbols_used=20,
        symbols_excluded=[],
        lookback_days=756,
        as_of_date="2026-04-28",
    )


@pytest.fixture
def stage2_alloc():
    weights = {f"SYM{i}": round(100.0 / 15, 2) for i in range(15)}
    return HRPAllocationResponse(
        percentage_weights=weights,
        symbols_used=15,
        symbols_excluded=[],
        lookback_days=252,
        as_of_date="2026-04-28",
    )


@pytest.fixture
def sticky_resp():
    selected = [f"SYM{i}" for i in range(15)]
    return RankBandTopNResponse(
        selected=selected,
        reasons={s: "top_rank" for s in selected},
        kept_count=0,
        fillers_count=15,
        evicted_from_previous={},
        previous_year_week_used=None,
        universe="halal_new_double_hrp_rank_band",
        year_week="202618",
        top_n=15,
        hold_threshold=25,
    )


@pytest.fixture
def record_final_resp():
    return RecordFinalWeightsResponse(
        rows_updated=15, universe="halal_new", year_week="202618"
    )


@pytest.fixture
def dhrp_orders_buys_only():
    return GenerateOrdersResponse(
        orders=[
            OrderModel(
                client_order_id="paper:2026-04-28:attempt-1:SYM0:BUY",
                symbol="SYM0",
                side="buy",
                qty=5.0,
                type="market",
                time_in_force="day",
            ),
        ],
        summary=OrderSummary(
            buys=1,
            sells=0,
            total_buy_value=500.0,
            total_sell_value=0,
            turnover_pct=5.0,
            skipped_small_orders=0,
            skipped_below_threshold=0,
        ),
        prices_used={"SYM0": 100.0},
    )


@pytest.fixture
def dhrp_orders_sell_and_buy():
    return GenerateOrdersResponse(
        orders=[
            OrderModel(
                client_order_id="paper:2026-04-28:attempt-1:AAPL:SELL",
                symbol="AAPL",
                side="sell",
                qty=10.0,
                type="market",
                time_in_force="day",
            ),
            OrderModel(
                client_order_id="paper:2026-04-28:attempt-1:SYM0:BUY",
                symbol="SYM0",
                side="buy",
                qty=5.0,
                type="market",
                time_in_force="day",
            ),
        ],
        summary=OrderSummary(
            buys=1,
            sells=1,
            total_buy_value=500.0,
            total_sell_value=1750.0,
            turnover_pct=12.0,
            skipped_small_orders=0,
            skipped_below_threshold=0,
        ),
        prices_used={"AAPL": 175.0, "SYM0": 100.0},
    )


@pytest.fixture
def submit_resp():
    return SubmitOrdersResponse(
        account="dhrp",
        orders_submitted=1,
        orders_failed=0,
        skipped=False,
        results=[],
    )


@pytest.fixture
def summary_resp():
    return WeeklySummaryResponse(
        summary={"para_1_screening_overview": "Sticky retention 0/15 fillers."},
        provider="openai",
        model_used="gpt-5-mini",
        tokens_used=350,
    )


@pytest.fixture
def email_resp():
    return WeeklyReportEmailResponse(
        is_success=True,
        subject="US Double HRP Portfolio Analysis (2026-04-28 -> 2026-05-02)",
        body="<html>us double hrp report</html>",
    )


def _make_us_double_hrp_activities(
    *,
    universe_data,
    dhrp_portfolio,
    stage1,
    stage2,
    sticky,
    record_final,
    orders,
    submit_resp,
    summary,
    email,
    resolve_calls=None,
    hrp_calls=None,
    sticky_calls=None,
    record_final_calls=None,
    submit_calls=None,
    check_order_statuses_fn=None,
    email_calls=None,
    order_calls=None,
):
    """Build mock activity functions for USDoubleHRPWorkflow."""

    @activity.defn(name="resolve_next_attempt")
    def mock_resolve_next_attempt(run_id, as_of_date, accounts=None) -> int:
        if resolve_calls is not None:
            resolve_calls.append(
                {"run_id": run_id, "as_of_date": as_of_date, "accounts": accounts}
            )
        return 1

    @activity.defn(name="fetch_halal_new_universe")
    def mock_fetch_universe() -> dict:
        return universe_data

    @activity.defn(name="get_dhrp_portfolio")
    def mock_get_dhrp_portfolio() -> AlpacaPortfolioResponse:
        return dhrp_portfolio

    @activity.defn(name="allocate_hrp")
    def mock_allocate_hrp(symbols, as_of_date, lookback_days=252):
        if hrp_calls is not None:
            hrp_calls.append(
                {
                    "symbols": symbols,
                    "as_of_date": as_of_date,
                    "lookback_days": lookback_days,
                }
            )
        if lookback_days == 756:
            return stage1
        return stage2

    @activity.defn(name="select_sticky_top_n")
    def mock_select_sticky(
        stage1_arg,
        universe,
        year_week,
        as_of_date,
        run_id,
        top_n,
        threshold,
    ):
        if sticky_calls is not None:
            sticky_calls.append(
                {
                    "universe": universe,
                    "year_week": year_week,
                    "as_of_date": as_of_date,
                    "run_id": run_id,
                    "top_n": top_n,
                    "threshold": threshold,
                }
            )
        return sticky

    @activity.defn(name="select_rank_band_top_n")
    def mock_select_rank_band(
        scores, universe, year_week, as_of_date, run_id, top_n=15, hold_threshold=25
    ):
        result = mock_select_sticky(
            scores, universe, year_week, as_of_date, run_id, top_n, hold_threshold
        )
        if sticky_calls is not None:
            sticky_calls[-1]["scores"] = scores
            sticky_calls[-1]["hold_threshold"] = hold_threshold
        return result

    @activity.defn(name="record_final_weights")
    def mock_record_final(universe, year_week, final_weights_pct):
        if record_final_calls is not None:
            record_final_calls.append(
                {
                    "universe": universe,
                    "year_week": year_week,
                    "n_weights": len(final_weights_pct),
                }
            )
        return record_final

    @activity.defn(name="generate_orders_dhrp")
    def mock_generate_orders_dhrp(allocation, portfolio, run_id, attempt):
        if order_calls is not None:
            order_calls.append({"portfolio": portfolio, "allocation": allocation})
        return orders

    @activity.defn(name="submit_orders_dhrp")
    def mock_submit_orders_dhrp(orders_resp):
        if submit_calls is not None:
            submit_calls.append(orders_resp)
        if isinstance(orders_resp, SkippedOrdersResponse) or getattr(
            orders_resp, "skipped", False
        ):
            return SkippedSubmitResponse(account="dhrp")
        return submit_resp

    @activity.defn(name="check_order_statuses")
    def mock_check_order_statuses(account, client_order_ids):
        if check_order_statuses_fn is not None:
            return check_order_statuses_fn(account, client_order_ids)
        return [
            {"client_order_id": cid, "status": "filled"} for cid in client_order_ids
        ]

    @activity.defn(name="get_alpaca_clock")
    def mock_get_alpaca_clock() -> MarketClockResponse:
        return _DEFAULT_CLOCK_OPEN

    @activity.defn(name="generate_us_double_hrp_summary")
    def mock_generate_us_double_hrp_summary(*args, **kwargs):
        return summary

    @activity.defn(name="send_us_double_hrp_email")
    def mock_send_us_double_hrp_email(*args, **kwargs):
        if email_calls is not None:
            target = getattr(
                send_us_double_hrp_email, "__wrapped__", send_us_double_hrp_email
            )
            bound = inspect.signature(target).bind_partial(*args, **kwargs)
            bound.apply_defaults()
            email_calls.append(dict(bound.arguments))
        return email

    return [
        mock_resolve_next_attempt,
        mock_fetch_universe,
        mock_get_dhrp_portfolio,
        mock_allocate_hrp,
        mock_select_sticky,
        mock_select_rank_band,
        mock_record_final,
        mock_generate_orders_dhrp,
        mock_submit_orders_dhrp,
        mock_check_order_statuses,
        mock_get_alpaca_clock,
        mock_generate_us_double_hrp_summary,
        mock_send_us_double_hrp_email,
    ]
