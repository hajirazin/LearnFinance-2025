"""PPO workflow fixtures with no provider, model or broker calls."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from temporalio import activity

from models.forecast_email import (
    AlpacaPortfolioResponse,
    GenerateOrdersResponse,
    OrderHistoryItem,
    OrderModel,
    OrderSummary,
    StoreExperienceResponse,
    SubmitOrdersResponse,
    UpdateExecutionResponse,
    WeeklyReportEmailResponse,
    WeeklySummaryResponse,
)
from models.news import MondayDecisionWindowResponse
from models.ppo_discovery import PPOInferenceResponse, PPOWeeklyInferenceResponse


def allocation_payload(run_id="paper:halal_new:2026-08-31"):
    return dict(
        model_type="ppo_discovery",
        model_version="v1",
        universe="halal_new",
        selected_symbols=["S00"],
        selection_order=["S00"],
        k=1,
        percentage_weights={"S00": 0.6, "CASH": 0.4},
        state_digest="sha256:abc",
        evidence_manifest_sha256="sha256:def",
        explanations={},
        warnings=[],
        decision_ref="ppo_discovery:example:1",
        experience_record_id=run_id + ":ppo_discovery",
    )


def ppo_activities(calls):
    @activity.defn(name="get_monday_decision_window")
    def window(run_date: str) -> MondayDecisionWindowResponse:
        cutoff = datetime.fromisoformat(run_date).replace(
            hour=9, tzinfo=ZoneInfo("America/New_York")
        )
        return MondayDecisionWindowResponse(
            cutoff=cutoff,
            start_exclusive=cutoff - timedelta(days=7),
            end_inclusive=cutoff,
        )

    @activity.defn(name="resolve_next_attempt")
    def attempt(run_id, as_of_date, accounts=None) -> int:
        assert accounts == ["ppo_discovery"]
        return 1

    @activity.defn(name="get_ppo_discovery_portfolio")
    def portfolio() -> AlpacaPortfolioResponse:
        return AlpacaPortfolioResponse(cash=10000, positions=[], open_orders_count=0)

    @activity.defn(name="prepare_and_infer_ppo_discovery")
    def combined(as_of, run_id, attempt, current_weights) -> PPOWeeklyInferenceResponse:
        calls.append("combined")
        assert current_weights == {"CASH": 1.0}
        return PPOWeeklyInferenceResponse(**allocation_payload(run_id))

    @activity.defn(name="build_ppo_discovery_state")
    def build(as_of, run_id, attempt, current_weights):
        calls.append("build")
        return {
            "state_digest": "sha256:abc",
            "price_history": [[[0.0]]],
            "symbols": ["S00"],
        }

    @activity.defn(name="infer_ppo_discovery")
    def infer(state, digest) -> PPOInferenceResponse:
        calls.append("infer")
        return PPOInferenceResponse(**allocation_payload())

    @activity.defn(name="store_experience_ppo_discovery")
    def store(
        run_id, week_start, week_end, allocation, state
    ) -> StoreExperienceResponse:
        calls.append("store")
        return StoreExperienceResponse(
            record_id=run_id + ":ppo_discovery", stored=True, model_type="ppo_discovery"
        )

    @activity.defn(name="generate_orders_ppo_discovery")
    def orders(allocation, portfolio, run_id, attempt, side) -> GenerateOrdersResponse:
        calls.append("orders")
        return GenerateOrdersResponse(
            orders=[
                OrderModel(
                    client_order_id=f"{run_id}:attempt-{attempt}:S00:BUY",
                    symbol="S00",
                    side="buy",
                    qty=1,
                    type="market",
                    time_in_force="day",
                )
            ],
            summary=OrderSummary(
                buys=1,
                sells=0,
                total_buy_value=100,
                total_sell_value=0,
                turnover_pct=1,
                skipped_small_orders=0,
            ),
            prices_used={"S00": 100},
        )

    @activity.defn(name="submit_orders_ppo_discovery")
    def submit(orders: GenerateOrdersResponse) -> SubmitOrdersResponse:
        calls.append("submit")
        return SubmitOrdersResponse(
            account="ppo_discovery",
            orders_submitted=len(orders.orders),
            orders_failed=0,
            results=[],
        )

    @activity.defn(name="get_order_history_ppo_discovery")
    def history(as_of_date) -> list[OrderHistoryItem]:
        return []

    @activity.defn(name="update_execution_ppo_discovery")
    def update(run_id, orders, history, portfolio) -> UpdateExecutionResponse:
        return UpdateExecutionResponse(
            run_id=run_id,
            updated=True,
            orders_filled=1,
            orders_partial=0,
            orders_expired=0,
        )

    @activity.defn(name="label_ppo_discovery_experience")
    def label(run_id=None) -> dict:
        return {"records_labeled": 0, "records_skipped": 0, "errors": []}

    @activity.defn(name="generate_ppo_discovery_summary")
    def summary(allocation: PPOInferenceResponse) -> WeeklySummaryResponse:
        return WeeklySummaryResponse(
            summary={"para_1_overall_summary": "synthetic"},
            provider="test",
            model_used="test",
            tokens_used=0,
        )

    @activity.defn(name="send_ppo_discovery_email")
    def email(
        allocation, summary, as_of, skipped=False, skip_reason=""
    ) -> WeeklyReportEmailResponse:
        return WeeklyReportEmailResponse(
            is_success=True, subject="synthetic", body="synthetic"
        )

    return [
        window,
        attempt,
        portfolio,
        combined,
        build,
        infer,
        store,
        orders,
        submit,
        history,
        update,
        label,
        summary,
        email,
    ]
