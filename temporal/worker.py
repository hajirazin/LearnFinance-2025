"""Temporal worker entry point.

Registers all workflows and activities, then starts polling the task queue.

Usage:
    cd temporal && uv run python -m worker
"""

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker

from activities.execution import (
    generate_buy_orders_sac,
    generate_orders_alpha_hrp,
    generate_orders_dhrp,
    generate_orders_sac,
    generate_paper_allocation,
    generate_sell_orders_sac,
    store_experience_sac,
    update_execution_sac,
)
from activities.inference import (
    allocate_hrp,
    get_adjusted_closes,
    get_lstm_forecast,
    get_market_history,
    get_monday_decision_window,
    get_patchtst_forecast,
    get_previous_final_allocation,
    infer_sac,
    materialize_news_window,
    query_news_window,
    record_final_weights,
    score_halal_india_with_patchtst,
    score_halal_new_with_patchtst,
    select_rank_band_top_n,
    select_sticky_top_n,
)
from activities.patchtst_news import refresh_patchtst_news
from activities.portfolio import (
    check_order_statuses,
    check_order_statuses_ibkr,
    get_active_symbols,
    get_alpaca_clock,
    get_dhrp_portfolio,
    get_hrp_portfolio,
    get_ibkr_sac_halal_portfolio,
    get_order_history_ibkr_sac_halal,
    get_order_history_sac,
    get_sac_portfolio,
    resolve_next_attempt,
    resolve_next_attempt_ibkr,
    submit_orders_dhrp,
    submit_orders_hrp,
    submit_orders_ibkr_sac_halal,
    submit_orders_sac,
)
from activities.ppo_discovery_execution import (
    generate_orders_ppo_discovery,
    get_order_history_ppo_discovery,
    label_ppo_discovery_experience,
    store_experience_ppo_discovery,
    submit_orders_ppo_discovery,
    update_execution_ppo_discovery,
)
from activities.ppo_discovery_inference import (
    build_ppo_discovery_state,
    get_ppo_discovery_portfolio,
    infer_ppo_discovery,
    prepare_and_infer_ppo_discovery,
)
from activities.ppo_discovery_reporting import (
    generate_ppo_discovery_summary,
    generate_ppo_discovery_training_summary,
    send_ppo_discovery_email,
    send_ppo_discovery_training_email,
)
from activities.ppo_discovery_training import (
    etl_ppo_discovery_news,
    preflight_ppo_discovery_training,
    train_ppo_discovery,
)
from activities.reporting import (
    generate_double_hrp_summary,
    generate_india_alpha_hrp_summary,
    generate_summary,
    generate_us_alpha_hrp_summary,
    generate_us_double_hrp_summary,
    send_double_hrp_email,
    send_india_alpha_hrp_email,
    send_us_alpha_hrp_email,
    send_us_double_hrp_email,
    send_weekly_email,
)
from activities.training import (
    fetch_halal_filtered_universe,
    fetch_halal_new_universe,
    fetch_halal_universe,
    fetch_nifty_shariah_500_universe,
    generate_forecasters_training_summary,
    generate_india_training_summary,
    generate_sac_training_summary,
    preflight_sac_training,
    run_news_backfill,
    send_forecasters_training_email,
    send_india_training_email,
    send_sac_training_email,
    train_india_patchtst,
    train_lstm,
    train_patchtst,
    train_sac,
)
from activities.training import (
    fetch_halal_india_universe as fetch_halal_india_universe_training,
)
from workflows.india_double_hrp import IndiaDoubleHRPWorkflow
from workflows.india_weekly_allocation import IndiaWeeklyAllocationWorkflow
from workflows.india_weekly_training import IndiaWeeklyTrainingWorkflow
from workflows.us_alpha_hrp import USAlphaHRPWorkflow
from workflows.us_double_hrp import USDoubleHRPWorkflow
from workflows.us_forecasters_training import USForecastersTrainingWorkflow
from workflows.us_patchtst_news import USPatchTSTNewsWorkflow
from workflows.us_ppo_discovery_allocation import USPPODiscoveryAllocationWorkflow
from workflows.us_ppo_discovery_training import USPPODiscoveryTrainingWorkflow
from workflows.us_sac_halal_allocation import USSACHalalAllocationWorkflow
from workflows.us_sac_halal_training import USSACHalalTrainingWorkflow
from workflows.us_sac_training import USSACTrainingWorkflow
from workflows.us_weekly_allocation import USWeeklyAllocationWorkflow

TASK_QUEUE = os.environ.get("TEMPORAL_TASK_QUEUE", "learnfinance")
TEMPORAL_ADDRESS = os.environ.get("TEMPORAL_ADDRESS", "localhost:7233")
MAX_CONCURRENT_ACTIVITIES = int(
    os.environ.get("TEMPORAL_MAX_CONCURRENT_ACTIVITIES", "10")
)

ALL_WORKFLOWS = [
    USPatchTSTNewsWorkflow,
    IndiaDoubleHRPWorkflow,
    IndiaWeeklyAllocationWorkflow,
    IndiaWeeklyTrainingWorkflow,
    USAlphaHRPWorkflow,
    USDoubleHRPWorkflow,
    USForecastersTrainingWorkflow,
    USPPODiscoveryAllocationWorkflow,
    USPPODiscoveryTrainingWorkflow,
    USSACHalalAllocationWorkflow,
    USSACHalalTrainingWorkflow,
    USSACTrainingWorkflow,
    USWeeklyAllocationWorkflow,
]

ALL_ACTIVITIES = [
    refresh_patchtst_news,
    # Inference / signals / allocators
    get_monday_decision_window,
    materialize_news_window,
    query_news_window,
    get_lstm_forecast,
    get_patchtst_forecast,
    get_adjusted_closes,
    get_market_history,
    infer_sac,
    allocate_hrp,
    select_sticky_top_n,
    select_rank_band_top_n,
    score_halal_new_with_patchtst,
    score_halal_india_with_patchtst,
    record_final_weights,
    get_previous_final_allocation,
    # Portfolio / orders
    get_active_symbols,
    get_sac_portfolio,
    get_ibkr_sac_halal_portfolio,
    get_hrp_portfolio,
    get_dhrp_portfolio,
    submit_orders_sac,
    submit_orders_ibkr_sac_halal,
    submit_orders_hrp,
    submit_orders_dhrp,
    get_order_history_sac,
    get_order_history_ibkr_sac_halal,
    check_order_statuses,
    check_order_statuses_ibkr,
    get_alpaca_clock,
    resolve_next_attempt,
    resolve_next_attempt_ibkr,
    # Execution / experience
    generate_orders_sac,
    generate_sell_orders_sac,
    generate_buy_orders_sac,
    generate_orders_dhrp,
    generate_orders_alpha_hrp,
    generate_paper_allocation,
    store_experience_sac,
    update_execution_sac,
    # Reporting
    generate_summary,
    send_weekly_email,
    generate_india_alpha_hrp_summary,
    send_india_alpha_hrp_email,
    generate_double_hrp_summary,
    send_double_hrp_email,
    generate_us_double_hrp_summary,
    send_us_double_hrp_email,
    generate_us_alpha_hrp_summary,
    send_us_alpha_hrp_email,
    # Training
    fetch_halal_new_universe,
    fetch_halal_filtered_universe,
    fetch_halal_universe,
    fetch_nifty_shariah_500_universe,
    fetch_halal_india_universe_training,
    run_news_backfill,
    preflight_sac_training,
    train_lstm,
    train_patchtst,
    train_sac,
    train_india_patchtst,
    generate_forecasters_training_summary,
    send_forecasters_training_email,
    generate_sac_training_summary,
    send_sac_training_email,
    generate_india_training_summary,
    send_india_training_email,
    # PPO discovery
    get_ppo_discovery_portfolio,
    build_ppo_discovery_state,
    infer_ppo_discovery,
    prepare_and_infer_ppo_discovery,
    generate_orders_ppo_discovery,
    submit_orders_ppo_discovery,
    store_experience_ppo_discovery,
    get_order_history_ppo_discovery,
    update_execution_ppo_discovery,
    label_ppo_discovery_experience,
    generate_ppo_discovery_summary,
    send_ppo_discovery_email,
    etl_ppo_discovery_news,
    preflight_ppo_discovery_training,
    train_ppo_discovery,
    generate_ppo_discovery_training_summary,
    send_ppo_discovery_training_email,
]


async def main():
    client = await Client.connect(
        TEMPORAL_ADDRESS, data_converter=pydantic_data_converter
    )
    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=ALL_WORKFLOWS,
        activities=ALL_ACTIVITIES,
        activity_executor=ThreadPoolExecutor(max_workers=MAX_CONCURRENT_ACTIVITIES),
        max_concurrent_activities=MAX_CONCURRENT_ACTIVITIES,
    )
    print(f"Worker started on task queue '{TASK_QUEUE}' ({TEMPORAL_ADDRESS})")
    print(f"  Max concurrent activities: {MAX_CONCURRENT_ACTIVITIES}")
    print(f"  Workflows: {len(ALL_WORKFLOWS)}")
    print(f"  Activities: {len(ALL_ACTIVITIES)}")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
