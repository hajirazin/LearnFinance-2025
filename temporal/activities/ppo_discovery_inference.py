"""Inference and state-building activities for ppo_discovery."""

from __future__ import annotations

import logging

import httpx
from temporalio import activity
from temporalio.exceptions import ApplicationError

from activities.client import BRAIN_API_URL, get_client
from activities.heartbeat import heartbeat_until_done
from activities.ppo_payloads import (
    PPO_WEEKLY_MAX_BYTES,
    require_small_payload,
    weekly_http_error,
)
from models.forecast_email import AlpacaPortfolioResponse
from models.ppo_discovery import PPOInferenceResponse, PPOWeeklyInferenceResponse

logger = logging.getLogger(__name__)

PPO_STATE_HTTP_TIMEOUT = httpx.Timeout(
    connect=30.0,
    read=7200.0,
    write=30.0,
    pool=30.0,
)


@activity.defn
def get_ppo_discovery_portfolio() -> AlpacaPortfolioResponse:
    with get_client() as client:
        response = client.get("/alpaca/portfolio", params={"account": "ppo_discovery"})
        response.raise_for_status()
    return AlpacaPortfolioResponse(**response.json())


@activity.defn
def build_ppo_discovery_state(
    as_of: str,
    run_id: str,
    attempt: int,
    current_weights: dict[str, float],
) -> dict:
    with heartbeat_until_done("ppo-discovery-state"):
        with httpx.Client(
            base_url=BRAIN_API_URL, timeout=PPO_STATE_HTTP_TIMEOUT
        ) as client:
            response = client.post(
                "/signals/ppo-discovery/state",
                json={
                    "as_of": as_of,
                    "run_id": run_id,
                    "attempt": attempt,
                    "current_weights": current_weights,
                    "universe": "halal_new",
                },
            )
        if response.status_code in {422, 503}:
            raise RuntimeError(f"ppo_discovery state failed: {response.text}")
        response.raise_for_status()
        return response.json()


@activity.defn
def infer_ppo_discovery(state: dict, state_digest: str) -> PPOInferenceResponse:
    with get_client() as client:
        response = client.post(
            "/inference/ppo-discovery",
            json={
                "state": state,
                "state_digest": state_digest,
                "universe": "halal_new",
            },
        )
        if response.status_code == 503:
            raise RuntimeError("no promoted ppo_discovery artifact")
        response.raise_for_status()
    return PPOInferenceResponse(**response.json())


@activity.defn
def prepare_and_infer_ppo_discovery(
    as_of: str,
    run_id: str,
    attempt: int,
    current_weights: dict[str, float],
) -> PPOWeeklyInferenceResponse:
    """One API call prepares/infer/persists; only a compact result enters history."""
    request = {
        "as_of": as_of,
        "run_id": run_id,
        "attempt": attempt,
        "current_weights": current_weights,
        "universe": "halal_new",
    }
    require_small_payload(request)
    with heartbeat_until_done("ppo-discovery-weekly", run_id, attempt):
        try:
            with httpx.Client(
                base_url=BRAIN_API_URL, timeout=PPO_STATE_HTTP_TIMEOUT
            ) as client:
                response = client.post("/inference/ppo-discovery/weekly", json=request)
        except httpx.RequestError as exc:
            raise ApplicationError(
                f"PPO weekly API connection failed ({type(exc).__name__})",
                type="PPOWeeklyConnectionError",
            ) from exc
        if response.status_code != 200:
            raise weekly_http_error(response)
        if len(response.content) + 1024 >= PPO_WEEKLY_MAX_BYTES:
            raise ApplicationError(
                "PPO weekly API result exceeds 256 KiB transport budget",
                type="PPOPayloadTooLarge",
                non_retryable=True,
            )
        try:
            result = PPOWeeklyInferenceResponse.model_validate(response.json())
            require_small_payload(result)
        except (ValueError, TypeError) as exc:
            raise ApplicationError(
                "Invalid compact PPO weekly result",
                type="PPOWeeklyInvalidResult",
                non_retryable=True,
            ) from exc
        if (
            result.experience_record_id != f"{run_id}:ppo_discovery"
            or result.model_type != "ppo_discovery"
            or result.universe != "halal_new"
            or result.skipped
        ):
            raise ApplicationError(
                "PPO weekly result identity mismatch",
                type="PPOWeeklyInvalidResult",
                non_retryable=True,
            )
        return result
