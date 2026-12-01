"""Legacy state API retained until pre-combination workflow histories drain."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from brain_api.core.ppo_discovery.config import UNIVERSE_NAME
from brain_api.core.ppo_discovery.schemas import PPODiscoveryError
from brain_api.core.vix_fallback import VixFallbackError
from brain_api.core.weekly_decision import MondayCutoffError
from brain_api.news.errors import NewsError
from brain_api.news.service import raise_http_status
from brain_api.services.ppo_discovery_state import prepare_ppo_discovery_state

router = APIRouter()


class PPOStateRequest(BaseModel):
    as_of: str
    run_id: str
    attempt: int = Field(ge=1)
    current_weights: dict[str, float]
    universe: str = UNIVERSE_NAME


@router.post("/ppo-discovery/state", deprecated=True)
def build_state(request: PPOStateRequest) -> dict:
    if request.universe != UNIVERSE_NAME:
        raise HTTPException(
            422, f"Unknown universe '{request.universe}' for ppo_discovery"
        )
    try:
        as_of = datetime.fromisoformat(request.as_of)
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=UTC)
        return prepare_ppo_discovery_state(as_of, request.current_weights).to_dict()
    except (MondayCutoffError, PPODiscoveryError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except NewsError as exc:
        raise HTTPException(raise_http_status(exc), str(exc)) from exc
    except VixFallbackError as exc:
        raise HTTPException(503, str(exc)) from exc
