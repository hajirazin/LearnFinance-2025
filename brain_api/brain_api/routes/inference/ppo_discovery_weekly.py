"""One compact weekly PPO API; preparation and tensors remain server-side."""

import logging

from fastapi import APIRouter, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from brain_api.core.ppo_discovery.schemas import PPODiscoveryError
from brain_api.core.vix_fallback import VixFallbackError
from brain_api.news.errors import NewsError
from brain_api.news.service import raise_http_status
from brain_api.services.ppo_discovery_models import (
    PPO_WEEKLY_ERROR_CHARS,
    PPOWeeklyPayloadError,
    PPOWeeklyRequest,
    PPOWeeklyResponse,
)
from brain_api.services.ppo_discovery_weekly import PPOWeeklyService
from brain_api.storage.base import DEFAULT_DATA_PATH
from brain_api.storage.ppo_discovery.decisions import PPOWeeklyConflict

logger = logging.getLogger(__name__)


class _WeeklyRoute(APIRoute):
    def get_route_handler(self):
        handler = super().get_route_handler()

        async def bounded_validation(request):
            try:
                return await handler(request)
            except RequestValidationError as exc:
                # Validation errors normally echo arbitrary input, including tensors.
                raise HTTPException(422, "Invalid PPO weekly request") from exc

        return bounded_validation


router = APIRouter(route_class=_WeeklyRoute)


def get_weekly_service():
    from brain_api.main import shutdown_event

    def cancelled():
        if shutdown_event.is_set():
            raise OSError("PPO weekly preparation cancelled by shutdown")

    return PPOWeeklyService(base_path=DEFAULT_DATA_PATH, check_cancelled=cancelled)


@router.post("/ppo-discovery/weekly", response_model=PPOWeeklyResponse)
def infer_weekly_ppo(request: PPOWeeklyRequest):
    try:
        return get_weekly_service().run(request)
    except PPOWeeklyConflict as exc:
        raise HTTPException(409, str(exc)[:PPO_WEEKLY_ERROR_CHARS]) from exc
    except (PPODiscoveryError, PPOWeeklyPayloadError) as exc:
        raise HTTPException(422, str(exc)[:PPO_WEEKLY_ERROR_CHARS]) from exc
    except NewsError as exc:
        raise HTTPException(
            raise_http_status(exc), str(exc)[:PPO_WEEKLY_ERROR_CHARS]
        ) from exc
    except HTTPException as exc:
        raise HTTPException(
            exc.status_code, str(exc.detail)[:PPO_WEEKLY_ERROR_CHARS]
        ) from exc
    except (OSError, VixFallbackError) as exc:
        logger.error(
            "PPO weekly dependency/persistence failed run_id=%s attempt=%s error_type=%s",
            request.run_id,
            request.attempt,
            type(exc).__name__,
        )
        raise HTTPException(
            503, "PPO weekly artifact, data or persistence unavailable"
        ) from exc
    except Exception as exc:
        logger.error(
            "PPO weekly failed run_id=%s attempt=%s error_type=%s",
            request.run_id,
            request.attempt,
            type(exc).__name__,
        )
        raise HTTPException(503, "PPO weekly inference unavailable") from exc
