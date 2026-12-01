"""Bound weekly PPO results and error messages before workflow transport."""

import json

from temporalio.exceptions import ApplicationError

PPO_WEEKLY_MAX_BYTES = 256 * 1024
# Leave space for protobuf metadata around the JSON encoded by the worker.
PPO_PAYLOAD_ENVELOPE_BYTES = 1024
PPO_ERROR_MAX_CHARS = 2048


def require_small_payload(payload):
    if hasattr(payload, "model_dump"):
        payload = payload.model_dump(mode="json")
    size = len(
        json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    )
    if size + PPO_PAYLOAD_ENVELOPE_BYTES >= PPO_WEEKLY_MAX_BYTES:
        raise ApplicationError(
            "PPO weekly payload exceeds 256 KiB transport budget",
            type="PPOPayloadTooLarge",
            non_retryable=True,
        )


def weekly_http_error(response):
    detail = ""
    if len(response.content) <= 4096:
        try:
            value = response.json().get("detail", "")
            if isinstance(value, str):
                detail = value[:PPO_ERROR_MAX_CHARS]
        except (ValueError, AttributeError):
            pass
    permanent = 400 <= response.status_code < 500 and response.status_code not in (
        408,
        429,
    )
    return ApplicationError(
        f"PPO weekly inference HTTP {response.status_code}: {detail}",
        type="PPOWeeklyHTTPError",
        non_retryable=permanent,
    )
