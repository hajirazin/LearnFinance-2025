"""Small, explicit contracts for a complete weekly PPO decision."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from brain_api.core.ppo_discovery.schemas import canonical_json_bytes
from brain_api.core.weekly_decision import require_monday_decision_cutoff

PPO_WEEKLY_MAX_BYTES = 256 * 1024
PPO_WEEKLY_ERROR_CHARS = 2048


class PPOWeeklyPayloadError(ValueError):
    """The compact decision unexpectedly exceeded its transport budget."""


class PPOWeeklyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    as_of: datetime
    run_id: str = Field(min_length=1, max_length=128)
    attempt: int = Field(ge=1, strict=True)
    current_weights: dict[str, FiniteFloat]
    universe: Literal["halal_new"] = "halal_new"

    @model_validator(mode="after")
    def validate_identity(self):
        if self.as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        cutoff = require_monday_decision_cutoff(self.as_of)
        if self.run_id != f"paper:halal_new:{cutoff.date().isoformat()}":
            raise ValueError(
                "run_id must identify the decision Monday and halal_new universe"
            )
        self.as_of = cutoff
        return self

    def identity(self) -> dict:
        return {
            **self.model_dump(mode="json"),
            "as_of": self.as_of.astimezone(UTC).isoformat(),
        }


class PPOWeeklyResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model_type: Literal["ppo_discovery"]
    model_version: str
    universe: Literal["halal_new"]
    selected_symbols: list[str] = Field(max_length=15)
    selection_order: list[str] = Field(max_length=15)
    k: int = Field(ge=0, le=15)
    percentage_weights: dict[str, FiniteFloat]
    state_digest: str
    evidence_manifest_sha256: str
    explanations: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    decision_ref: str
    experience_record_id: str

    def require_transport_budget(self):
        size = len(canonical_json_bytes(self.model_dump(mode="json")))
        if size >= PPO_WEEKLY_MAX_BYTES:
            raise PPOWeeklyPayloadError(
                f"PPO weekly result exceeds {PPO_WEEKLY_MAX_BYTES}-byte budget (size={size})"
            )
        return size
