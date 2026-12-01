"""Pydantic payloads for ppo_discovery Temporal activities."""

from pydantic import BaseModel, Field


class PPOStateResponse(BaseModel):
    state: dict
    state_digest: str
    run_id: str | None = None
    attempt: int | None = None


class PPOInferenceResponse(BaseModel):
    model_type: str
    model_version: str
    universe: str
    selected_symbols: list[str]
    selection_order: list[str]
    k: int
    percentage_weights: dict[str, float]
    state_digest: str
    evidence_manifest_sha256: str
    explanations: dict = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    skipped: bool = False
    skip_reason: str | None = None


class PPOWeeklyInferenceResponse(PPOInferenceResponse):
    """Allocation with durable audit references, never tensor state."""

    model_config = {"extra": "forbid", "allow_inf_nan": False}
    decision_ref: str = Field(min_length=1, max_length=256)
    experience_record_id: str = Field(min_length=1, max_length=256)
