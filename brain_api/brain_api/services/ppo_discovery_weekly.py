"""Prepare, infer and persist a weekly PPO decision entirely inside Brain API."""

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

from brain_api.core.model_buckets import ModelType, get_bucket
from brain_api.core.ppo_discovery.inference import (
    reject_schema_mismatch,
    run_ppo_discovery_inference,
)
from brain_api.core.ppo_discovery.schemas import (
    CanonicalPPOState,
    PPODiscoveryError,
    sha256_digest,
    state_to_digest_payload,
)
from brain_api.routes.experience_models import ExperienceRecord
from brain_api.services.ppo_discovery_models import PPOWeeklyRequest, PPOWeeklyResponse
from brain_api.services.ppo_discovery_state import prepare_ppo_discovery_state
from brain_api.storage.experience import ExperienceStorage
from brain_api.storage.policy import load_current_artifacts_for_bucket
from brain_api.storage.ppo_discovery.decisions import (
    PPODiscoveryDecisionStorage,
    PPOWeeklyConflict,
)

logger = logging.getLogger(__name__)


class PPOWeeklyService:
    def __init__(self, *, base_path: Path | str, check_cancelled=None):
        self.base_path = Path(base_path)
        self.decisions = PPODiscoveryDecisionStorage(self.base_path)
        self.experience = ExperienceStorage(self.base_path)
        self._cancel = check_cancelled or (lambda: None)

    def run(self, request: PPOWeeklyRequest) -> PPOWeeklyResponse:
        self._cancel()
        if request.as_of > datetime.now(UTC):
            raise PPODiscoveryError("cannot prepare a future PPO decision")
        identity = request.identity()
        identity_hash = sha256_digest(identity)
        with self.decisions.lock_run(request.run_id):
            self._cancel()
            if self.decisions.latest_attempt(request.run_id) > request.attempt:
                raise PPOWeeklyConflict(
                    "stale PPO attempt cannot replace a newer decision"
                )
            try:
                receipt = self.decisions.load(request.run_id, request.attempt)
            except (ValueError, KeyError) as exc:
                raise OSError("saved PPO decision evidence is unusable") from exc
            reused = receipt is not None
            if receipt is None:
                bucket = get_bucket(ModelType.PPO_DISCOVERY, "halal_new")
                artifacts = load_current_artifacts_for_bucket(
                    bucket=bucket, model_label=bucket.model_label
                )
                reject_schema_mismatch(artifacts.metadata)
                state = prepare_ppo_discovery_state(
                    request.as_of,
                    request.current_weights,
                    artifacts=artifacts,
                    base_path=self.base_path,
                    check_cancelled=self._cancel,
                )
                self._cancel()
                result = run_ppo_discovery_inference(
                    state, expected_digest=state.state_digest, artifacts=artifacts
                )
                allocation = PPOWeeklyResponse(
                    model_type=result.model_type,
                    model_version=result.model_version,
                    universe=result.universe,
                    selected_symbols=list(result.selected_symbols),
                    selection_order=list(result.selection_order),
                    k=result.k,
                    percentage_weights=result.percentage_weights,
                    state_digest=result.state_digest,
                    evidence_manifest_sha256=result.evidence_manifest_sha256,
                    explanations=result.explanations,
                    warnings=list(result.warnings),
                    decision_ref=self.decisions.reference(
                        request.run_id, request.attempt
                    ),
                    experience_record_id=f"{request.run_id}:ppo_discovery",
                )
                allocation.require_transport_budget()
                receipt = {
                    "run_id": request.run_id,
                    "attempt": request.attempt,
                    "as_of": identity["as_of"],
                    "request": identity,
                    "request_sha256": identity_hash,
                    "model_version": result.model_version,
                    "state_digest": state.state_digest,
                    "universe_snapshot": state.universe_snapshot.to_dict(),
                    "state": state.to_dict(),
                    "allocation": allocation.model_dump(mode="json"),
                }
                self._validate_receipt(request, allocation, state, receipt)
                self._cancel()
                self.decisions.save(request.run_id, request.attempt, receipt)
            elif (
                receipt.get("request_sha256") != identity_hash
                or receipt.get("request") != identity
            ):
                raise PPOWeeklyConflict(
                    "PPO run/attempt already belongs to a different request"
                )
            allocation = PPOWeeklyResponse.model_validate(receipt["allocation"])
            state = CanonicalPPOState.from_dict(receipt["state"])
            self._validate_receipt(request, allocation, state, receipt)
            size = allocation.require_transport_budget()
            self._cancel()
            self._store_experience(request, state, allocation)
            logger.info(
                "PPO weekly decision run_id=%s attempt=%s model=%s reused=%s response_bytes=%s ref=%s",
                request.run_id,
                request.attempt,
                allocation.model_version,
                reused,
                size,
                allocation.decision_ref,
            )
            return allocation

    def _validate_receipt(self, request, allocation, state, receipt):
        if (
            allocation.decision_ref
            != self.decisions.reference(request.run_id, request.attempt)
            or allocation.experience_record_id != f"{request.run_id}:ppo_discovery"
            or allocation.model_version != receipt["model_version"]
            or allocation.state_digest != receipt["state_digest"]
            or allocation.state_digest != sha256_digest(state_to_digest_payload(state))
            or allocation.evidence_manifest_sha256
            != sha256_digest(state.evidence_manifest)
            or state.current_weights != request.current_weights
            or datetime.fromisoformat(state.as_of) != request.as_of
        ):
            raise PPODiscoveryError("saved PPO decision digest or identity mismatch")

    def _store_experience(self, request, state, allocation):
        record_id = allocation.experience_record_id
        with self.experience.lock_record(record_id):
            previous = self.experience.load(record_id)
            if previous is not None:
                if (previous.attempt or 0) > request.attempt:
                    raise PPOWeeklyConflict(
                        "stale PPO attempt cannot overwrite newer experience"
                    )
                same = (
                    previous.state_digest == allocation.state_digest
                    and previous.model_version == allocation.model_version
                    and previous.intended_action == allocation.percentage_weights
                    and previous.universe == "halal_new"
                    and previous.model_type == "ppo_discovery"
                    and previous.run_id == record_id
                    and previous.week_start == request.as_of.date().isoformat()
                    and previous.week_end
                    == (request.as_of.date() + timedelta(days=7)).isoformat()
                    and previous.state
                    == {**state.to_dict(), "digest": allocation.state_digest}
                )
                if previous.attempt == request.attempt:
                    if not same:
                        raise PPOWeeklyConflict(
                            "stored PPO experience conflicts with decision"
                        )
                    return
                if previous.attempt is None and same:
                    self.experience.store(
                        previous.model_copy(update={"attempt": request.attempt})
                    )
                    return
                if previous.attempt is None and request.attempt == 1:
                    raise PPOWeeklyConflict(
                        "legacy PPO experience conflicts with this attempt"
                    )
            week_start = request.as_of.date()
            weights = allocation.percentage_weights
            self.experience.store(
                ExperienceRecord(
                    run_id=record_id,
                    attempt=request.attempt,
                    week_start=week_start.isoformat(),
                    week_end=(week_start + timedelta(days=7)).isoformat(),
                    model_type="ppo_discovery",
                    model_version=allocation.model_version,
                    universe="halal_new",
                    state={**state.to_dict(), "digest": allocation.state_digest},
                    state_digest=allocation.state_digest,
                    intended_action=weights,
                    action=weights,
                )
            )
