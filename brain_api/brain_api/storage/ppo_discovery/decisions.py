"""Immutable per-attempt PPO decisions; tensors never need workflow transport."""

import hashlib
import json
from pathlib import Path

from brain_api.core.ppo_discovery.schemas import canonical_json_bytes, sha256_digest
from brain_api.storage.atomic import atomic_write_json, exclusive_file_lock
from brain_api.storage.base import DEFAULT_DATA_PATH


class PPOWeeklyConflict(ValueError):
    """A run/attempt already identifies different decision evidence."""


class PPODiscoveryDecisionStorage:
    def __init__(self, base_path: Path | str | None = None):
        self.base_path = Path(base_path if base_path is not None else DEFAULT_DATA_PATH)
        self.root = self.base_path / "ppo_discovery" / "decisions"

    def _run_key(self, run_id: str) -> str:
        return hashlib.sha256(run_id.encode()).hexdigest()

    def _run_path(self, run_id: str) -> Path:
        return self.root / self._run_key(run_id)

    def reference(self, run_id: str, attempt: int) -> str:
        return f"ppo_discovery:{self._run_key(run_id)}:{attempt}"

    def lock_run(self, run_id: str):
        return exclusive_file_lock(self._run_path(run_id) / "decision.lock")

    def latest_attempt(self, run_id: str) -> int:
        return max(
            (
                int(p.stem.removeprefix("attempt-"))
                for p in self._run_path(run_id).glob("attempt-*.json")
            ),
            default=0,
        )

    def load(self, run_id: str, attempt: int) -> dict | None:
        path = self._run_path(run_id) / f"attempt-{attempt}.json"
        if not path.exists():
            return None
        envelope = json.loads(path.read_text())
        record = envelope["record"]
        if envelope.get("schema_version") != 1 or sha256_digest(record) != envelope.get(
            "checksum"
        ):
            raise ValueError("PPO decision receipt checksum mismatch")
        if record.get("run_id") != run_id or record.get("attempt") != attempt:
            raise ValueError("PPO decision receipt identity mismatch")
        return record

    def save(self, run_id: str, attempt: int, record: dict) -> str:
        if (
            attempt < 1
            or record.get("run_id") != run_id
            or record.get("attempt") != attempt
        ):
            raise ValueError("invalid PPO decision identity")
        existing = self.load(run_id, attempt)
        if existing is not None:
            if canonical_json_bytes(existing) != canonical_json_bytes(record):
                raise PPOWeeklyConflict(
                    "PPO run/attempt already has a different decision"
                )
            return self.reference(run_id, attempt)
        atomic_write_json(
            self._run_path(run_id) / f"attempt-{attempt}.json",
            {
                "schema_version": 1,
                "checksum": sha256_digest(record),
                "record": record,
            },
        )
        return self.reference(run_id, attempt)
