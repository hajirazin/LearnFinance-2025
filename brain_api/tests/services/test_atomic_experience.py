"""An interrupted experience write must leave the previous record intact."""

import pytest

from brain_api.routes.experience_models import ExperienceRecord
from brain_api.storage import atomic
from brain_api.storage.experience import ExperienceStorage


def test_failed_replacement_keeps_previous_experience(tmp_path, monkeypatch):
    store = ExperienceStorage(tmp_path)
    record = ExperienceRecord(
        run_id="test:ppo_discovery",
        week_start="2026-08-31",
        week_end="2026-09-07",
        model_type="ppo_discovery",
        model_version="v1",
        state={"current_weights": {"CASH": 1.0}},
        intended_action={"CASH": 1.0},
    )
    store.store(record)

    def fail(*args):
        raise OSError("disk failure")

    monkeypatch.setattr(atomic.os, "replace", fail)
    with pytest.raises(OSError, match="disk failure"):
        store.store(record.model_copy(update={"model_version": "v2"}))
    assert store.load(record.run_id).model_version == "v1"
    assert list(store._experience_path.glob("*.tmp")) == []
