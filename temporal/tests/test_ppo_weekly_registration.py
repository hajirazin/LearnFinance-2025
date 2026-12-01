"""New runs use the combined activity while legacy history support remains staged."""

from activities.ppo_discovery_inference import prepare_and_infer_ppo_discovery
from worker import ALL_ACTIVITIES


def test_worker_registers_combined_once_and_preserves_legacy_for_replay():
    assert ALL_ACTIVITIES.count(prepare_and_infer_ppo_discovery) == 1
    names = {fn.__name__ for fn in ALL_ACTIVITIES}
    assert {
        "build_ppo_discovery_state",
        "infer_ppo_discovery",
        "store_experience_ppo_discovery",
    } <= names
