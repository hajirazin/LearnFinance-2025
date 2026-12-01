"""The weekly API persists full evidence and returns only a compact decision."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from brain_api.core.ppo_discovery import config, inference
from brain_api.core.ppo_discovery.news_adapter import news_adapter_revision
from brain_api.core.ppo_discovery.synthetic import make_synthetic_state
from brain_api.main import app
from brain_api.news.models import NEWS_SCHEMA_VERSION, NEWS_SENTIMENT_REVISION
from brain_api.routes.inference import ppo_discovery_weekly as route
from brain_api.services import ppo_discovery_weekly as weekly


@pytest.fixture
def weekly_case(tmp_path, monkeypatch):
    state = make_synthetic_state()
    metadata = {
        "version": "v-one",
        "ppo_discovery_schema_version": config.PPO_DISCOVERY_SCHEMA_VERSION,
        "architecture": config.PPO_DISCOVERY_ARCHITECTURE,
        "asset_feature_names": list(config.ASSET_FEATURE_NAMES),
        "global_feature_names": list(config.GLOBAL_FEATURE_NAMES),
        "news_required": True,
        "experiment_variant": "full",
        "news_schema_version": NEWS_SCHEMA_VERSION,
        "finbert_revision": NEWS_SENTIMENT_REVISION,
        "news_adapter_revision": news_adapter_revision(),
    }
    artifacts = SimpleNamespace(version="v-one", metadata=metadata, feature_scalers={})
    loader = Mock(return_value=artifacts)
    prepare = Mock(return_value=state)
    policy_calls = []

    class Policy:
        def infer_decision(self, state):
            policy_calls.append(state.state_digest)
            return {state.symbols[0]: 0.6, "CASH": 0.4}, (state.symbols[0],)

    monkeypatch.setattr(weekly, "load_current_artifacts_for_bucket", loader)
    monkeypatch.setattr(weekly, "prepare_ppo_discovery_state", prepare)
    monkeypatch.setattr(inference, "load_policy_from_artifacts", lambda *a: Policy())
    service = weekly.PPOWeeklyService(base_path=tmp_path)
    monkeypatch.setattr(route, "get_weekly_service", lambda: service)
    return SimpleNamespace(
        service=service,
        state=state,
        loader=loader,
        prepare=prepare,
        policy_calls=policy_calls,
        client=TestClient(app),
        tmp_path=tmp_path,
    )
