"""New rank-band and legacy percentage-point Double HRP reporting contracts."""

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from brain_api.main import app
from brain_api.routes.llm.providers import LLMResponse, get_llm_provider


@pytest.fixture
def payload():
    stage = {
        "percentage_weights": {"B.NS": 50.0, "A.NS": 50.0},
        "symbols_used": 2,
        "symbols_excluded": [],
        "lookback_days": 756,
        "as_of_date": "2026-11-30",
    }
    return {
        "stage1": stage,
        "stage2": {**stage, "lookback_days": 252},
        "universe": "nifty_shariah_500",
        "top_n": 15,
        "hold_threshold": 25,
        "summary": {"para_1_screening_overview": "Test allocation."},
        "target_week_start": "2026-11-30",
        "target_week_end": "2026-12-04",
        "as_of_date": "2026-11-30",
        "kept_count": 0,
        "fillers_count": 2,
        "previous_year_week_used": None,
    }


@pytest.mark.parametrize("market", ["us", "india"])
@pytest.mark.parametrize("rank_band", [True, False])
def test_email_policy_and_cold_start(payload, market, rank_band):
    if not rank_band:
        payload.pop("hold_threshold")
    with patch(
        "brain_api.routes.email.weekly_report.send_html_email", return_value=True
    ):
        response = TestClient(app).post(
            f"/email/{market}-double-hrp-report", json=payload
        )
    assert response.status_code == 200, response.text
    html = response.json()["body"]
    assert "(cold start)" in html
    assert "A.NS" in html
    if rank_band:
        assert "Rank-band" in html
        assert "K_hold=25" in html
        assert "weight moved" not in html
        assert "weight-band" not in html.lower()
        screen = html[
            html.index("Stage 1: Screening") : html.index("Stage 2: Final Allocation")
        ]
        assert screen.index("A.NS") < screen.index("B.NS")
    else:
        assert "Weight-band" in html
        assert "1.0pp" in html


@pytest.mark.parametrize("market", ["us", "india"])
@pytest.mark.parametrize("rank_band", [True, False])
def test_summary_describes_actual_rule(payload, market, rank_band):
    prompts = []

    class Provider:
        name = "test"

        def generate(self, prompt):
            prompts.append(prompt)
            return LLMResponse(
                content=json.dumps(payload["summary"]), model="test", tokens_used=1
            )

    if not rank_band:
        payload.pop("hold_threshold")
    app.dependency_overrides[get_llm_provider] = lambda: Provider()
    try:
        response = TestClient(app).post(
            f"/llm/{market}-double-hrp-summary", json=payload
        )
    finally:
        app.dependency_overrides.pop(get_llm_provider, None)
    assert response.status_code == 200, response.text
    assert len(prompts) == 1
    if rank_band:
        assert "K_hold=25" in prompts[0]
        assert "weight-band" not in prompts[0].lower()
        assert "#1 A.NS" in prompts[0]
        assert "#2 B.NS" in prompts[0]
    else:
        assert "Weight-band sticky selection" in prompts[0]
        assert "1.0pp" in prompts[0]
