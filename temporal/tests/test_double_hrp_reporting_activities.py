"""Double HRP reporting transports preserve appended optional rank thresholds."""

import pytest

from activities import reporting
from tests._fake_client import FakeClient, patch_client


@pytest.mark.parametrize("hold_threshold", [None, 25])
@pytest.mark.parametrize("market", ["us", "india"])
@pytest.mark.parametrize("email", [False, True])
def test_retention_policy_forwarded(
    hold_threshold, market, email, stage2_alloc, summary_resp, email_resp
):
    prefix = "us_" if market == "us" else ""
    name = (
        f"send_{prefix}double_hrp_email"
        if email
        else f"generate_{prefix}double_hrp_summary"
    )
    path = (
        f"/email/{market}-double-hrp-report"
        if email
        else f"/llm/{market}-double-hrp-summary"
    )
    response = email_resp if email else summary_resp
    client = FakeClient({path: response.model_dump()})
    kwargs = dict(
        stage1=stage2_alloc,
        stage2=stage2_alloc,
        universe="halal_new" if market == "us" else "nifty_shariah_500",
        top_n=15,
    )
    if hold_threshold is not None:
        kwargs["hold_threshold"] = hold_threshold
    if email:
        kwargs.update(
            summary=summary_resp,
            target_week_start="2026-11-30",
            target_week_end="2026-12-04",
            as_of_date="2026-11-30",
        )
    with patch_client(reporting, client):
        result = getattr(reporting, name)(**kwargs)
    assert result == response
    assert len(client.calls) == 1
    assert client.calls[0]["path"] == path
    assert client.calls[0]["json"]["hold_threshold"] == hold_threshold
