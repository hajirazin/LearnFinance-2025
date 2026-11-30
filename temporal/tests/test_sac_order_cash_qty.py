"""Preserve cash sizing across SAC generation, Temporal history, and submission."""

import pytest
from temporalio.contrib.pydantic import pydantic_data_converter

from activities import execution, portfolio
from models import GenerateOrdersResponse
from tests._fake_client import FakeClient, patch_client


@pytest.mark.parametrize("side", ["buy", "sell"])
@pytest.mark.parametrize("cash_qty", [1213.91, None])
async def test_sac_cash_qty_survives_temporal_and_ibkr_submission(
    side, cash_qty, sac_alloc, sac_portfolio_no_open
):
    order = {
        "client_order_id": f"paper:halal:2026-11-30:attempt-1:TSLA:{side.upper()}",
        "symbol": "TSLA",
        "side": side,
        "qty": 3.1622,
        "type": "market",
        "time_in_force": "day",
    }
    if cash_qty is not None:
        order["cash_qty"] = cash_qty
    fake = FakeClient(
        {
            "/orders/generate": {
                "orders": [order],
                "summary": {
                    "buys": int(side == "buy"),
                    "sells": int(side == "sell"),
                    "total_buy_value": 1213.91 if side == "buy" else 0,
                    "total_sell_value": 1213.91 if side == "sell" else 0,
                    "turnover_pct": 4,
                    "skipped_small_orders": 0,
                },
                "prices_used": {"TSLA": 383.88},
            },
            "/ibkr/submit-orders": {
                "account": "sac_halal",
                "orders_submitted": 1,
                "orders_failed": 0,
                "results": [],
            },
            "/alpaca/submit-orders": {
                "account": "sac",
                "orders_submitted": 1,
                "orders_failed": 0,
                "results": [],
            },
        }
    )
    generate = (
        execution.generate_buy_orders_sac
        if side == "buy"
        else execution.generate_sell_orders_sac
    )
    with patch_client(execution, fake), patch_client(portfolio, fake):
        generated = generate(
            sac_alloc, sac_portfolio_no_open, "paper:halal:2026-11-30", 1, "sac_halal"
        )
        payloads = await pydantic_data_converter.encode([generated])
        restored = (
            await pydantic_data_converter.decode(payloads, [GenerateOrdersResponse])
        )[0]
        portfolio.submit_orders_ibkr_sac_halal(restored)
        portfolio.submit_orders_sac(restored)

    ibkr_order = fake.calls[1]["json"]["orders"][0]
    assert ibkr_order.get("cash_qty") == cash_qty
    assert ibkr_order["qty"] == 3.1622
    assert ibkr_order["type"] == "market"
    assert fake.calls[1]["path"] == "/ibkr/submit-orders"
    alpaca_order = fake.calls[2]["json"]["orders"][0]
    assert "cash_qty" not in alpaca_order
    assert alpaca_order["qty"] == 3.1622


@pytest.mark.parametrize(
    ("qty", "cash_qty", "sizing"),
    [
        (3.1622, 1213.91, {"cashQty": 1213.91}),
        (3, 1213.91, {"quantity": 3}),
        (3.1622, None, {"quantity": 3.1622}),
    ],
)
def test_ibkr_client_sends_one_sizing_field(monkeypatch, qty, cash_qty, sizing):
    """Run the real broker adapter with an offline transport."""
    from pathlib import Path

    import httpx

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "brain_api"))
    from brain_api.core import ibkr_client

    requests = []

    def respond(request):
        import json

        if request.url.path.endswith("/secdef/search"):
            return httpx.Response(200, json=[{"conid": 76792991}])
        assert request.url.path == "/v1/api/iserver/account/DU_TEST/orders"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json=[{"order_id": "1", "order_status": "Submitted"}]
        )

    monkeypatch.setattr(
        ibkr_client,
        "_get_client",
        lambda: httpx.Client(transport=httpx.MockTransport(respond)),
    )
    config = ibkr_client.IBKRConnectionConfig(
        "sac_halal", "ibkr.invalid", 5000, 11, "DU_TEST", "https://ibkr.invalid/v1/api"
    )
    result = ibkr_client.submit_order(
        config,
        ibkr_client.IBKROrderSpec(
            "TSLA", qty, "sell", "market", "day", None, "sell-test", "USD", cash_qty
        ),
    )
    assert result.status == "Submitted"
    assert requests == [
        {
            "orders": [
                {
                    "conid": 76792991,
                    "orderType": "MKT",
                    "side": "SELL",
                    "tif": "DAY",
                    "cOID": "sell-test",
                    **sizing,
                }
            ]
        }
    ]
