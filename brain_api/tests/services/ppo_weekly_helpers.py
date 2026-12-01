"""Canonical request context for isolated weekly PPO tests."""

RUN = "paper:halal_new:2026-08-31"
BODY = {
    "as_of": "2026-08-31T09:00:00-04:00",
    "run_id": RUN,
    "attempt": 1,
    "universe": "halal_new",
    "current_weights": {"CASH": 1.0},
}
