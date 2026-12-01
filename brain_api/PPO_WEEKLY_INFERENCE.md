# Weekly PPO inference without tensor transport

The new production path uses one Temporal activity,
`prepare_and_infer_ppo_discovery`, and one API operation:
`POST /inference/ppo-discovery/weekly`.

The request contains `as_of` (Monday 09:00 America/New_York),
`run_id` (`paper:halal_new:YYYY-MM-DD`), positive `attempt`, `current_weights`,
and `universe="halal_new"`. It contains no canonical state or price tensor.

Brain API loads one promoted artifact and uses its scalers, HMM and policy
throughout preparation and inference. Existing shared HF-first news preparation,
price checks and model calculations remain in use. Before returning success it
saves the full decision evidence and intended experience. The response contains
the allocation, existing explanations/digests, `decision_ref` and
`experience_record_id`; it has a 256 KiB transport budget.

## Persistence and retries

Decision receipts live under
`data/ppo_discovery/decisions/<sha256(run_id)>/attempt-<N>.json`.
They contain the request identity, model identity, full canonical state,
universe snapshot, allocation and an integrity checksum. References are opaque
identifiers, not client-supplied filesystem paths.

Requests for the same run serialize. An identical retry reuses its immutable
receipt, including after `current` changes, and completes any interrupted
experience persistence. A different request for an existing run/attempt returns
409. Stale attempts cannot replace newer decisions or experience. Retrying an
existing experience preserves execution and reward fields. Explicitly advancing
the attempt retains the existing weekly experience-ID contract.

Atomic replacement protects decision and experience files from partial writes.
A persistence failure is an API failure and cannot produce an allocation for the
workflow to execute. This operation never submits orders itself.

Receipts and experience are local run evidence, separate from HF model/news
storage. They must be preserved when moving the API's data volume.

## Ordered rollout and retirement

The implementation is the additive first changeset. New workflow executions use
`workflow.patched("ppo-weekly-combined-inference-v1")` and the combined activity.
Pre-change histories retain their original activity sequence for replay. Schedule
IDs, run IDs, attempt resolution and broker execution remain unchanged.

The split APIs are deprecated in OpenAPI and retained temporarily:

- `POST /signals/ppo-discovery/state`
- the full-state `POST /inference/ppo-discovery` contract

The retirement changeset must wait until authorized read-only operational checks
confirm that no pre-change executions or retained histories require them. At that
point remove the two route registrations/request DTOs, the legacy activity
registrations and the old workflow branch; retain the patch marker according to
Temporal's documented patch-deprecation lifecycle. Test route retirement and
worker registration in that changeset. Do not remove these paths merely because
new histories pass replay tests.

Implementation/testing does not authorize Pi access, deployment, restarts,
schedule changes, workflow resets, model training or order submission. Today's
failed production run is not reset or retried automatically.

## Verification checklist

- [x] Real state preparation at 418 and 512 symbols; tensor remains in API storage.
- [x] Parity of state digests, weights, selection and explanations.
- [x] Real activity-to-API test with the worker's Temporal data converter.
- [x] Duplicate/concurrent requests, identity conflicts and persistence retries.
- [x] Small error results and fail-closed provider/model/price/storage checks.
- [x] Complete combined/legacy workflow tests and replay.
- [x] Converter checks for downstream portfolio/order/history/reporting payloads.
- [x] Full suites: 1,516 Brain API, 136 Temporal, 257 research tests passed.
- [x] Repository-wide Ruff checks/format and configured hooks passed.
- [ ] Separately authorized rollout and conditional legacy API retirement.
