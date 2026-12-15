# ROG-DOMAIN — Domain model and lifecycle

**Status:** Proposed | Depends on PRODUCT.md, EVIDENCE_CONTRACT.md

## 1. Boundaries

Incident Management owns the case and lifecycle; Evidence owns provenance and access; Investigation owns runs, hypotheses and tool execution; Knowledge owns corpus ingestion and versioning; Reporting builds immutable snapshots from run results. These are logical modules, not independently deployed services. Configuration and identity remain platform concerns.

All tenant-scoped operations MUST receive authenticated identity from transport; never trust tenant or principal asserted in request bodies. All case data MUST be scoped to tenant and case; access MUST be checked for each operation, including export, raw artifacts, evidence, and retries. IDs are opaque UUIDs/ULIDs generated server-side; knowing an ID grants no access.

## 2. Entities and minimum fields

| Entity | Required fields and purpose |
|---|---|
| Incident | id, tenant_id, created_by, title, description, affected_services[], environment, time_window, status, revision, created_at, updated_at |
| Artifact | id, tenant_id, incident_id (nullable only for shared knowledge), kind, source, content_digest, object_ref, imported_at, observed_time_range (nullable), parse_status, parser_version |
| Observation | id, incident_id, artifact_id, event_time (nullable), received_at, service, kind, attributes, source_locator |
| Evidence | id, incident_id, investigation_id, artifact_id, locator, excerpt, integrity_digest, observed_at (nullable), retrieved_at, classification; see evidence contract |
| Investigation | id, incident_id, requested_by, state, input_snapshot, budget, config_digest, model_identity, tool_registry_version, created_at, started_at, completed_at, stop_reason |
| Hypothesis | id, investigation_id, statement, testable_prediction, status, evidence_links[], missing_checks[], rationale |
| ToolExecution | id, investigation_id, step_id, tool_name, redacted_args, state, started_at, finished_at, output_artifact_ids[], error_code |
| Recommendation | id, investigation_id, action, classification, evidence_ids[], runbook_ref (nullable), prerequisites[], risks[], requires_human_approval |
| IncidentReport | id, incident_id, investigation_id, revision, outcome, observations[], hypotheses[], recommendations[], limitations[], created_at, evidence_ids[] |

Every timestamp MUST be ISO 8601 UTC internally. Original timestamps and timezone assumptions MUST be preserved; absent/ambiguous time MUST NOT be fabricated. Incident severity is optional and supplied by the operator or alert, not guessed by the agent.

## 3. Invariants

- An incident can have multiple runs, but at most one queued/running/waiting_for_input/cancelling run in the initial MVP. Repeated start requests with the same idempotency key return the same run. Starting a new run with different parameters while active returns a conflict.
- A run captures an immutable input snapshot: selected artifact versions and digests, knowledge corpus generation, scope, model and policy identity, and authorized tools. Later uploads do not change that snapshot.
- Published reports and evidence records are immutable during normal use; corrections create a new version. Authorized retention deletion overrides immutability and leaves a non-sensitive tombstone, not the deleted payload.
- References MUST resolve within the run scope and identity. Knowledge may be shared within the authorized workspace; imported incident telemetry may not leak into the general corpus or other incidents.
- An evidence link has relationship `supports`, `contradicts`, or `context_only`; context_only never counts as proof.
- The agent MUST NOT set `incident.status=resolved/closed` or mark a hypothesis human-confirmed. Human confirmation requires actor, timestamp, and rationale.

## 4. State machines

Incident: `open -> investigating -> review -> resolved -> closed`. `investigating -> open` when a run is cancelled/failed without reviewable results or a clarification expires without reviewable results; `review -> investigating` on a new run; `resolved/closed -> open` via authorized explicit reopen event. The backend owns transitions; revision checks reject stale writes. Resolved means the operator has marked service restored or accepted resolution, not that the agent produced a report. Closing is explicit and independent of the agent's certainty.

Investigation: `queued -> running -> completed | inconclusive | failed | cancelled`. `running -> cancelling -> cancelled`; `queued -> cancelled` and `waiting_for_input -> cancelled` directly. `running -> waiting_for_input` when a blocking clarification is needed; it records a checkpoint, frees execution capacity and resumes only by an explicit response before deadline. On expiry, transition to inconclusive with stop_reason clarification_expired; if the required input arrives later, create a new run. Terminal runs never resume. A report may exist for completed/inconclusive/cancelled/failed runs, explicitly labelled partial when appropriate. Outcome and execution state are distinct: completed does not imply a confirmed root cause.

Hypothesis: `proposed -> investigating -> supported | contradicted | insufficient_evidence`; a supported hypothesis can become contradicted if new evidence arrives within the same run. Final statuses are frozen at terminal run. No numeric confidence presented as calibrated probability.

## 5. Persistence and concurrency

Use a durable repository port for cases, runs, steps, hypotheses and report metadata, and the existing object store for large artifacts. Choose the concrete adapter during implementation after validating local/AWS semantics; DynamoDB is the natural candidate given current infrastructure. Conditional writes/CAS on revisions and a run lease with fencing prevent stale workers from committing after cancellation or ownership changes. Tool reads can repeat; duplicate executions and report publications MUST be prevented by step/idempotency IDs. A restart MUST NOT silently lose terminal reports or rerun already committed steps. Stale running leases must be recoverable or explicitly failed; no indefinite stuck runs.

The case timeline is derived deterministically from normalized observations, ordered by event time and stable tie-breaker. Unknown time and clock skew are separate diagnostics. The agent may annotate but cannot change observations.

## 6. Logical API contract (proposal)

| Method | Resource | Semantics |
|---|---|---|
| POST | /v1/incidents | create; 201; idempotency key |
| GET | /v1/incidents/{incident_id} | scoped details; 200 |
| GET | /v1/incidents | cursor-paginated list |
| POST | /v1/incidents/{incident_id}/artifacts | import validated artifact; 202 or 201 |
| GET | /v1/incidents/{incident_id}/artifacts/{artifact_id} | status/metadata; authorized content via bounded reader |
| POST | /v1/incidents/{incident_id}/investigations | start; 202; scoped idempotency |
| GET | /v1/incidents/{incident_id}/investigations/{run_id} | state, progress, outcome |
| GET | /v1/incidents/{incident_id}/investigations/{run_id}/events | cursor-based event replay; SSE optional |
| POST | /v1/incidents/{incident_id}/investigations/{run_id}/cancel | idempotent request to cancel |
| POST | /v1/incidents/{incident_id}/investigations/{run_id}/input | authorized response to pending clarification |
| GET | /v1/incidents/{incident_id}/investigations/{run_id}/report | immutable report or 404 if not ready |
| GET | /v1/incidents/{incident_id}/evidence/{evidence_id} | source excerpt and provenance |
| POST | /v1/incidents/{incident_id}/transitions | explicit human state transition with expected revision |

Errors: 400 invalid syntax; 401 unauthenticated; 403 forbidden when appropriate (404 for foreign/nonvisible resources to avoid disclosure); 409 state/revision conflict; 413 size limit; 422 schema/semantic error; 429 quotas; 503 dependency unavailable. Error payload contains stable code, safe message, request_id and retryability. Never expose raw stack traces or secret values. Long investigation MUST NOT block an HTTP request for its full lifetime. REST contracts are proposals to be validated against canonical CDK/API Gateway; existing /v1/query remains independent during migration.

## Execution amendments (revision 2)

The [execution architecture](EXECUTION_ARCHITECTURE.md) defines atomic admission, dispatch intents, leased claims, fencing, durable per-step attempt reservations, event sequence and progress reads. `queued -> inconclusive` is permitted on queue deadline expiry (`queue_timeout`); queued cancellation remains permitted. Add `queue_deadline_at`, `remaining_active_budget`, `lease_owner`, `lease_expires_at`, `fence`, `revision`, and logical/physical cancellation status to run execution metadata as applicable. These are server-owned. A terminal run cannot accept late evidence regardless of provider compute status. The API start operation returns 202 only once the durable run and dispatch intent are committed; identical idempotent retries return the original run. Overload returns 429 (tenant quota) or 503 (global capacity). Progress reads are paginated and authorized: `GET /v1/incidents/{incident_id}/investigations/{run_id}/events?after_seq=...&limit=...`. No transport connection owns investigation lifetime.
