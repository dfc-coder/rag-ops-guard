# ROG-INVESTIGATION — Bounded investigation protocol

**Status:** Proposed | Depends on PRODUCT, DOMAIN, EVIDENCE_CONTRACT

## 1. Architectural rule

There MUST be one canonical investigation orchestrator. UI and HTTP transport invoke it but never decide security, evidence admission, state transitions or conclusions. Keep existing retrieval and model adapters behind their ports. The current conversational agent is not automatically the investigator: its current turn memory and structured tool loop are not a durable case workflow. Reuse components, not necessarily the conversational control flow. No requirement for another agent framework or multiple agents.

The LLM proposes typed plans, hypotheses, queries, relationships and report text. Deterministic application code owns all authority, scope, budgets, execution, validation, persistence and stop decisions. The model has no direct access to credentials, file system, shell, network or database. It cannot grant permissions or modify production.

## 2. Input and scope

Start requires an authenticated actor, incident id, description, affected service(s), environment, UTC window, artifact ids and selected knowledge generation. If required scope is missing, return a typed clarification or validation error; do not invent it. Optional observed symptoms, severity and correlation ids can constrain search. Additional services/time ranges may be suggested by the model, but the operator must explicitly expand scope; the backend reauthorizes and records the change through a new run or checkpoint.

`InvestigationBudget` is fixed at start and enforced server-side. Proposed local defaults: 6 iterations, 16 tool calls, 12 model calls, 300 seconds of active execution, 20,000 aggregate input+output tokens where measurable (otherwise enforce per-call context/output limits and call count), max 20 results per call and 64 KiB serialized tool payload. Per-provider deadline is bounded by remaining time; clamp all user overrides to administrator maximums. Clarification wait max 24h, independent of active execution budget. Initial limits are tunable acceptance candidates, not current performance claims.

## 3. Stages and ownership

| Step | Model role | Deterministic role |
|---|---|---|
| Intake | Extract candidate symptoms if unstructured | Validate identity, scope, snapshot, budget, artifacts |
| Observe | None required | Parse records; produce ordered timeline and coverage diagnostics |
| Plan | Produce at most 3 initial testable hypotheses, checks and requested tools | Validate schema, scope, tool capability, priorities and duplicate steps |
| Collect | Choose allowed bounded reads | Execute, normalize, redact and admit evidence; persist results |
| Assess | Classify hypothesis links, contradictions, missing checks | Verify every ID, reject ungrounded links, enforce support criteria |
| Iterate | Propose next highest-value check or clarify | Stop on limits, no progress or authorization requirement |
| Report | Compose typed summary from admitted records | Validate references, policy, schema, snapshot, terminal state; save report |

A hypothesis MUST be falsifiable: statement, expected observation if true, test that could contradict it. Do not generate hypotheses solely to fill a quota. Candidate checks may be independent and eventually parallelized; MVP can execute sequentially. A repeated identical tool call within a run returns cached immutable result or is marked duplicate; it must not count as new evidence. Stop on two successive iterations without novel admitted evidence or an actionable clarification.

## 4. Tool contract

```text
ToolDescriptor:
  name, version, typed_input_schema, typed_output_schema
  capability = read_only
  source_kinds, required_permission, timeout, max_results, max_bytes
ToolRequest:
  run_id, step_id, tool_name, validated_arguments
ToolResult:
  status = ok | empty | partial | denied | timeout | unavailable | invalid
  artifact_refs[], observations[], evidence_candidates[]
  coverage, truncated, error_code, elapsed_ms
```

`ExecutionContext` (authenticated tenant, principal, case scope, deadline, cancellation token, remaining budget, fence) is injected by application code, never by the LLM. Tools have no write capability to external systems. Unknown tool names and invalid arguments are rejected; every call is logged with redacted arguments and source IDs. Reads must use scope/time window and pagination limits. `empty` means a successful search with no matches in its declared coverage; timeout/unavailable/partial MUST NOT be interpreted as evidence of absence.

Initial registry:

| Tool | Input | Output |
|---|---|---|
| `search_logs` | service, time range, optional literal/error/trace filter | bounded matching records and coverage |
| `get_trace` | trace_id within case | spans and errors, completeness indicators |
| `query_metrics` | metric, allowed aggregation, time range, labels | values, units, missing intervals |
| `list_changes` | service, time range | change events and versions |
| `search_knowledge` | query, optional approved scope filters | admitted chunks, active version, policy diagnostics |
| `list_artifacts` | kind, cursor | available source inventory, gaps |

All six tools initially read imported artifacts or the existing local corpus, not live infrastructure. No arbitrary SQL, arbitrary URLs, command execution, raw query DSL or unrestricted MCP tool discovery. Add live connectors later behind identical contracts and read-only service credentials.

## 5. Execution algorithm (normative behavior, not executable code)

```text
claim run lease and validate snapshot
normalize observations and coverage
while budget remains and not cancelled:
    propose/validate next checks from current facts and hypotheses
    if blocking user input is required: checkpoint, wait, release worker
    execute authorized checks with deadlines
    admit new evidence and persist step outcomes
    update hypotheses; retain contradictions and unknowns
    if stopping criteria met: break
validate report against admitted evidence and recommendation policy
conditionally publish terminal report and state under current fence
```

The orchestrator MUST check cancellation and deadline before and after every external call and immediately before persistence. Cancelled work cannot publish a successful report or append to an active investigation under a stale fence. If provider cannot stop in-flight computation, report cancellation pending and discard late output; do not claim that GPU/model compute stopped. Worker crash must release or expire lease and permit safe recovery without duplicate publication. Retry transient read/model failures only when idempotent and within budget (initial max 1 retry per failed call). Do not retry authorization failures. Log model refusals/schema errors as distinct from insufficient evidence.

## 6. Outcomes and decision policy

- `supported_diagnosis`: at least one hypothesis meets evidence criteria and material uncertainties are stated; not a human-confirmed RCA.
- `inconclusive`: no hypothesis meets support criteria, competing explanations remain unresolved, or required source unavailable. Report missing observations and the next safe checks.
- `failed`: execution/config/dependency error prevents useful completion; report partial observations if available.
- `cancelled`: operator or authorized policy cancelled; retain partial evidence as such.

Budget exhaustion can produce a supported diagnosis only if support criteria already hold; otherwise inconclusive. Stop reason is independently recorded (`sufficient_evidence`, `budget_exhausted`, `no_progress`, `missing_data`, `cancelled`, `dependency_failure`, `clarification_expired`, `queue_timeout`). No forced choice between equally plausible causes. Root cause is a hypothesis until operator confirmation.

## 7. Report contract

Report includes: incident summary, scope/time window, affected services with observed vs suspected status, chronological observations with evidence ids, hypotheses (status, support, contradiction, missing checks), diagnosis outcome, recommended next steps, source coverage, limitations, execution/model/config identifiers, run duration, resource usage, and evidence inventory. Each factual claim references at least one admitted evidence id or is labelled unsupported and excluded from the factual section. Each action is classified `read_only_check`, `human_review`, or `runbook_action_requiring_approval`; no action execution. Runbook actions cite applicable version, prerequisites, hazards and required approval. Absent policy means no specific write action recommendation beyond escalation/verification. Markdown export generated deterministically from structured report; no model rewriting of provenance. All excerpts and export content treated as untrusted and sanitized for rendering.

## 8. Observability and quality

Record duration per step and model/provider, tool count, outcome, coverage, budget consumption, retrieval metrics and model/config identity. No raw prompts, telemetry contents or secret credentials in default logs. Trace integration opt-in and redacted. Evaluate the investigator separately from RAG retrieval, with hidden ground truth, counterfactuals, failure injections and human review. See ACCEPTANCE_CRITERIA.md.

## Execution architecture (revision 2)

[EXECUTION_ARCHITECTURE.md](EXECUTION_ARCHITECTURE.md) is normative for scheduling, structured concurrency, durable dispatch, resource reservations and cancellation. Tool checks may execute concurrently only if independent, authorized and budget-reserved. One run has one logical state writer; deterministic admission order is independent of completion order. The existing 300s active budget is cumulative across restart, excluding queue and clarification wait; queue deadline is separately bounded. A cancelled provider may continue computing; logical termination must expose physical cleanup status and reject all late commits by fence. Queue expiry produces an inconclusive run with `queue_timeout`. A waiting checkpoint releases execution capacity and is resumed only via durable dispatch.
