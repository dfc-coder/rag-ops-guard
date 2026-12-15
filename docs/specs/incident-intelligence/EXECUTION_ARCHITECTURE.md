# ROG-EXECUTION — Asynchronous execution architecture

**Status:** Proposed normative specification | Revision 2 | Python 3.13 | 2026-12-15

Applies to Incident Intelligence, not a general-purpose agent runtime. MUST requirements block release. Defaults are initial engineering budgets, not measured throughput or supported hardware claims. Preserve PRODUCT, DOMAIN, EVIDENCE_CONTRACT and INVESTIGATION_PROTOCOL as the functional authorities. This document resolves the execution/transport choice left open in MVP_SCOPE; no change to read-only tools or human authority.

## 1. Architecture decision and rationale

Use one canonical async investigation core in the existing Python package. Separate the short-lived authenticated request/control path from a durable investigation worker. A worker is an execution role of the same codebase, not another cognitive agent or an independently designed microservice. Do not execute an entire investigation inside an HTTP request or a detached Lambda task. Client disconnection never owns run lifetime.

Use standard CPython 3.13 (GIL-enabled assumption), `asyncio`, structured concurrency, `httpx.AsyncClient`, and bounded executors for synchronous adapters. Existing boto3, Pydantic, CDK and model endpoints remain; no rewrite into Rust, Celery, Ray, Kafka, Kubernetes or free-threaded Python. Do not require an event bus for internal function calls. Use durable events for changes that must survive process failure; do not event-source the entire domain or introduce a second state authority.

Deployment target for MVP: one self-hosted worker process/container, alongside existing local Floci and model runtimes, plus the authenticated API and a thin UI. Reuse current Lambda-compatible handlers for short control requests if their contracts remain suitable. A persistent worker owns one event loop and a small number of concurrent investigation coroutines. Multiple replicas/cloud execution are future deployment profiles, not preconditions for MVP. For AWS, a container worker is the preferred later profile; no reliance on background tasks after a Lambda handler returns. A sync Lambda handler is an adapter boundary, not the worker runtime.

Preferred durable dispatch: SQS-compatible queue + DynamoDB case/run repository and transactional dispatch intent (outbox); S3 for large artifacts. Use canonical CDK and existing infrastructure if the selected local Floci version proves the required semantics. II-0 MUST test SQS receive/visibility/delete/duplicate delivery, DynamoDB conditional updates/transactions and failure recovery; do not claim parity based on documentation. If the queue emulator fails, select a durable polling adapter over the existing database (conditional claims, bounded polling, due-work index) through an explicit ADR and run the same crash/duplicate contract. Do not ship both dispatch adapters or add a second database merely to bypass emulator limitations. In-memory queue alone is not durable.

```text
UI / CLI / API clients
        |
        v
Authenticated API (short request; 202 + run ID)
        |
        v
DynamoDB: case / run / event / dispatch intent (atomic)
        |                               ^
        v                               | checkpoints / fencing
Dispatch relay + reconciliation          |
        |                               |
SQS (preferred; bounded intake)          |
        |                               |
        v                               |
Persistent Python worker (one asyncio loop)
   Scheduler -> Investigation task (one state writer per run)
                  |             |             |
           Async HTTP      bounded I/O    bounded CPU
           model/tools     thread pool    process pool*
                  |             |             |
           llama.cpp/OVMS   boto3/S3      parsing/indexing*
                  |
           capacity limiter (per physical inference resource)
        * only if profiling proves necessary

Run state/events -> API polling -> UI
```

## 2. Execution ownership and module boundaries

Suggested paths, adjust to existing package conventions rather than create duplicate ports:

| Component | Owns | Does not own |
|---|---|---|
| `incidents/service.py` | Authorization, start/cancel/resume, transitions | Inference or long-running I/O |
| `investigation/orchestrator.py` | Async run lifecycle, plan/collect/assess/stop, sequential commits | Thread management, UI, policy grants |
| `execution/scheduler.py` | Bounded intake, fair dispatch, active run slots, supervision | Hypothesis generation |
| `execution/capacity.py` | Resource reservations, deadlines, rate/concurrency limits | Durable domain state |
| `execution/adapters.py` | Async provider ports and bounded sync bridges | Policy bypass, independent state writes |
| `execution/worker.py` | Process lifespan, task groups, shutdown, heartbeat, recovery | Domain decisions |
| `execution/dispatch.py` | Durable queue/claim contract, outbox relay, reconciliation | Source of truth of run status |
| `execution/events.py` | Committed progress event projection and cursor reads | Raw prompts or speculative model conclusions |

Reuse existing repository/tenant/model/knowledge abstractions; names above are suggestions, not a mandated folder proliferation. Typed async contracts: `ModelPort.generate(request, context)`, `ToolPort.execute(args, context)`, `RunRepository.claim/checkpoint/finish/cancel`, `DispatchPort.receive/ack/renew`, `EvidencePort.read`. `ExecutionContext` is immutable and includes authenticated tenant/principal, incident/run ID, input snapshot, fence, absolute deadline and authorized scope. The orchestrator is the only consumer allowed to admit tool results and commit investigation state. Provider tasks return typed results, not side effects on state.

No synchronous provider call, `time.sleep`, `.result()` wait, heavy parsing or unbounded serialization on worker event loop. Never hold a threading lock across `await`. Never call `asyncio.run()` inside a running event loop or per tool invocation. Initialize clients and executors at process start, close once on shutdown, and do not share loop-bound clients across loops. Dependency cache single-flight for identical tenant/config generations, bounded by entry count and memory; never cache authorization decisions beyond their validity or hold run history in dependency container. Worker rechecks case authorization and revocation at claim and before material provider reads/commits; a queued message is not a grant.

## 3. Concurrency topology

| Work | Execution strategy | Initial policy |
|---|---|---|
| API/control operations | Short request handlers | No long investigation in request |
| Orchestration / timers / waiting | `asyncio` tasks on worker loop | One state writer per run |
| Independent tool reads | `asyncio.TaskGroup`, bounded fan-out | Max 4 per run |
| HTTP model / embedding / reranker | Shared async clients + resource permits | Capacity matched to measured provider slots |
| Existing boto3 and other blocking I/O | Explicit bounded `ThreadPoolExecutor` adapter | Separate data/control capacity |
| Small pure-Python validation | Direct, only while cheap | Measure event loop lag |
| Large CPU-bound parsing/BM25 build | Chunked or process pool if measured | At most 1 CPU worker initially when enabled |
| Model inference | Existing persistent llama.cpp / OpenVINO processes | No Python process per request, no model per tenant |
| Report/large artifact work | Bounded streaming to object store | No full corpus in event loop or event payload |

Parallelize only independent checks. A step whose arguments require another result MUST wait for the dependency. Use batches of at most configured fan-out, not `create_task` per item in arbitrary-sized collections. Expected tool errors become typed outcomes (`timeout`, `unavailable`, `partial`, `empty`, `denied`, `invalid`); unexpected invariant violations abort the task group and fail the run safely. Do not swallow `CancelledError`. Avoid detached tasks; supervisor owns their lifecycle. Reserve budgets before scheduling (including retries) so concurrent tasks cannot exceed a run's remaining allowance. Results admitted in deterministic plan order using stable step IDs; completion order may differ and is separately recorded. A failed optional tool must not destroy successful independent results; collect expected errors per child, propagate invariant errors.

A single case can have one active/queued/waiting run (DOMAIN). Different cases can execute concurrently; no requirement to parallelize hypotheses by separate agents. A task group is scoped to a run/batch, not shared across tenants. No global lock while waiting for external I/O. Shared resources have narrow locks only for reservation/accounting. Model calls are sequential within each run; other runs may progress while waiting for a model permit. No arbitrary nested executor submissions.

## 4. Backpressure and resource budgets

Initial local profile, tune using II-5 measured hardware and preserve admin upper bounds. Worker-wide limits apply per process; aggregate inference limits apply per physical endpoint/device, not per tenant or per replica. First profile is one worker; additional replicas require explicit shared capacity admission or statically partitioned budgets whose sum fits provider capacity.

| Limit | Initial value |
|---|---:|
| Active investigations per worker | 2 |
| Active investigations per tenant | 1 |
| Persisted queued + waiting backlog per tenant | 16 |
| Persisted queued + waiting backlog globally | 64 |
| In-memory ready queue | 8 identifiers only |
| Concurrent tool reads per run | 4 |
| Global concurrent tool reads | 8 |
| LLM generation requests per endpoint | 1 |
| Embedding and reranking requests | 1 each; shared iGPU combined max 1 initially |
| Blocking data executor threads | 4 |
| Blocking control executor threads | 2 (reserved for lease/cancel/progress) |
| Pending submissions to each executor | At most its configured active capacity; no hidden unbounded queue |
| Optional CPU process workers | 0 default; 1 if justified |
| HTTP connections per data endpoint pool | 8 total / 4 keepalive, tune per endpoint |
| Progress buffer per subscriber, if added | 32 events |
| Max active run budget | Existing 300s; cleanup grace 10s |
| Max queue wait | 600s initial; expire to inconclusive with queue_timeout |
| Max clarification wait | Existing 24h; no worker/permit held |

Global/tenant admission counters must be atomic with run creation and updated on transitions/reconciliation; never infer exact durable backlog from approximate SQS metrics. Reject excess tenant submissions with 429 + retry guidance; global capacity unavailable with 503; return existing run for same idempotency key even under overload. Do not return 202 until run and dispatch intent committed. Use round-robin scheduling among tenants in ready buffer, bounded prefetch, no single tenant monopolizing active slots. Queue delivery fairness is best effort; measure waiting distribution, do not promise global fairness across distributed workers. A worker must not prefetch an unbounded number of invisible messages; poll only with capacity, release/reconcile if ineligible. Queue and capacity wait time are visible separately from inference time and bounded by deadlines. No spin loops. Bound response sizes, import sizes and cardinality as specified by EVIDENCE_CONTRACT.

Per-provider permit acquisition must precede dispatch; hold until actual operation completion or verified abort. Do not release a slot simply because an awaiting coroutine was cancelled if native work continues. Unknown provider compute status is quarantined until verified idle or controlled recovery, with health/degraded status; no endless retries. Control operations must not share all permits with slow inference or data imports. A run waiting for a model may occupy an active investigation slot but not a tool/CPU permit. Never hold one resource permit while waiting for another unless documented ordering and measurement demonstrate safety.

### Blocking adapter contract

`ThreadPoolExecutor(max_workers=N)` limits running threads, not submitted futures. Reserve a bounded semaphore before `submit`, tie permit release to the underlying `concurrent.futures.Future` completion via `loop.call_soon_threadsafe`, not the cancelled async waiter. Use `asyncio.wrap_future`, explicit timeouts and provider-specific connect/read/retry bounds. Retain and observe orphan futures until completion; their output cannot write run state. Pass immutable explicit context to the worker function; use a fresh `copy_context()` per submission only if required. Do not capture mutable agent state. Do not call executor `.shutdown(wait=True)` on the event loop while work is in flight. Shutdown waits a bounded grace; if a native call cannot be stopped, supervisor terminates/restarts the isolated worker process only after durable fence revocation/checkpoint and reports degraded health. `ProcessPoolExecutor` cancellation has similar running-work limitations; Python 3.13 does not provide newer per-pool terminate APIs. Avoid assuming killing one shared worker safely cancels only one case. Prefer bounded, cooperative chunks or supervised subprocess for a proven hard-cancellation need.

## 5. Durable execution, queue delivery and crash recovery

Case/run repository remains authoritative. Atomic transaction at start: verify actor/scope, check case revision and active-run invariant, create queued run + event + dispatch intent with idempotency key. Outbox relay sends only `(run_id, tenant_id, dispatch_id)` (no secrets/evidence) and marks intent sent. Send then mark may duplicate; claim is idempotent. Reconcile undispatched/stale intents and expired leases using due-work indexes, not scans of the entire corpus. A local worker may host relay/sweeper tasks in its lifespan; restart resumes from durable state. No dependence on a browser session or best-effort in-memory scheduling.

For each delivery:
1. Read run, verify identity/revision/state and authorization; ignore terminal/duplicate deliveries only when durable state guarantees no loss.
2. Claim atomically, assign monotonically increasing fence and owner, lease expiry, checkpoint version. Initial lease 30s, heartbeat 10s, queue visibility 60s renewed while active (tune to actual queue/clock/network bounds). Use a trusted clock/skew margin; monotonic local time for elapsed deadlines, persisted UTC for cross-process expiry.
3. Restore immutable input snapshot, committed step IDs, consumed budget and remaining time. Reserve each new attempt durably before external execution; crash after reservation counts as consumed, conservative at-most-budget. External read may repeat, committed state may not duplicate. A retry receives a distinct attempt ID but stable logical step ID; CAS prevents duplicate logical commit.
4. Commit step result + event + budget checkpoint with conditional fence, run state, expected revision and valid authorization. Persist event sequence atomically; large artifacts staged first with immutable pointer/digest, orphaned blobs GC'd later. Every checkpoint is resumable; do not store full payloads in DynamoDB item/event.
5. Finish via one conditional transaction recording terminal state and report pointer (immutable report staged first), event and release counters. Ack/delete queue delivery only after durable terminal or waiting checkpoint that guarantees future dispatch or expiry. Waiting for clarification releases capacity and ack; resumption creates new dispatch intent on same nonterminal run. A stale duplicate never reopens terminal run.

If lease renewal fails, stop scheduling, cancel child tasks and do not commit with uncertain ownership. Conditional writes reject stale fence even if provider completes later. Worker crash: expiry/reconciler creates recoverable dispatch for remaining budget or terminal failure with reason; do not reset budgets/deadlines. A dead-lettered delivery must surface as a failed/recoverable run in state, not disappear. No reliance on exactly-once SQS delivery; duplicates are expected. Queue TTL/retention and DLQ policy must be documented and tested. If a polling adapter is selected, retain the same lease/fencing and durable intent invariants without introducing SQS-specific business logic.

## 6. Deadlines, cancellation, shutdown

Run active budget is cumulative across attempts/restarts; initial wall-clock active segment deadline derived from remaining budget; queue wait and clarification separate. Persist a segment expiry before execution; recovery conservatively charges elapsed segment up to its reservation. `loop.time()`/`asyncio.timeout_at()` for process-local deadlines; provider timeouts (connect/read/write/pool) must be <= remaining operation budget and encompass retries. Polling SDK reads and noninterruptible executor operations must have explicit bounded network timeouts. Retry transient idempotent reads at most once per original call within budget; jitter backoff without holding scarce compute permit, no retries on authorization failures. No hidden SDK automatic retry multiplication; configure/count SDK attempts, fail closed if unable to account.

Cancellation API is idempotent. Authorize, commit cancellation intent/revoke fence or transition to cancelling atomically, emit committed event; wake worker via local signal and periodic durable check (<=1s target on ready profile). Stop new work; cancel task groups; close async responses/request streams. Check fences immediately before every persistence, including terminal report. A provider may keep computing after socket close: record `cancel_requested`, `transport_aborted`, `provider_stop_confirmed` or `provider_stop_unknown`; never conflate. Track outstanding physical work independently of logical run; if it remains after 10s grace, logical run can be terminal cancelled only with physical cleanup/degraded status explicitly exposed, no more writes, and permits held/quarantined. Partial evidence already committed stays auditable; no late result or success report. No user-triggered kill of shared model serving other cases. Use verified provider cancellation support of pinned runtime or isolate/restart only through operator policy when necessary.

Shutdown: stop intake, mark draining, allow bounded current work or checkpoint and cancel according to operator policy; release lease or let expire with fence revoked, close clients, drain tracked futures boundedly, terminate isolated process if needed. SIGTERM/restart tests MUST show no lost terminal report or double publication. Client disconnect merely closes observation stream, not investigation. No background thread/task after a Lambda response expected to execute reliably.

## 7. Inference and retrieval efficiency

Keep llama.cpp generation and OpenVINO embeddings/reranker as independent persistent provider roles. Measure actual device contention (CPU threads and iGPU sharing, RAM/KV/cache footprint). One generation slot initially, then compare 1/2/4 slots with pinned model/runtime, context per slot, KV memory, batching, tokens/s, TTFT, tail latency and correctness. Continuous batching belongs to provider, not a Python queue inventing token batching. Do not increase concurrency just because CPU core count is high. Avoid oversubscription across Python executors, llama.cpp native threads and OpenVINO; record resource limits and available cores. No automatic model downgrade without re-evaluation. Async orchestration improves responsiveness/overlap, not single-model generation speed.

Only invoke knowledge search when a hypothesis requires documentation or a policy mandates it. Do not port unconditional `_probe_relevance()` into investigation core. Reuse retrieval by exact cache identity (tenant, authorized scope, incident input snapshot, corpus generation, query, model/config identities); no cross-tenant shared content or prompt caches. Memoize identical reads within run with bounded size, TTL and single-flight; no caching failed/partial results as absence. Reuse query embedding for same input/profile, fuse independent dense and lexical work where safe; rerank a bounded candidate union once when equivalent. Maintain BM25 index outside event loop; build once per corpus generation and publish atomically; invalidate by generation, avoid reading all chunk objects for every query. Large corpora not advertised until measured. Ingestion prepares immutable generation, verifies vector and chunk availability, CAS publishes active pointer; concurrent investigation reads pinned snapshot, old versions retained until references expire. Retrieval admission must exclude inactive/staged generation even when vector search sees it; overfetch bounded and report partial coverage if candidate limit reached. No mutation of historical reports on corpus refresh.

Model call minimization: one typed plan/assessment per needed step; avoid generating unconstrained draft then identical structured output unless tests justify fallback. Bound per-call token/context and aggregate run tokens; missing usage must be flagged, enforce conservative context/output reservations. Evidence/tool results use limits and explicit truncation; do not convert full logs to prompt. Keep step selection, timeline normalization, joins, dedup, filters, scope checks, citation validation and budgets in deterministic code.

## 8. Event-driven interface and observability

Progress is a projection of committed domain events, not transient LLM text. Event envelope: tenant/case/run IDs, monotonic per-run sequence, type, timestamp, step ID, revision, bounded sanitized payload. Types: queued, claimed, plan_ready, step_started, step_completed, step_failed, hypothesis_updated, waiting_for_input, cancellation_requested, terminal, health_degraded. Commit state/event together; use cursor pagination (`GET .../events?after_seq=&limit=`) with authorization every request. MVP uses polling with backoff (1s while active; slower idle; stop terminal) and ETag/revision where practical. SSE optional later using same durable cursor and bounded per-subscriber queue; slow consumer disconnects/resumes cursor, never blocks worker or loses durable state. Do not implement SSE inside Lambda without verified transport support. UI never calls agent directly bypassing API. No raw chain-of-thought, prompts, credentials, raw telemetry or full tool payloads in progress/metrics; report evidence accessible via scoped API.

Metrics: queue age/depth/admission rejection, active runs, wait by tenant/provider, event-loop lag, executor active/queued/orphan, connection pool wait, model TTFT/tokens/s, inference queue, stage timing, p50/p95 latency, memory/CPU/VRAM, cancellation logical/physical latency, lease loss, duplicate deliveries, retries, dropped UI subscribers, cache hit/miss and generation identity. Avoid unbounded metric labels (run ID belongs in scoped trace/log, not metric dimension). Structured logs with redaction by default. External tracing disabled by default for private deployment. No raw queries as current resilient retrieval logs do.

## 9. Delivery sequence and gates

II-0: inventory exact baseline and synchronous boundaries; ADR for execution, dispatch and persistence; prove minimal Floci semantic spike and select profile, record resource topology; no production investigator implementation yet. II-1: durable admission/outbox/leases/events/worker skeleton with fake jobs; II-2: bounded artifact processing and deterministic tools; II-3: async knowledge adapters/index-generation contract; II-4: async investigator, budget/cancellation/fairness; II-5: real runtime benchmarks and correctness evaluation; II-6: install/stop/recovery and user interface. Each change includes unit and failure tests. Preserve frozen beta and old supported regression suite; do not merge failing experimental branches automatically.

### New deterministic acceptance gates (all blocking)

| ID | Scenario / expected result |
|---|---|
| EX-01 | Four submitted cases, two active max; no busy wait; accepted queued work survives restart; quota overflows rejected. |
| EX-02 | Four independent fake I/O tools (100ms each) complete in <=250ms batch wall time on declared unloaded test runner with tolerant repeat policy; prove overlap using barriers and timestamps independent of timing. Dependent steps remain ordered. |
| EX-03 | Slow sync adapter does not block event loop or control path; executor cap holds under repeated cancellations; no orphan unbounded growth. |
| EX-04 | One case cancellation during native I/O: no subsequent dispatch/commit; late result rejected; capacity remains held until completion/verified stop. |
| EX-05 | Concurrent tool attempts + retries cannot exceed shared budget; reserved attempts survive crash. |
| EX-06 | Crash after state write before send, after send before mark, after claim, after external result before commit, after terminal commit before ack: recover or explicit failure; no duplicate logical steps/reports. |
| EX-07 | Lease expiry + second worker acquires new fence: old worker cannot publish even with successful output. |
| EX-08 | Two tenants, same corpus/config/IDs: no cross-scope cache, evidence, run access; revoke mid-run stops reads/commits. |
| EX-09 | Queue saturation/slow UI: bounded memory, 429/503 as applicable, replay events from cursor, terminal state remains authoritative. |
| EX-10 | Reindex failure/concurrent ingestion: previous active generation remains available, snapshot pinned, no staged evidence admitted. |
| EX-11 | Provider unavailable/partial/timeout: distinguish absence, finite retries, no false supported diagnosis. |
| EX-12 | Graceful stop/restart, clarification waiting and queue expiry: no leaked slots, deadlines/attempts preserved. |
| EX-13 | CPU-heavy parse/large corpus stress: no event loop starvation; bound batches; process pool only if profiling warrants. |
| EX-14 | Same config/source/model and stable step IDs: canonical admission order independent of task completion order; no hidden mutable state. |
| EX-15 | Pinned model endpoint saturated: no oversubscription across generation/embedding/reranking, no unbounded queue or retry storm. |
| EX-16 | Security: all external operations read-only, redacted logs, denied arbitrary endpoint/URI, no auth bypass from worker/queue/UI. |

### Performance protocol

First benchmark fake providers with deterministic delays/failure injection; isolate orchestration overhead. Then benchmark real pinned local hardware at 1/2/4 simultaneous submissions, generation slots 1/2/4 only if memory and provider support permit. Same scenario mix, warm/cold split, model/config/corpus IDs, dataset/seed, at least 30 observations per configuration when feasible; report sample size and p50/p95 separately for queue/service/end-to-end, not pooled with cold starts. Report throughput, per-stage timings, RSS peak, CPU/VRAM, token count, correctness and failure distribution. Compare serial baseline vs bounded async on identical workload; a speedup claim requires evidence and unchanged correctness/coverage. No performance optimization may relax existing AC gates. Reference engineering targets: first durable progress <=2s after ready runtime accepts run; control API under saturation p95 <=500ms on reference profile (excluding cold start, network upload/model wait); event loop lag p95 <=50ms under fake I/O load; no logical run exceeds active budget +10s cleanup grace, queue wait separately <=600s; no resource cap violations. These are provisional acceptance targets, confirm or revise explicitly from benchmark before release. No absolute inference p95 claim before measurement.

## 10. Research references (official, consulted 2026-12-15)

- Python 3.13 coroutines, structured concurrency, cancellation, deadlines and `to_thread`: https://docs.python.org/3.13/library/asyncio-task.html
- Python 3.13 executors, running-future cancellation and shutdown: https://docs.python.org/3.13/library/concurrent.futures.html
- Python 3.13 event loop / executor bridge: https://docs.python.org/3.13/library/asyncio-eventloop.html
- Python 3.13 bounded async queues: https://docs.python.org/3.13/library/asyncio-queue.html
- HTTPX async clients and connection pooling: https://www.python-httpx.org/async/ ; https://www.python-httpx.org/advanced/resource-limits/ ; https://www.python-httpx.org/advanced/timeouts/
- AWS Python Lambda handler and lifecycle: https://docs.aws.amazon.com/lambda/latest/dg/python-handler.html ; https://docs.aws.amazon.com/lambda/latest/dg/lambda-runtime-environment.html
- SQS visibility and retry/duplication semantics: https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html ; https://docs.aws.amazon.com/lambda/latest/dg/with-sqs.html
- DynamoDB concurrent writes/transactions: https://docs.aws.amazon.com/amazondynamodb/latest/developerguide/BestPractices_ImplementingVersionControl.html
- llama.cpp server documentation (upstream master; verify features against pinned runtime, do not assume cancellation support): https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

Repository evidence: previous inspection of develop `9449fadfd0751e6c18b38604c1667bc7b5e759ec` (`agent/conversation.py`, `scripts/chainlit_react_ui.py`, `app.py`, `container.py`, `retrieval/hybrid.py`, `retrieval/resilient.py`, `ingestion/service.py`). The recommendations above are architectural decisions, not claims that the existing runtime already implements these contracts. No benchmark or emulator spike executed in this specification task.
