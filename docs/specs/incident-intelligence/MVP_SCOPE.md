# ROG-MVP — Delivery scope and migration strategy

**Status:** Proposed | Product milestone: v0.1.0-beta.1 (candidate)

## 1. Product slice

An engineer imports evidence of a bounded incident, starts an investigation, sees progress and reads a cited, auditable report. First release uses local synthetic/reproducible telemetry and user-provided exports; requires no external observability provider, account AWS or hosted LLM API. It is not a live monitoring system. Product-ready means a third party can complete this path from a clean installation without developer assistance.

| Must | Should after core passes | Out of scope |
|---|---|---|
| Case lifecycle, source import, scoped artifacts, timeline | Convenient import CLI/drag and drop | Continuous monitoring and alert ingestion webhooks |
| Bounded single investigator, evidence links, safe recommendations | Additional UI filters, historical case search | Multi-agent teams, auto-remediation, arbitrary tool plugins |
| Persist runs, reports, cancellation, repeat investigation | Optional PocketTrace adapter | Mandatory cross-project dependencies |
| Existing Markdown/TXT knowledge ingestion and retrieval | Additional real read-only connectors after beta | PDF/OCR, external ticket automation |
| Local model and documented runtime profile | CPU-only compatibility profile if hardware allows | Cloud SaaS, billing, Kubernetes |
| Scenario suite, release gates, one documented launch path | Comparison view between runs | Custom full frontend rewrite |

Support at least one documented hardware profile; make the specific tested CPU/iGPU/model details visible. Do not advertise generic CPU/GPU support until tested. The MVP MUST have one client path that uses the same authenticated application service as other transports; choose the thinnest viable UI, reusing Chainlit where appropriate. Avoid direct UI calls bypassing authorization; if case management requires a separate minimal page, it remains a thin client. The current chat UI is not the source of truth.

## 2. Reuse map and technical decision gates

Reference inspected earlier: `develop` at `9449fadfd0751e6c18b38604c1667bc7b5e759ec`. Revalidate at implementation time. Do not infer current production capabilities from documentation alone.

| Existing component | Decision |
|---|---|
| `ports/interfaces.py`, adapters for model/embedding/reranking/S3/Vectors | Reuse through contracts; introduce only missing ports |
| `retrieval/hybrid.py`, `resolver.py`, `citations.py` | Reuse for knowledge retrieval; add case scope, version snapshot and separate semantic support checks |
| `ingestion/service.py` | Harden publication by generation and concurrency before updates; add separate incident artifact parsers |
| `agent/conversation.py` | Keep generic conversation optional; extract shared model/tool infrastructure as needed, do not reuse volatile thread memory as run persistence |
| `app.py`, `container.py` | Preserve composition root and tenant-scoped dependencies; do not mix case state with config cache |
| `tenancy/*`, `configstore/*`, CDK, Floci | Reuse where stable; no expansion of control-plane scope unless required; real AWS isolation separately verified |
| `evaluation/`, `tests/`, workflows | Preserve existing regressions; add investigation datasets/gates, keep RAGAS for knowledge subsystem |
| Chainlit/Gradio scripts | Select one primary path, no duplicate investigative pipelines |

Do not merge unfinished Phase 6.2/7 work merely to begin this product. Compare stable baseline and develop via real runtime acceptance; select a base using evidence. Do not rewrite the frozen beta recovery point. Current package/version/model documentation must be reconciled with selected implementation. Migration MUST be incremental, with no broad cleanup disguised as a feature.

## 3. Logical architecture

```text
Client / CLI
    -> Authenticated application API
         -> Incident service + durable case/run repository
         -> Artifact import + normalization -> existing object storage
         -> Investigation orchestrator -> bounded worker
             -> Read-only tool registry -> case artifacts
             -> Knowledge adapter -> existing hybrid RAG
             -> Model adapter -> configured local inference
             -> Evidence admission + report validator
         -> Event log + report exporter
```

Logical boundaries do not imply microservices. Use the existing Python application with a separate persistent worker execution role and one asyncio event loop per worker. The authenticated API commits durable run/dispatch intent and returns without waiting for investigation. Prefer SQS + DynamoDB after semantic verification; a durable database polling adapter is the fallback if the selected emulator cannot satisfy the contract. See [EXECUTION_ARCHITECTURE](EXECUTION_ARCHITECTURE.md) for normative concurrency, dispatch, resource and failure contracts. Worker state must survive restarts.

## 4. Vertical delivery units (dependency order)

| ID | Deliverable | Completion gate |
|---|---|---|
| II-0 | Approve product/domain/contracts; baseline decision | All seven specs reviewed; exact commit, runtime, non-regression evidence, execution ADR and dispatch/storage semantic spike recorded |
| II-1 | Case CRUD, authorization, durable state, imported artifacts, bounded worker skeleton and dispatch | Two cases and identities proven isolated; restart preserves metadata; bounded imports and durable fake job execution |
| II-2 | Normalized observations, timeline, evidence reader and tools | Deterministic known fixture works without LLM; malformed/timezone/missing data tests |
| II-3 | Knowledge integration | Scoped evidence with exact active version; failure-safe index updates; no leakage |
| II-4 | Single asynchronous investigation orchestration | Fake model and tools prove plan/collect/assess/stop, cancellation, retries, fairness, resource limits and fences |
| II-5 | Real local model and reproducible lab cases | Baseline cases and execution gates pass on named hardware; benchmark serial vs bounded async; no fake traces, results or judge labels |
| II-6 | User flow + release | UI/CLI imports and investigates; report export, clean install, security/quality gates and public version |

One change should prove one slice. Every unit includes tests, migration/backward compatibility notes and operator docs. Do not begin UI customization before II-2 proves deterministic evidence. Do not use model tuning to compensate for missing scope or incorrect parsing. An experiment may be abandoned without changing canonical runtime. Do not tag a release if any blocking criterion fails.

## 5. Reproducible incident lab

Use a small deterministic synthetic corpus plus at least one locally generated real integration failure (e.g. test service A calling B with injected timeout). Store a replayable artifact bundle and manifest per case. The investigator gets only symptoms and raw inputs, not fault configuration or expected answer. Ground truth lives in evaluator-only fixtures excluded from the knowledge index and agent context. Example cases: connection pool exhaustion, downstream timeout, authentication failure, version regression, duplicated processing, and two plausible causes without sufficient evidence. Explicitly mark generated vs captured evidence. No claim of customer incidents or production reliability from these fixtures.

## 6. Release packaging

Publish selected verified implementation on `main`, tagged version, dependency/model locks, launch/stop/reset commands, supported profile, seed/replay sample, limitations, threat model and evaluation report tied to commit. `make` command names are candidates; keep documented existing commands working where sensible. Require a real clean-clone installation and walkthrough. No deployment to public infrastructure and no repository changes are authorized by these specs alone.
