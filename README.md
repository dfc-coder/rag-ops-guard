# RAG Ops Guard

**A provider-independent SRE agent foundation with optional operational knowledge.**

RAG Ops Guard observes an authorized Kubernetes workload, correlates replica convergence with
Prometheus telemetry, confirms sustained anomalies and follows incidents through recovery.
It is designed to evolve toward autonomous SRE while keeping observations, model reasoning
and infrastructure actions separate.

**Current milestone: read-only monitoring and advisory diagnosis.** The code is an
implementation candidate, not a production-ready autonomous remediator. Scaling, traffic
changes, rollback and self-healing are not implemented.

## What works today

| Capability | Status |
|---|---|
| Generic bounded agent runtime, validated tool calling | Implemented |
| Independent local and cloud LLM profiles | Implemented |
| Hybrid document retrieval, embeddings, reranking and ingestion | Implemented, optional |
| Inspect one authorized Kubernetes Deployment | Implemented |
| Correlate request rate, HTTP 5xx, p95 latency and CPU/requested cores | Implemented |
| Foreground monitoring, sustained anomaly confirmation and in-process incidents | Implemented |
| One optional diagnostic attempt per incident opening | Implemented |
| Real Kubernetes/Prometheus and physical LLM acceptance | Pending |
| Durable incident history and restart-safe deduplication | Pending |
| Controlled scaling, traffic management and self-healing | Pending |

## Architecture

```text
                           CLI
                           │
        ┌──────────────────┴──────────────────┐
        │                                     │
   sre inspect / watch                 run [--knowledge]
        │                                     │
   Kubernetes + optional Prometheus           │
        │                                     │
   deterministic observation                  │
        │                                     │
   watch: confirmation / incident             │
        │                                     │
        └──── optional advisory diagnosis ──► Agent.run
                                              │
                                    local OR cloud LLM
                                              │
                                  explicitly registered tools
                                              │
                         optional Knowledge: retrieval + embeddings
                                  + reranker + S3/S3 Vectors

   ingest → independent document ingestion → S3 / S3 Vectors
```

The monitor does not require an LLM, embeddings, reranking, AWS or vector storage.
Local and cloud generation profiles have separate endpoints and credentials; there is no
automatic fallback. Knowledge is registered only by explicit request. Ingestion does not
initialize model generation or reranking. Retrieval does not initialize ingestion or tokenization.

The generic agent has one bounded task-execution loop. Actual tool observations are returned
separately from model-generated text. An LLM response is not proof of a root cause or of an
executed operation. No shell, network-administration or infrastructure-mutation tools are exposed.

## Quick start

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/). Docker is optional for local
model serving; monitoring and cloud generation do not require Docker.

```bash
uv sync --locked --no-dev
uv run --locked --no-dev rag-ops --help
```

### SRE: monitor without a model

Provide the settings in [`.env.example`](.env.example) for an existing, authorized test
Deployment and read-only identity. Environment variables must be explicitly exported; the
application does not automatically load a dotenv file. Configure the four Prometheus
recording rules if using metrics; see the [operations guide](docs/operations.md).

```bash
# One scoped observation:
uv run --locked --no-dev rag-ops sre inspect

# Add Prometheus readings:
uv run --locked --no-dev rag-ops sre inspect --metrics

# Repeated observation with incident confirmation:
uv run --locked --no-dev rag-ops sre watch --metrics

# Optional diagnosis once per confirmed incident:
uv run --locked --no-dev rag-ops sre watch --metrics --diagnose

# Bounded lab run:
uv run --locked --no-dev rag-ops sre watch --metrics --cycles 8
```

Watch defaults: 120-second wait between completed polls, three consecutive abnormal
observations of the same signal to open an incident, and two complete normal observations
to resolve it. Missing evidence never counts as recovery. Each cycle outputs NDJSON with
observations, signal states and incident transitions. Incident state is in memory; a
restart loses deduplication and confirmation history. No infrastructure is modified.

### Generic agent and optional RAG

Configure exactly one local or cloud generation profile using the
[operations guide](docs/operations.md#run-with-a-local-or-cloud-model).
The model must support native tool calling to use registered tools.

```bash
uv run --locked --no-dev rag-ops run "Describe service health indicators"

# Only if separate knowledge resources are configured:
uv sync --locked --no-dev --extra knowledge
uv run --locked --no-dev --extra knowledge rag-ops run --knowledge "What does the timeout runbook say?"
```

The included [operational corpus](knowledge-base/) models an example integration environment
with runbooks, APIs, policies, incidents, SLAs and postmortems. Its original purpose—reasoning
over conflicting or incomplete operational documents—remains available through the optional
knowledge mode, not the SRE critical path.

## Documentation

- [Operations and configuration](docs/operations.md): environment profiles, knowledge setup,
  Kubernetes inspection, Prometheus rules, monitoring, troubleshooting and lab acceptance.
- [Prometheus workload rule example](lab/prometheus/workload.rules.yml): review and adapt
  to your telemetry and label mapping before use.
- [Environment reference](.env.example): runtime configuration examples.
- [Project instructions](AGENTS.md): development constraints.

## Repository layout

```text
src/rag_ops_guard/
  agent/       bounded tool-calling runtime
  sre/         Kubernetes inspection, telemetry, snapshot and monitor
  knowledge/   independent retrieval and ingestion composition
  ingestion/   document processing
  retrieval/   hybrid search and evidence governance
  adapters/    model, embedding, reranker and AWS HTTP/SDK adapters
  config.py    explicit configuration
  app.py       agent composition
  cli.py       single CLI
knowledge-base/  sample operational corpus
lab/prometheus/  recording-rule example
docs/            operations guide
tests/           deterministic checks and simulated integrations
docker/          optional local llama.cpp server
```

## Validation

```bash
uv sync --locked --extra knowledge
make check
```

CI runs lint/format, strict source type checks, tests, dependency audit and a secret scan.
The current monitor, Kubernetes and Prometheus integrations have simulated test coverage;
actual model inference, S3/S3 Vectors and a physical cluster must be validated independently.
The recording-rule example still needs `promtool` and instrumentation acceptance.
No production deployment or release qualification is implied by passing CI.

## Next milestones

1. Validate the end-to-end observation, incident and recovery sequence in an authorized lab.
2. Add durable incident history and restart-safe deduplication when needed.
3. Evaluate proposed capacity changes with HPA ownership, policy bounds, operator review
   and verification in a lab.
4. Extend evidence and verification to traffic management and self-healing, preserving
   Kubernetes native reconciliation.

## Migration from the previous RAG architecture

The original README described a Lambda/Floci/LangGraph application. The current product
uses one CLI and a provider-independent runtime; the old conversational HTTP API,
local provisioning scripts, UI experiments, distributed configuration and release gates
are not active in this version. Their history is preserved in Git. The original documentation
is available in the [historical main README](https://github.com/dfc-coder/rag-ops-guard/blob/49cbfe1952b003130101665fd655ac997e610a74/README.md).
Use the current operations guide for supported commands and configuration.

Apache-2.0. See [LICENSE](LICENSE).
