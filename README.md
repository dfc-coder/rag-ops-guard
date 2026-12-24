# RAG Ops Guard

A lean, provider-independent agent core evolving toward an autonomous SRE product.
Its SRE inspection observes one authorized Kubernetes Deployment and optionally correlates
scoped Prometheus telemetry. It can also monitor that workload continuously and deduplicate
sustained anomalies; it makes no infrastructure changes. Operational knowledge remains
a separate, explicitly requested capability.

## Core contract

```text
task → Agent.run → model → registered ToolRuntime → observation → model → AgentResult
```

The model can finish directly or call an explicitly registered tool. Tool calls are validated
before execution. Invalid calls and tool errors become observations; the same model can
correct its next call within a fixed budget. There is no separate reflection model, generic
router, second final-answer inference, conversation state or mandatory search. The result
contains actual tool observations, separately from the model's final text; it does not assert
that every statement in that text is grounded.

The default CLI registers no tools. The explicit `run --knowledge` mode registers only
read-only document search and listing. `sre inspect` uses deterministic observations instead
of document retrieval and does not require a model. No shell, network administration or infrastructure mutation tools
are provided. Use one process per authorized environment; the CLI is not a multi-tenant service.

## Run with a local or cloud model

Requirements: Python 3.13, uv, and an OpenAI-compatible model endpoint.
Select exactly one generation provider per task process. Both profiles may be configured at
the same time; the inactive endpoint and its credentials are never used. No AWS resources,
embeddings, reranker or vector index are needed by default.

### Local (default)

```bash
make setup

# Option A: existing OpenAI-compatible endpoint
export RAG_OPS_LLM_PROVIDER=local
export RAG_OPS_LOCAL_LLM_BASE_URL=http://127.0.0.1:8080/v1
export RAG_OPS_LOCAL_LLM_MODEL=rag-ops-model

# Option B: existing local GGUF with Docker Compose
# MODEL_FILE is a filename within MODEL_DIR (an absolute host path).
export MODEL_DIR=/path/to/models
export MODEL_FILE=your-model.gguf
make up

uv run --locked rag-ops run "Describe the observed facts needed to assess service health"
uv run --locked rag-ops run --json "Explain why a service health check can fail"
make down
```

### Cloud (no local service or Docker required)

```bash
make setup
export RAG_OPS_LLM_PROVIDER=cloud
export RAG_OPS_CLOUD_LLM_BASE_URL=https://api.openai.com/v1
export RAG_OPS_CLOUD_LLM_MODEL=your-compatible-model
# Inject RAG_OPS_CLOUD_LLM_API_KEY from your secret manager or shell.
uv run --locked rag-ops run --json "Describe service health indicators"
```

Cloud requires an HTTPS endpoint implementing OpenAI Chat Completions, bearer authentication
and `max_completion_tokens`; it omits the local temperature setting. Local uses `max_tokens`.
There is no automatic fallback, cross-provider routing, credential sharing or second inference
provider. An unavailable provider yields a failed task. Switching profiles does not require
restarting any other model server. Use cloud only for data approved for the selected provider:
task prompts, tools and their observations are sent to that provider. Native Bedrock and
Anthropic APIs are not implemented by this adapter.

Replace legacy `RAG_OPS_LLM_BASE_URL`, `RAG_OPS_LLM_MODEL` and `RAG_OPS_LLM_API_KEY`
with their selected `RAG_OPS_LOCAL_LLM_*` or `RAG_OPS_CLOUD_LLM_*` equivalents.

The selected model must support native tool calling to use tools. Model selection, quantization
and physical runtime tuning are outside this cleanup. Settings use explicitly exported
`RAG_OPS_*` variables; `.env.example` is documentation, not an implicit secret loader.

## Optional knowledge

The previous hybrid retrieval (dense + BM25 + RRF), document governance resolver, reranker
and ingestion are retained. Knowledge settings and composition are separate from the agent and
SRE runtime. The previous `RAG_OPS_KNOWLEDGE_ENABLED` environment switch is replaced by explicit
`run --knowledge`; it no longer implicitly registers tools. Ingestion does not initialize
generation or reranking; retrieval does not initialize ingestion or tokenization. The S3/S3 Vectors adapters
can use existing AWS resources or compatible infrastructure, plus existing embedding and
reranker HTTP endpoints. Provision those resources independently; there is no embedded
cloud control plane or hidden environment bootstrap.

```bash
uv sync --locked --extra knowledge
export RAG_OPS_S3_DOCUMENT_BUCKET=your-document-bucket
export RAG_OPS_S3_VECTOR_BUCKET=your-vector-bucket
export RAG_OPS_S3_VECTOR_INDEX=your-existing-index
# Explicit compatible endpoints; these can be remote or local independently of the LLM.
export RAG_OPS_EMBEDDING_BASE_URL=http://127.0.0.1:8081/v1
export RAG_OPS_RERANKER_BASE_URL=http://127.0.0.1:8082
# Optional service-specific API keys: RAG_OPS_EMBEDDING_API_KEY, RAG_OPS_RERANKER_API_KEY.
# Use HTTPS for remote authenticated endpoints.
# Optional compatible endpoint: RAG_OPS_AWS_ENDPOINT_URL
# Set standard AWS identity through the SDK provider chain.
uv run --locked --extra knowledge rag-ops ingest knowledge-base/runbooks/calypso-timeout.md
uv run --locked --extra knowledge rag-ops run --knowledge --json "What does the timeout runbook say?"
```

Ingestion defaults to an approximate, deterministic UTF-8 token estimate, requiring no model
server or external tokenizer; chunk targets are not hard model token limits. To retain exact
llama.cpp token counting for ingestion, explicitly configure `RAG_OPS_TOKENIZER_BASE_URL` with
a compatible endpoint. Changing generation providers never changes tokenizer selection or the
embedding model/index. Keep the same embedding model and vector dimension as your existing
index; changing those requires a separate reindexing task.

The storage namespace defaults to `t/default/` to preserve existing chunk/manifest keys;
configure `RAG_OPS_KNOWLEDGE_SCOPE` for an existing namespace. The index name is the **actual**
index name, not a base name with an implicit suffix. A namespace is not an authorization
boundary: use the standard AWS identity and resource access policies for isolation.

Retrieved material is untrusted data. Only admitted source chunks enter a tool result.
An observation is evidence of a tool response, not proof that an LLM claim is correct.

## First SRE capability: inspect a Deployment

Use an authorized test namespace and identity with only read access to the named Deployment.
Configure the Kubernetes API server HTTPS origin, Deployment name, namespace, and a file
containing an authorized short-lived service-account token:

```bash
export RAG_OPS_SRE_API_URL=https://your-authorized-api-server
export RAG_OPS_SRE_NAMESPACE=lab
export RAG_OPS_SRE_DEPLOYMENT=demo
export RAG_OPS_SRE_TOKEN_FILE=/path/to/token
# If the API server uses a private CA:
export RAG_OPS_SRE_CA_FILE=/path/to/ca.crt
uv run --locked rag-ops sre inspect
```

The command performs a single scoped GET, uses verified TLS, never follows redirects and never
sends the bearer token or raw Kubernetes resource to a model. It requires no vector store, RAG,
LLM or extra Python dependencies. It reports replica counts, controller generation and a
readiness assessment. `ready` describes control-plane replica convergence, not end-to-end
application availability. `unknown` indicates unavailable or stale observations.
`scaled_to_zero` means zero replicas were requested, not proof that all pods have terminated.
Exit codes: 0 for ready/zero requested; 1 for replica/rollout mismatch; 2 for unknown/configuration errors.

```bash
uv run --locked rag-ops sre inspect --diagnose
```

On a replica mismatch only, explicit `--diagnose` uses the existing agent runtime with the
selected LLM. It sends only the counts, generation and fixed assessment, with no resource
names, token or raw object. Approve those facts for cloud processing before selecting cloud.
If model configuration or inference fails, the deterministic observation is preserved.
Diagnosis is advisory; the mismatch is not proof of a root cause or an incident.
No mutation tools, scheduling or automatic remediation are enabled.

### Correlate Prometheus with Kubernetes

With the Kubernetes settings above and a Prometheus server containing the four workload
recording rules:

```bash
export RAG_OPS_SRE_PROMETHEUS_URL=https://your-authorized-prometheus
# Optional independent Prometheus identity and private CA:
# export RAG_OPS_SRE_PROMETHEUS_TOKEN_FILE=/path/to/prometheus-token
# export RAG_OPS_SRE_PROMETHEUS_CA_FILE=/path/to/prometheus-ca.crt
uv run --locked rag-ops sre inspect --metrics
# Optional diagnosis only on a known threshold violation or replica mismatch:
uv run --locked rag-ops sre inspect --metrics --diagnose
```

Unauthenticated loopback HTTP (for example `http://127.0.0.1:9090`) is supported for a local lab.
All other endpoints require HTTPS; redirects and ambient proxies are disabled. The Prometheus
identity must have read-only access to the authorized metrics endpoint. Prometheus label
filters are an observation scope, **not an authorization boundary**; use a scoped read identity
or an appropriately restricted endpoint.

The adapter executes exactly four fixed instant queries at one common evaluation timestamp.
Each recording rule must expose exactly one float series with `namespace` and `deployment`
labels matching the configured Kubernetes resource. The example
[`lab/prometheus/workload.rules.yml`](lab/prometheus/workload.rules.yml) maps the following signals:

| Rule | Signal | Unit | Lab limit |
|---|---|---|---|
| `rag_ops:http_requests:rate5m` | Request rate (5 min) | requests/s | minimum 1 for HTTP anomaly evaluation; no maximum by default |
| `rag_ops:http_5xx:ratio5m` | HTTP 5xx ratio (5 min) | fraction | 0.05 |
| `rag_ops:http_latency_seconds:p95_5m` | HTTP p95 (5 min) | seconds | 0.5 |
| `rag_ops:cpu_to_requests:ratio5m` | CPU cores used (5 min) / requested cores | ratio | 0.85 |

These limits are lab defaults, not production SLOs. Configure them per workload using
`RAG_OPS_SRE_MIN_REQUESTS_PER_SECOND`, `RAG_OPS_SRE_ERROR_RATIO_LIMIT`,
`RAG_OPS_SRE_P95_SECONDS_LIMIT` and `RAG_OPS_SRE_CPU_TO_REQUESTS_LIMIT`.
Set optional `RAG_OPS_SRE_REQUEST_RATE_LIMIT` to detect request rates above a workload-specific
capacity threshold even before latency/errors rise. The CPU ratio is not node CPU utilization
or a CPU limit; it may exceed 1.

The example rules assume counters and classic histograms instrumented with the listed metric
names and status label, and workload enrichment of CPU and resource-request series with matching
namespace/deployment labels. Kubernetes does not add those deployment labels automatically.
Review scrape completeness, histogram buckets, absence of duplicate samples, and CPU request
coverage before using these rules; adapt the mapping to your instrumentation. Rules are examples,
not automatically installed. Validate with `promtool check rules lab/prometheus/workload.rules.yml`
and an authorized lab Prometheus instance. The recording-rule timestamp gate defaults to 90s
(configurable with `RAG_OPS_SRE_PROMETHEUS_FRESHNESS_SECONDS`); this detects stale rule samples,
not the completeness of their underlying scrape population.

Missing, stale, ambiguous, non-finite or invalid signals remain unknown, never zero. At low
request volume HTTP error/latency thresholds are not evaluated; CPU evidence is independent.
`--metrics` preserves the Deployment observation even if Prometheus is unavailable. A known
replica mismatch or threshold violation produces exit 1; insufficient evidence without a known
anomaly produces exit 2. Otherwise exit 0 means observations within configured limits, not proof
of availability. This is one snapshot of a rolling window, not an incident, trend detector or
continuous monitor. A known anomaly can coexist with missing signals.

Explicit `--diagnose` passes only aggregate numeric observations, limits and fixed finding labels
to the selected LLM, without raw series labels, hostnames or credentials. No RAG, LLM or local
model is needed for deterministic inspection. No infrastructure changes are executed.

### Continuous monitoring

The same observation path can now run as a foreground, read-only monitor:

```bash
# One workload, no model required:
uv run --locked rag-ops sre watch --metrics

# Optional single diagnosis per confirmed incident:
uv run --locked rag-ops sre watch --metrics --diagnose

# Finite lab test:
uv run --locked rag-ops sre watch --metrics --interval 120 --confirm 3 --recover 2 --cycles 8
```

Omit `--metrics` to monitor only Deployment convergence. Use the same authorized
Kubernetes/Prometheus configuration as `inspect`. No additional credentials or permissions
are needed, and no model or document retrieval is initialized unless diagnosis is requested
and an incident is confirmed.

| Option | Default | Contract |
|---|---:|---|
| `--interval` | 120 seconds | Wait after each completed poll, 15–3600 seconds |
| `--confirm` | 3 | Consecutive abnormal observations of the **same signal**, 1–20 |
| `--recover` | 2 | Consecutive complete normal observations, 1–20 |
| `--cycles` | Unlimited | Stop after 1–100000 observations if supplied |

When Prometheus is configured, the interval must be greater than the recording-rule
freshness limit (90 seconds by default), so an unchanged recording-rule sample cannot
satisfy two successive polls under a stable clock. The underlying five-minute metric windows
can overlap; confirmation is a policy over observations, not statistical independence.

A single incident is opened for the configured workload when a signal reaches the confirmation
count. More confirmed signals update the same incident. Missing/stale evidence, low traffic,
or a different signal cannot count toward confirmation. Recovery requires the full configured
observation set to be known and normal for the recovery count; missing data cannot close an
incident. If zero replicas are requested, the monitor waits for observed zero replicas before
counting Deployment convergence as normal.

Every cycle produces one flushed NDJSON record containing the original observations, signal
states, abnormal streaks, optional diagnosis, and an incident ID and transition
(`opened`, `updated`, `resolved`, or `none`). The current observation assessment and open
incident state are intentionally separate. A confirmed incident can remain open during
unknown observations or the recovery waiting period. A new incident gets a new ID.

`--diagnose` makes at most one diagnostic attempt per incident opening, including a failed
attempt; updates and subsequent cycles do not retry it. Only aggregate observations and
fixed finding identifiers are passed to the chosen model. The poll is sequential and the
configured model timeout can delay the next observation; no queue, worker, or background
service is introduced. At most one scoped Kubernetes request plus four fixed Prometheus queries
per cycle; no overlapping polls or catch-up bursts.

Incident state is in process memory. Restarting the monitor loses confirmation and
deduplication state; any redirected NDJSON output is a record of observations, not a
persistent incident database. A finite run exits 0 after the requested cycle budget;
Ctrl-C exits 130. Operational status is in the NDJSON, not the watch process exit code.
No automatic remediation or infrastructure mutation is enabled.

### SRE delivery sequence

1. Validate Deployment inspection, Prometheus telemetry and the continuous monitor in an
   authorized Kubernetes lab, with healthy, sustained-anomaly and recovery scenarios.
2. Add durable incident history and restart-safe deduplication to the existing monitor.
3. Evaluate proposed capacity changes against HPA ownership, policy bounds and operator review
   in a lab; verify results against metrics before considering further authorization.
4. Extend the same evidence/verifications to traffic management and self-healing. Keep
   Kubernetes native controllers responsible for normal reconciliation.

The remaining steps are proposed, not implemented functionality. The RAG capability stays
available for independently requested runbook/incident context; absence or failure of that
capability must not prevent SRE observation or diagnosis.

## Validate

```bash
make test
make check
```

CI runs one deterministic check pipeline (format/lint, strict source type checking, tests and
dependency audit). HTTP adapters are exercised with simulated responses, and retrieval/ingest
tests use controlled fixtures. Physical model, AWS and cluster validation must be performed on
their actual environments before claiming release readiness.

## Scope

Retired administrative configuration, Lambda/CDK deployment, UI experiments, segmented
conversation contract and prior release gates remain available in Git history. The prior
`develop` and Phase 7 refs remain unchanged. Do not reintroduce these mechanisms without a
demonstrable product need.

Apache-2.0. See LICENSE.
