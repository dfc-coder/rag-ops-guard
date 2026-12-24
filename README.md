# RAG Ops Guard

A lean, local-first, task-oriented agent core with optional operational knowledge.
The next product increment is an SRE agent; this change deliberately does not implement
Kubernetes, automated infrastructure changes or a background reconciliation loop.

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

The default CLI registers no tools. The optional knowledge mode registers only read-only
document search and listing. No shell, network administration or infrastructure mutation tools
are provided. Use one process per authorized environment; the CLI is not a multi-tenant service.

## Run locally

Requirements: Python 3.13, uv, and an OpenAI-compatible model endpoint.
Use an existing model server or run the pinned llama.cpp container with a GGUF file you already
have. No AWS resources, credentials, embeddings, reranker or vector index are needed by default.

```bash
make setup

# Option A: existing OpenAI-compatible endpoint
export RAG_OPS_LLM_BASE_URL=http://127.0.0.1:8080/v1
export RAG_OPS_LLM_MODEL=rag-ops-model

# Option B: existing local GGUF with Docker Compose
# MODEL_FILE is a filename within MODEL_DIR (an absolute host path).
export MODEL_DIR=/path/to/models
export MODEL_FILE=your-model.gguf
make up

uv run --locked rag-ops run "Describe the observed facts needed to assess service health"
uv run --locked rag-ops run --json "Explain why a service health check can fail"
make down
```

The selected model must support native tool calling to use tools. Model selection, quantization
and physical runtime tuning are outside this cleanup. Settings use explicitly exported
`RAG_OPS_*` variables; `.env.example` is documentation, not an implicit secret loader.

## Optional knowledge

The previous hybrid retrieval (dense + BM25 + RRF), document governance resolver, reranker
and ingestion are retained. Search runs once when requested. The S3/S3 Vectors adapters
can use existing AWS resources or compatible infrastructure, plus existing embedding and
reranker HTTP endpoints. Provision those resources independently; there is no embedded
cloud control plane or hidden environment bootstrap.

```bash
uv sync --locked --extra knowledge
export RAG_OPS_KNOWLEDGE_ENABLED=true
export RAG_OPS_S3_DOCUMENT_BUCKET=your-document-bucket
export RAG_OPS_S3_VECTOR_BUCKET=your-vector-bucket
export RAG_OPS_S3_VECTOR_INDEX=your-existing-index
# Optional compatible endpoint: RAG_OPS_AWS_ENDPOINT_URL
# Set standard AWS identity through the SDK provider chain.
uv run --locked --extra knowledge rag-ops ingest knowledge-base/runbooks/calypso-timeout.md
uv run --locked --extra knowledge rag-ops run --json "What does the timeout runbook say?"
```

The storage namespace defaults to `t/default/` to preserve existing chunk/manifest keys;
configure `RAG_OPS_KNOWLEDGE_SCOPE` for an existing namespace. The index name is the **actual**
index name, not a base name with an implicit suffix. A namespace is not an authorization
boundary: use the standard AWS identity and resource access policies for isolation.

Retrieved material is untrusted data. Only admitted source chunks enter a tool result.
An observation is evidence of a tool response, not proof that an LLM claim is correct.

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
