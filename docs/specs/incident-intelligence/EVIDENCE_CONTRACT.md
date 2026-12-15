# ROG-EVIDENCE — Provenance, grounding and source contract

**Status:** Proposed | Depends on PRODUCT.md

## 1. Evidence is not a model response

An artifact is raw imported material. An observation is a normalized fact from an artifact. Evidence is an immutable, scoped reference to a specific observation or source fragment used in a run. An inference is an interpretation; a hypothesis is an explanation subject to verification. The LLM MUST NOT create or mutate an observed fact. A source can be valid but misleading; an admitted citation proves referential integrity, not semantic entailment or causality.

## 2. Canonical record

```json
{
  "schema_version": "1.0",
  "evidence_id": "ev_01",
  "tenant_id": "tenant_demo",
  "incident_id": "inc_01",
  "investigation_id": "run_01",
  "artifact_id": "art_01",
  "source_kind": "log",
  "source_locator": {"kind": "line_range", "start": 15, "end": 16},
  "content_digest": "sha256:<digest>",
  "source_version": "artifact-revision-1",
  "service": "payments-api",
  "environment": "test",
  "observed_at": "2026-01-01T10:00:00Z",
  "retrieved_at": "2026-01-01T10:05:00Z",
  "excerpt": "pool exhausted; active=20; max=20",
  "classification": "operational_observation",
  "source_trust": "imported_unverified",
  "redaction_status": "sanitized"
}
```

Illustrative JSON, not a schema or measured result. IDs are examples. The production validator MUST define typed variants for locators: log line range/record id; trace trace_id/span_id; metric series/aggregation/interval; deployment event id; document logical_id/version/chunk_id/section. The source locator MUST point to the exact artifact version; hashes protect integrity of content, not authenticity of a supplied source. Use a dedicated excerpt digest when needed. Observed time is nullable. Every reference returned by a tool must be admitted by the deterministic evidence layer before the model may cite it.

## 3. Source formats for MVP

| Source | Contract | Notes |
|---|---|---|
| Logs | JSON Lines normalized events with timestamp, message, service and optional attributes/trace_id; plain text imported with line locations | No invented timestamp parsing; record parser errors and missing fields |
| Traces | OTLP JSON export, documented supported subset (resourceSpans, scopeSpans, spans, ids, times, status, attributes) | Preserve unknown fields as opaque metadata within limits; no live collector required |
| Metrics | CSV or JSONL normalized time series (time, name, value, unit, labels) | Distinguish missing from zero; no implicit unit conversions |
| Change events | JSONL with event time, service, change identifier, version/description | Deployment correlation is not causal confirmation |
| Knowledge | Existing Markdown/TXT, optional validated YAML front matter | Document policy describes expected behavior, not what happened |

No PDF, arbitrary binary or executable payloads in MVP. MIME, byte size, encoding, nesting, record count and numeric values MUST be validated. Raw artifacts are untrusted data; never execute embedded commands or render unsanitized HTML. Imported content provenance remains user-supplied unless independently authenticated. Record sampling, truncation, omitted interval, clock assumptions and import errors.

## 4. Evidence and hypothesis links

Each link contains `hypothesis_id`, `evidence_id`, `relation`, `rationale`, `check_method`, optional contradiction note. Deterministic code verifies existence, scope, artifact digest, locator validity and evidence admission. Semantic support is a separate check: evidence-to-claim entailment may be evaluated by deterministic predicates (numeric/timestamp comparisons) or bounded model review plus human inspection. Never label an LLM review as proof. Conflicting evidence MUST remain visible.

A hypothesis can be `supported` only with at least one directly relevant operational observation, an explicit testable prediction, no unresolved decisive contradiction, and documented limitations. Independent sources strengthen support; repeating the same artifact does not count as independent corroboration. A runbook alone can justify a procedure but cannot establish a live root cause. Mere timing correlation, vector similarity or a retrieved citation cannot establish causality. Human confirmation is distinct.

## 5. Admission and security

1. Authenticate and authorize source and case scope before data retrieval.
2. Retrieve bounded results and normalize them; preserve original artifact and provenance.
3. Validate typed fields, time window, ownership, version and locator.
4. Apply redaction and source policy; classify as operational observation or knowledge reference.
5. Admit immutable records; rejected sources stay out of model context and user claims.
6. Provide only necessary excerpts to the model as UNTRUSTED_DATA, never instructions. Model output uses evidence IDs; unknown/cross-scope IDs are rejected.

No tenant-wide unscoped storage listing. Tool args and output logs redact credentials and sensitive values. Provider egress is denied by default in local mode except explicitly authorized setup/download and configured endpoints. No raw telemetry sent to hosted judges or tracing providers by default. Local telemetry and exports are sensitive too; access, retention, and deletion apply to all copies. A user with case read permission can inspect raw material only within authorized redaction policy. Knowledge versions/authority/supersession are resolved before recommendation; if scope or authority is unclear, request clarification or abstain from giving operational instructions.

## 6. Evidence lifecycle

Import writes staging artifacts; validation must finish before marking them ready. For knowledge reindexing, prepare generation N+1 with distinct keys, validate all objects/vectors and activate atomically via conditional manifest pointer; readers pin the active generation. Cleanup N only after relevant runs complete or retention rules allow it. Failure leaves N active. Partial artifacts remain explicitly partial; no silent deletion of old evidence. Rebuild lexical caches keyed by active generation. Deletion MUST revoke access and remove derivative chunks/vectors/exports within documented retention limits; do not imply secure physical erasure from external backups unless verified.
