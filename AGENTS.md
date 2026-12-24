# RAG Ops Guard

- Deliver working product capabilities before adding infrastructure or abstractions.
- Keep one task execution loop, one agent composition root, one configuration loader and one CLI.
- Local and cloud model profiles are independently configured. Never probe, start, or fall back to the inactive model; generation credentials and knowledge credentials remain separate.
- Knowledge is optional and explicit; ingestion, retrieval and SRE inspection have separate settings. Never require a vector store or model auxiliary services for SRE observation.
- Keep tools explicit, bounded and deterministic at the execution boundary. Never grant arbitrary command execution or treat model text as proof of an action.
- Do not reintroduce multi-tenancy, a distributed configuration control plane, a second reflection/final-answer model pass or parallel UI stacks without an approved concrete product need.
- Preserve evidence-admission, input-validation and security regressions.
- Keep README and docs/operations.md consistent with the CLI and implemented capabilities. Run `make check` before handoff. Distinguish simulated HTTP/model tests from physical runtime validation.
- The SRE capability is a scoped read-only Deployment observation and foreground monitor with optional fixed Prometheus telemetry. Confirm sustained per-signal anomalies and deduplicate diagnosis per incident; evidence gaps must not resolve incidents. Never treat missing metrics as zero or a threshold crossing as proof of root cause. Keep normal reconciliation in Kubernetes; next changes must demonstrate an authorized, bounded operational use case end to end.
