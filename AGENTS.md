# RAG Ops Guard

- Deliver working product capabilities before adding infrastructure or abstractions.
- Keep one task execution loop, one composition root, one configuration loader and one CLI.
- Local and cloud model profiles are independently configured. Never probe, start, or fall back to the inactive model; generation credentials and knowledge credentials remain separate.
- Knowledge is optional; never require a vector store or model auxiliary services to run a basic task.
- Keep tools explicit, bounded and deterministic at the execution boundary. Never grant arbitrary command execution or treat model text as proof of an action.
- Do not reintroduce multi-tenancy, a distributed configuration control plane, a second reflection/final-answer model pass or parallel UI stacks without an approved concrete product need.
- Preserve evidence-admission, input-validation and security regressions.
- Run `make check` before handoff. Distinguish simulated HTTP/model tests from physical runtime validation.
- This cleanup does not implement SRE automation. Next changes must demonstrate an authorized, bounded SRE use case end to end.
