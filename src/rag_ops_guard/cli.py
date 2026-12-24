"""The only user-facing entry point for the lean base."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from rag_ops_guard.agent.core import TaskStatus
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings

if TYPE_CHECKING:
    from rag_ops_guard.sre.observation import Snapshot


def main() -> int:
    parser = argparse.ArgumentParser(prog="rag-ops")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute one task")
    run.add_argument("goal", nargs="?")
    run.add_argument("--json", action="store_true", dest="as_json")
    run.add_argument(
        "--knowledge", action="store_true", help="enable document retrieval for this task"
    )
    ingest = commands.add_parser("ingest", help="ingest one Markdown/text document")
    ingest.add_argument("path", type=Path)
    sre = commands.add_parser("sre", help="read-only SRE operations")
    sre_commands = sre.add_subparsers(dest="sre_command", required=True)
    inspect = sre_commands.add_parser("inspect", help="inspect one configured Deployment")
    inspect.add_argument(
        "--metrics", action="store_true", help="include scoped Prometheus telemetry"
    )
    inspect.add_argument(
        "--diagnose",
        action="store_true",
        help="send aggregate abnormal observations to the selected LLM",
    )
    watch = sre_commands.add_parser("watch", help="monitor one authorized Deployment")
    watch.add_argument("--metrics", action="store_true", help="include scoped Prometheus telemetry")
    watch.add_argument(
        "--diagnose", action="store_true", help="diagnose once per confirmed incident"
    )
    watch.add_argument("--interval", type=int, default=120, help="seconds between completed polls")
    watch.add_argument("--confirm", type=int, default=3, help="consecutive abnormal observations")
    watch.add_argument(
        "--recover", type=int, default=2, help="consecutive complete normal observations"
    )
    watch.add_argument(
        "--cycles", type=int, help="stop after this many polls; otherwise until interrupted"
    )
    args = parser.parse_args()

    try:
        if args.command == "ingest":
            if args.path.suffix.lower() not in {".md", ".txt"} or not args.path.is_file():
                parser.error("ingest requires an existing Markdown or text file")
            from rag_ops_guard.knowledge.app import ingest_document
            from rag_ops_guard.knowledge.config import IngestionSettings

            print(
                ingest_document(
                    IngestionSettings.from_env(),
                    args.path.name,
                    args.path.read_text(encoding="utf-8"),
                )
            )
            return 0

        if args.command == "sre":
            if args.sre_command == "watch":
                return _watch(
                    args.diagnose,
                    metrics=args.metrics,
                    interval=args.interval,
                    confirm=args.confirm,
                    recover=args.recover,
                    cycles=args.cycles,
                )
            return _inspect(args.diagnose, metrics=args.metrics)

        settings = Settings.from_env()
        tools = []
        if args.knowledge:
            from rag_ops_guard.knowledge.app import build_knowledge_tools
            from rag_ops_guard.knowledge.config import RetrievalSettings

            tools = build_knowledge_tools(RetrievalSettings.from_env())
        goal = args.goal if args.goal is not None else input("Task: ")
        result = build_agent(settings, tools=tools).run(goal)
        if args.as_json:
            print(
                json.dumps(
                    {
                        "status": result.status.value,
                        "answer": result.answer,
                        "reason": result.reason,
                        # Evidence is actual tool output, never model-generated references.
                        "observations": [
                            {
                                "tool": execution.call.name,
                                "result": execution.result.model_dump(mode="json"),
                            }
                            for execution in result.observations
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        elif result.status == TaskStatus.COMPLETED:
            print(result.answer)
        else:
            print(f"{result.status.value}: {result.reason}")
        return 0 if result.status == TaskStatus.COMPLETED else 1
    except (ValueError, OSError, ImportError) as exc:
        # Do not print raw configuration or exception values (potential secrets).
        parser.exit(2, f"Cannot initialize or complete task ({type(exc).__name__}).\n")
    return 1


def _diagnose(snapshot: Snapshot, *, confirmed: list[str] | None = None) -> dict[str, object]:
    evidence = snapshot.diagnostic_evidence()
    if confirmed is not None:
        evidence["confirmed_findings"] = confirmed
    try:
        diagnosis = build_agent(Settings.from_env()).run(
            "Explain the Kubernetes Deployment replica/rollout and telemetry observations "
            "using only the following aggregate evidence. Identify missing evidence and "
            "safe next checks. Metrics and replica counts do not prove root cause. "
            "Do not claim any change was executed. " + json.dumps(evidence)
        )
        return {
            "status": diagnosis.status.value,
            "answer": diagnosis.answer,
            "reason": diagnosis.reason,
        }
    except (ValueError, OSError, ImportError):
        return {"status": "failed", "answer": "", "reason": "model_configuration_unavailable"}


def _inspect(diagnose: bool, *, metrics: bool = False) -> int:
    from rag_ops_guard.sre.inspection import SRESettings
    from rag_ops_guard.sre.observation import configured_prometheus, observe

    snapshot = observe(
        SRESettings.from_env(),
        metrics=metrics,
        prometheus=configured_prometheus() if metrics else None,
    )
    result = snapshot.report()
    if diagnose and snapshot.assessment == "anomaly_detected":
        result["diagnosis"] = _diagnose(snapshot)
    print(json.dumps(result, ensure_ascii=False))
    return {"anomaly_detected": 1, "unknown": 2, "within_thresholds": 0}[snapshot.assessment]


def _watch(
    diagnose: bool,
    *,
    metrics: bool,
    interval: int,
    confirm: int,
    recover: int,
    cycles: int | None,
) -> int:
    from rag_ops_guard.sre.inspection import SRESettings
    from rag_ops_guard.sre.monitor import Monitor, WatchSettings
    from rag_ops_guard.sre.observation import configured_prometheus, observe

    settings = WatchSettings(
        interval_seconds=interval,
        confirm_cycles=confirm,
        recover_cycles=recover,
        cycles=cycles,
    )
    scope = SRESettings.from_env()
    prometheus = configured_prometheus() if metrics else None
    # One recording-rule sample must never count twice towards a sustained finding.
    if prometheus is not None and interval <= prometheus.sre_prometheus_freshness_seconds:
        raise ValueError("watch interval must exceed Prometheus recording-rule freshness")
    monitor = Monitor(settings)
    cycle = 0
    try:
        while settings.cycles is None or cycle < settings.cycles:
            cycle += 1
            snapshot = observe(scope, metrics=metrics, prometheus=prometheus)
            event = monitor.update(snapshot)
            result = snapshot.report()
            result["cycle"] = cycle
            result["monitor"] = event
            result["assessment"] = (
                "anomaly_detected"
                if snapshot.assessment == "anomaly_detected"
                else "within_thresholds"
                if snapshot.complete_and_normal
                else "unknown"
            )
            if diagnose and event["transition"] == "opened":
                result["diagnosis"] = _diagnose(
                    snapshot,
                    confirmed=event["confirmed_findings"],
                )
            print(json.dumps(result, ensure_ascii=False), flush=True)
            if settings.cycles is None or cycle < settings.cycles:
                time.sleep(settings.interval_seconds)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
