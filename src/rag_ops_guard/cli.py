"""The only user-facing entry point for the lean base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_ops_guard.agent.core import TaskStatus
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings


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


def _inspect(diagnose: bool, *, metrics: bool = False) -> int:
    from rag_ops_guard.sre.inspection import SRESettings, inspect_deployment

    scope = SRESettings.from_env()
    observation = inspect_deployment(scope)
    result: dict[str, object] = {
        "observation": observation.model_dump(mode="json"),
        "diagnosis": None,
    }
    abnormal = observation.assessment == "not_ready"
    unknown = observation.assessment == "unknown"
    if metrics:
        from rag_ops_guard.sre.telemetry import (
            PrometheusSettings,
            collect_telemetry,
            unavailable_telemetry,
        )

        try:
            telemetry = collect_telemetry(scope, PrometheusSettings.from_env())
        except (ValueError, OSError):
            telemetry = unavailable_telemetry()
        result["telemetry"] = telemetry.model_dump(mode="json")
        abnormal = abnormal or telemetry.assessment == "anomaly_detected"
        unknown = unknown or telemetry.assessment == "unknown"
        result["assessment"] = (
            "anomaly_detected" if abnormal else "unknown" if unknown else "within_thresholds"
        )

    if diagnose and abnormal:
        # Explicit opt-in: send aggregate observations, never raw cluster data or credentials.
        evidence = observation.model_dump(
            include={
                "desired",
                "replicas",
                "available",
                "updated",
                "generation",
                "observed_generation",
                "assessment",
                "reason",
            },
            mode="json",
        )
        if metrics:
            evidence["telemetry"] = result["telemetry"]
        try:
            diagnosis = build_agent(Settings.from_env()).run(
                "Explain the Kubernetes Deployment replica/rollout and telemetry observations "
                "using only the following aggregate evidence. Identify missing evidence and "
                "safe next checks. Metrics and replica counts do not prove root cause. "
                "Do not claim any change was executed. " + json.dumps(evidence)
            )
            result["diagnosis"] = {
                "status": diagnosis.status.value,
                "answer": diagnosis.answer,
                "reason": diagnosis.reason,
            }
        except (ValueError, OSError, ImportError):
            result["diagnosis"] = {
                "status": "failed",
                "answer": "",
                "reason": "model_configuration_unavailable",
            }
    print(json.dumps(result, ensure_ascii=False))
    if abnormal:
        return 1
    return 2 if unknown else 0


if __name__ == "__main__":
    raise SystemExit(main())
