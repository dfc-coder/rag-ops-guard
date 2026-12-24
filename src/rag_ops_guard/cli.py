"""The only user-facing entry point for the lean base."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_ops_guard.agent.core import TaskStatus
from rag_ops_guard.app import build_agent, build_knowledge
from rag_ops_guard.config import Settings


def main() -> int:
    parser = argparse.ArgumentParser(prog="rag-ops")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="execute one task")
    run.add_argument("goal", nargs="?")
    run.add_argument("--json", action="store_true", dest="as_json")
    ingest = commands.add_parser("ingest", help="ingest one Markdown/text document")
    ingest.add_argument("path", type=Path)
    args = parser.parse_args()

    try:
        settings = Settings.from_env()
        if args.command == "ingest":
            if args.path.suffix.lower() not in {".md", ".txt"} or not args.path.is_file():
                parser.error("ingest requires an existing Markdown or text file")
            knowledge = build_knowledge(settings)
            key = knowledge.keys.raw_key(args.path.name)
            knowledge.objects.put_text(key, args.path.read_text(encoding="utf-8"))
            print(knowledge.ingestion.ingest(key).model_dump_json())
            return 0

        goal = args.goal if args.goal is not None else input("Task: ")
        result = build_agent(settings).run(goal)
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


if __name__ == "__main__":
    raise SystemExit(main())
