from __future__ import annotations

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread


class ModelHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        size = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(size))
        assert self.path == "/v1/chat/completions"
        assert "tools" not in body
        assert body["messages"][-1]["content"] == "check health"
        response = json.dumps(
            {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "No metrics available."}}
                ]
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def test_cli_executes_task_without_knowledge() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), ModelHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_OPS_")}
        env["RAG_OPS_LOCAL_LLM_BASE_URL"] = f"http://127.0.0.1:{server.server_port}/v1"
        env["RAG_OPS_KNOWLEDGE_ENABLED"] = "true"
        env["RAG_OPS_EMBEDDING_DIMENSION"] = "invalid"
        env["RAG_OPS_RERANKER_BASE_URL"] = "invalid"
        result = subprocess.run(
            [sys.executable, "-m", "rag_ops_guard.cli", "run", "--json", "check health"],
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        assert json.loads(result.stdout) == {
            "status": "completed",
            "answer": "No metrics available.",
            "reason": None,
            "observations": [],
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_importing_app_does_not_load_knowledge_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import rag_ops_guard.app; "
            "assert 'boto3' not in sys.modules and 'yaml' not in sys.modules; "
            "assert 'rag_ops_guard.knowledge.app' not in sys.modules",
        ],
        timeout=10,
        check=True,
    )
