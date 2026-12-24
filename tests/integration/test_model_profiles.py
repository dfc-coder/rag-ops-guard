from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from rag_ops_guard.agent.core import TaskStatus
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings
from tests.fixtures.fakes import FakeObjectStore, FakeVectorStore
from tests.unit.test_agent_runtime import Lookup


@pytest.fixture
def profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(f"RAG_OPS_{field.upper()}", raising=False)
    for key, value in {
        "LOCAL_LLM_BASE_URL": "http://local.test/v1",
        "LOCAL_LLM_MODEL": "local-model",
        "LOCAL_LLM_API_KEY": "local-test-token",
        "CLOUD_LLM_BASE_URL": "https://cloud.test/v1",
        "CLOUD_LLM_MODEL": "cloud-model",
        "CLOUD_LLM_API_KEY": "cloud-test-token",
    }.items():
        monkeypatch.setenv(f"RAG_OPS_{key}", value)


def test_cloud_and_local_are_independent(monkeypatch: pytest.MonkeyPatch, profiles: None) -> None:
    calls: list[str] = []

    def post(url: str, **kwargs: object) -> httpx.Response:
        provider = httpx.URL(url).host.split(".")[0]
        assert provider in {"cloud", "local"}
        assert httpx.URL(url).path == "/v1/chat/completions"
        calls.append(provider)
        payload = kwargs["json"]
        assert isinstance(payload, dict)
        assert payload["model"] == f"{provider}-model"
        assert kwargs["headers"] == {"Authorization": f"Bearer {provider}-test-token"}
        if provider == "cloud":
            assert "max_completion_tokens" in payload
            assert "max_tokens" not in payload
            assert "temperature" not in payload
        else:
            assert "max_tokens" in payload
            assert "max_completion_tokens" not in payload
            assert "temperature" in payload
        assert payload["tools"][0]["function"]["name"] == "lookup"
        if len(payload["messages"]) == 2:
            message = {
                "content": None,
                "tool_calls": [
                    {
                        "id": "lookup-1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"key":"health"}'},
                    }
                ],
            }
            reason = "tool_calls"
        else:
            assert payload["messages"][-1]["role"] == "tool"
            assert payload["messages"][-1]["tool_call_id"] == "lookup-1"
            message = {"content": f"{provider} done"}
            reason = "stop"
        return httpx.Response(
            200,
            json={"choices": [{"message": message, "finish_reason": reason}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "cloud")
    cloud = build_agent(Settings.from_env(), tools=[Lookup()])
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "local")
    local = build_agent(Settings.from_env(), tools=[Lookup()])
    assert cloud.run("check health").answer == "cloud done"
    assert local.run("check health").answer == "local done"
    assert calls == ["cloud", "cloud", "local", "local"]


@pytest.mark.parametrize("provider", ["local", "cloud"])
def test_model_failure_does_not_fallback(
    monkeypatch: pytest.MonkeyPatch, profiles: None, provider: str
) -> None:
    calls: list[str] = []

    def post(url: str, **kwargs: object) -> httpx.Response:
        calls.append(httpx.URL(url).host)
        raise httpx.ConnectError("test endpoint unavailable")

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", provider)
    result = build_agent(Settings.from_env()).run("check health")
    assert result.status == TaskStatus.FAILED
    assert result.reason == "model_error"
    assert calls == [f"{provider}.test"]


def test_inactive_endpoint_is_not_validated(
    monkeypatch: pytest.MonkeyPatch, profiles: None
) -> None:
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "cloud")
    monkeypatch.setenv("RAG_OPS_LOCAL_LLM_BASE_URL", "not a URL")
    assert Settings.from_env().llm_provider == "cloud"
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "local")
    monkeypatch.setenv("RAG_OPS_LOCAL_LLM_BASE_URL", "http://local.test/v1")
    monkeypatch.setenv("RAG_OPS_CLOUD_LLM_BASE_URL", "not a URL")
    monkeypatch.delenv("RAG_OPS_CLOUD_LLM_API_KEY")
    assert Settings.from_env().llm_provider == "local"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("CLOUD_LLM_BASE_URL", ""),
        ("CLOUD_LLM_BASE_URL", "http://cloud.test/v1"),
        ("CLOUD_LLM_MODEL", ""),
        ("CLOUD_LLM_API_KEY", ""),
    ],
)
def test_cloud_requires_explicit_secure_configuration(
    monkeypatch: pytest.MonkeyPatch, profiles: None, key: str, value: str
) -> None:
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "cloud")
    monkeypatch.setenv(f"RAG_OPS_{key}", value)
    with pytest.raises(ValidationError):
        Settings.from_env()


def test_cloud_ingestion_does_not_call_generation_or_local_models(
    monkeypatch: pytest.MonkeyPatch, profiles: None
) -> None:
    from rag_ops_guard.knowledge import app as knowledge_app
    from rag_ops_guard.knowledge.config import IngestionSettings, RetrievalSettings

    objects = FakeObjectStore()
    vectors = FakeVectorStore()
    monkeypatch.setattr(knowledge_app, "S3ObjectStore", lambda *a, **kw: objects)
    monkeypatch.setattr(knowledge_app, "S3VectorsStore", lambda *a, **kw: vectors)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "cloud")
    monkeypatch.delenv("RAG_OPS_CLOUD_LLM_API_KEY")
    monkeypatch.setenv("RAG_OPS_S3_DOCUMENT_BUCKET", "documents")
    monkeypatch.setenv("RAG_OPS_S3_VECTOR_BUCKET", "vectors")
    monkeypatch.setenv("RAG_OPS_S3_VECTOR_INDEX", "index")
    with pytest.raises(ValidationError):
        IngestionSettings.from_env()
    monkeypatch.setenv("RAG_OPS_EMBEDDING_BASE_URL", "https://embedding.test/v1")
    monkeypatch.setenv("RAG_OPS_EMBEDDING_API_KEY", "embedding-test-token")
    monkeypatch.setenv("RAG_OPS_EMBEDDING_DIMENSION", "2")
    monkeypatch.delenv("RAG_OPS_RERANKER_BASE_URL", raising=False)
    with pytest.raises(ValidationError):
        RetrievalSettings.from_env()
    calls: list[str] = []

    def post(url: str, **kwargs: object) -> httpx.Response:
        calls.append(url)
        assert url == "https://embedding.test/v1/embeddings"
        assert kwargs["headers"] == {"Authorization": "Bearer embedding-test-token"}
        payload = kwargs["json"]
        assert isinstance(payload, dict)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [3.0, 4.0]} for i, _ in enumerate(payload["input"])
                ]
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    import json

    result = json.loads(
        knowledge_app.ingest_document(
            IngestionSettings.from_env(), "runbook.md", "# Runbook\n\nCheck readiness."
        )
    )
    assert result["status"] == "ingested"
    assert result["chunks"] == 1
    assert calls == ["https://embedding.test/v1/embeddings"]


def test_retrieval_does_not_validate_ingestion_or_generation(
    monkeypatch: pytest.MonkeyPatch, profiles: None
) -> None:
    from rag_ops_guard.knowledge import app as knowledge_app
    from rag_ops_guard.knowledge.config import RetrievalSettings

    objects = FakeObjectStore()
    vectors = FakeVectorStore()
    monkeypatch.setattr(knowledge_app, "S3ObjectStore", lambda *a, **kw: objects)
    monkeypatch.setattr(knowledge_app, "S3VectorsStore", lambda *a, **kw: vectors)
    for key, value in {
        "S3_DOCUMENT_BUCKET": "documents",
        "S3_VECTOR_BUCKET": "vectors",
        "S3_VECTOR_INDEX": "index",
        "EMBEDDING_BASE_URL": "https://embedding.test/v1",
        "RERANKER_BASE_URL": "https://reranker.test/v1",
        "CHUNK_TOKENS": "invalid",
        "TOKENIZER_BASE_URL": "invalid",
        "LLM_PROVIDER": "invalid",
    }.items():
        monkeypatch.setenv(f"RAG_OPS_{key}", value)
    tools = knowledge_app.build_knowledge_tools(RetrievalSettings.from_env())
    assert len(tools) == 2
    assert len({tool.name for tool in tools}) == 2
