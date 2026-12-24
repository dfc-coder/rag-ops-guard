import json

import httpx
import pytest

from rag_ops_guard.adapters.embeddings.llamacpp_embeddings import LlamaCppEmbeddingAdapter
from rag_ops_guard.adapters.llm.openai_tool_calling import OpenAIToolCallingAdapter
from rag_ops_guard.adapters.llm.tokenizer import LlamaCppTokenCounter
from rag_ops_guard.ports.interfaces import ModelMessage, ToolCall
from tests.unit.test_agent_runtime import Lookup


def test_model_http_contract_and_tool_registration() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert body["tools"][0]["function"]["name"] == "lookup"
        assert body["messages"][-1]["content"] == "test"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "1",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"key":"x"}',
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIToolCallingAdapter("http://local/v1", "test", client=client).bind_tools(
            [Lookup()]
        )
        result = model.invoke([ModelMessage("user", "test")])
    assert result.tool_calls == (ToolCall("1", "lookup", {"key": "x"}),)


def test_invalid_model_tool_arguments_are_rejected() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "1", "function": {"name": "lookup", "arguments": "[]"}}
                            ]
                        }
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        adapter = OpenAIToolCallingAdapter("http://local/v1", "test", client=client)
        with pytest.raises(ValueError, match="object"):
            adapter.invoke([ModelMessage("user", "test")])


def test_embedding_adapter_normalizes_and_validates_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def post(url: str, **kwargs: object) -> httpx.Response:
        assert url.endswith("/embeddings")
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": [3.0, 4.0]}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", post)
    assert LlamaCppEmbeddingAdapter("http://local/v1", "test", 2).embed_query("x") == [0.6, 0.8]
    with pytest.raises(ValueError):
        LlamaCppEmbeddingAdapter("http://local/v1", "test", 3).embed_query("x")


def test_token_counter_calls_llama_tokenize(monkeypatch: pytest.MonkeyPatch) -> None:
    def post(url: str, **kwargs: object) -> httpx.Response:
        assert url.endswith("/tokenize")
        return httpx.Response(200, json={"tokens": [1, 2]}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    assert LlamaCppTokenCounter("http://local/v1")("x") == 2
