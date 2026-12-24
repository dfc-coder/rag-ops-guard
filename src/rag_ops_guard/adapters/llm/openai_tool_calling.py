"""OpenAI-compatible local or cloud model adapter, without an orchestration framework."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import httpx

from rag_ops_guard.ports.interfaces import ModelMessage, ModelTurn, Tool, ToolCall


@dataclass(frozen=True)
class OpenAIToolCallingAdapter:
    base_url: str
    model: str
    timeout_seconds: float = 60.0
    temperature: float | None = 0.7
    max_completion_tokens: int = 1024
    api_key: str | None = field(default=None, repr=False)
    client: httpx.Client | None = None
    tools: tuple[Tool, ...] = ()
    token_limit_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"

    def bind_tools(self, tools: list[Tool]) -> OpenAIToolCallingAdapter:
        return replace(self, tools=tuple(tools))

    def invoke(self, messages: list[ModelMessage]) -> ModelTurn:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [_message(message) for message in messages],
            self.token_limit_parameter: self.max_completion_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.schema(),
                    },
                }
                for tool in self.tools
            ]
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        if self.client is not None:
            response = self.client.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
        else:
            response = httpx.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
                trust_env=False,
            )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        message = choice["message"]
        calls: list[ToolCall] = []
        for item in message.get("tool_calls") or []:
            function = item["function"]
            arguments = json.loads(function["arguments"])
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be an object")
            if not isinstance(item["id"], str) or not isinstance(function["name"], str):
                raise ValueError("invalid tool call")
            calls.append(ToolCall(item["id"], function["name"], arguments))
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("invalid model content")
        return ModelTurn(content, tuple(calls), choice.get("finish_reason"))


def _message(message: ModelMessage) -> dict[str, Any]:
    value: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        value["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        value["tool_call_id"] = message.tool_call_id
    if message.name:
        value["name"] = message.name
    return value
