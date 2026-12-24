"""Compose the generic runtime; optional domains register their own tools."""

from __future__ import annotations

from rag_ops_guard.adapters.llm.openai_tool_calling import OpenAIToolCallingAdapter
from rag_ops_guard.agent.core import Agent
from rag_ops_guard.config import Settings
from rag_ops_guard.ports.interfaces import Tool, ToolCallingModel


def build_agent(
    settings: Settings,
    *,
    model: ToolCallingModel | None = None,
    tools: list[Tool] | None = None,
) -> Agent:
    return Agent(
        model if model is not None else _build_model(settings),
        tools,
        max_tool_calls=settings.max_tool_calls,
    )


def _build_model(settings: Settings) -> ToolCallingModel:
    if settings.llm_provider == "cloud":
        if not (
            settings.cloud_llm_base_url and settings.cloud_llm_model and settings.cloud_llm_api_key
        ):
            raise ValueError("missing cloud model configuration")
        return OpenAIToolCallingAdapter(
            base_url=settings.cloud_llm_base_url,
            model=settings.cloud_llm_model,
            api_key=settings.cloud_llm_api_key.get_secret_value(),
            timeout_seconds=settings.llm_timeout_seconds,
            max_completion_tokens=settings.llm_max_tokens,
            temperature=None,
            token_limit_parameter="max_completion_tokens",
        )
    return OpenAIToolCallingAdapter(
        base_url=settings.local_llm_base_url,
        model=settings.local_llm_model,
        api_key=settings.local_llm_api_key.get_secret_value()
        if settings.local_llm_api_key
        else None,
        timeout_seconds=settings.llm_timeout_seconds,
        temperature=settings.llm_temperature,
        max_completion_tokens=settings.llm_max_tokens,
    )
