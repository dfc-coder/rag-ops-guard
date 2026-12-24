"""Deterministic validation and execution of explicitly registered tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rag_ops_guard.ports.interfaces import Tool, ToolCall, ToolResult


@dataclass(frozen=True, slots=True)
class ToolExecution:
    call: ToolCall
    result: ToolResult


class ToolRuntime:
    def __init__(self, tools: list[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("duplicate tool names")
        self._schemas = {tool.name: tool.schema() for tool in tools}
        for schema in self._schemas.values():
            _check_schema(schema)

    def execute(self, call: ToolCall) -> ToolExecution:
        tool = self._tools.get(call.name)
        if tool is None:
            return _failure(call, "unknown_tool")
        reason = _validate(call.arguments, self._schemas[call.name])
        if reason:
            return _failure(call, reason)
        try:
            result = tool.invoke(call.arguments)
            if not isinstance(result, ToolResult):
                return _failure(call, "invalid_tool_result")
            # Reject non-JSON values before they are admitted as observations.
            result.model_dump_json()
            return ToolExecution(call, result)
        except Exception:
            return _failure(call, "tool_exception")


def _failure(call: ToolCall, reason: str) -> ToolExecution:
    return ToolExecution(call, ToolResult(ok=False, reason=reason))


_TYPES: dict[str, type[Any] | tuple[type[Any], ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
    "null": type(None),
}


def _check_schema(schema: dict[str, Any]) -> None:
    # The current tool contract intentionally supports flat JSON objects only.
    if schema.get("type") != "object" or schema.get("additionalProperties") is not False:
        raise ValueError("tools require a closed object schema")
    properties = schema.get("properties")
    required = schema.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        raise ValueError("invalid tool schema")
    if any(not isinstance(k, str) or k not in properties for k in required):
        raise ValueError("invalid required argument")
    for definition in properties.values():
        if (
            not isinstance(definition, dict)
            or not isinstance(definition.get("type"), str)
            or definition["type"] not in _TYPES
            or set(definition) - {"type", "description"}
        ):
            raise ValueError("unsupported tool argument schema")


def _validate(arguments: dict[str, Any], schema: dict[str, Any]) -> str | None:
    if not isinstance(arguments, dict):
        return "invalid_arguments"
    properties = schema["properties"]
    if set(schema.get("required", [])) - arguments.keys():
        return "missing_required_argument"
    if arguments.keys() - properties.keys():
        return "unknown_argument"
    for key, value in arguments.items():
        expected = properties[key]["type"]
        if not isinstance(value, _TYPES[expected]) or (
            expected in {"integer", "number"} and isinstance(value, bool)
        ):
            return "invalid_argument_type"
    return None
