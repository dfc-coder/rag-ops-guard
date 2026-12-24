from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from rag_ops_guard.agent.core import Agent, TaskStatus
from rag_ops_guard.agent.runtime import ToolRuntime
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings
from rag_ops_guard.ports.interfaces import ModelMessage, ModelTurn, Tool, ToolCall, ToolResult


@dataclass
class Lookup:
    name: str = "lookup"
    description: str = "Read a test value"
    count: int = 0

    def schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        }

    def invoke(self, arguments: dict[str, Any]) -> ToolResult:
        self.count += 1
        return ToolResult(ok=True, payload={"value": arguments["key"]})


class Model:
    def __init__(self, turns: list[ModelTurn]) -> None:
        self.turns = turns.copy()
        self.messages: list[list[ModelMessage]] = []
        self.bound: list[Tool] = []

    def bind_tools(self, tools: list[Tool]) -> Model:
        self.bound = tools
        return self

    def invoke(self, messages: list[ModelMessage]) -> ModelTurn:
        self.messages.append(messages.copy())
        return self.turns.pop(0)


def test_agent_works_without_knowledge_or_tools() -> None:
    model = Model([ModelTurn(content="done")])
    result = build_agent(Settings(), model=model).run("a task")
    assert result.status == TaskStatus.COMPLETED
    assert result.answer == "done"
    assert not result.observations
    assert len(model.messages) == 1
    assert not model.bound


def test_react_returns_actual_observation_without_second_generation() -> None:
    tool = Lookup()
    model = Model(
        [
            ModelTurn(tool_calls=(ToolCall("1", "lookup", {"key": "abc"}),)),
            ModelTurn(content="done"),
        ]
    )
    result = Agent(model, [tool]).run("read a value")
    assert result.status == TaskStatus.COMPLETED
    assert tool.count == 1
    assert len(model.messages) == 2
    assert result.observations[0].result.payload == {"value": "abc"}
    assert model.messages[-1][-1].role == "tool"


def test_two_unrelated_tools_can_be_chained() -> None:
    a, b = Lookup("a"), Lookup("b")
    model = Model(
        [
            ModelTurn(tool_calls=(ToolCall("1", "a", {"key": "x"}),)),
            ModelTurn(tool_calls=(ToolCall("2", "b", {"key": "y"}),)),
            ModelTurn(content="done"),
        ]
    )
    result = Agent(model, [a, b]).run("read two values")
    assert result.status == TaskStatus.COMPLETED
    assert [item.call.name for item in result.observations] == ["a", "b"]


@pytest.mark.parametrize("arguments", [{}, {"key": True}, {"key": "a", "unexpected": 1}])
def test_invalid_arguments_never_execute(arguments: dict[str, Any]) -> None:
    tool = Lookup()
    result = ToolRuntime([tool]).execute(ToolCall("1", "lookup", arguments))
    assert not result.result.ok
    assert tool.count == 0


def test_unknown_tool_is_reported_and_can_be_corrected_without_reflector() -> None:
    tool = Lookup()
    model = Model(
        [
            ModelTurn(tool_calls=(ToolCall("1", "unknown", {}),)),
            ModelTurn(tool_calls=(ToolCall("2", "lookup", {"key": "x"}),)),
            ModelTurn(content="done"),
        ]
    )
    result = Agent(model, [tool]).run("look up x")
    assert result.status == TaskStatus.COMPLETED
    assert result.observations[0].result.reason == "unknown_tool"
    assert tool.count == 1
    assert len(model.messages) == 3


def test_budget_prevents_any_overflow_execution() -> None:
    tool = Lookup()
    model = Model(
        [
            ModelTurn(
                tool_calls=(
                    ToolCall("1", "lookup", {"key": "x"}),
                    ToolCall("2", "lookup", {"key": "y"}),
                )
            )
        ]
    )
    result = Agent(model, [tool], max_tool_calls=1).run("read values")
    assert result.reason == "tool_budget_exceeded"
    assert tool.count == 0


def test_repeated_call_id_not_executed_twice() -> None:
    tool = Lookup()
    turn = ModelTurn(tool_calls=(ToolCall("1", "lookup", {"key": "x"}),))
    result = Agent(Model([turn, turn]), [tool]).run("read a value")
    assert result.reason == "duplicate_tool_call"
    assert tool.count == 1


def test_duplicate_tool_registration_is_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ToolRuntime([Lookup(), Lookup()])


def test_incomplete_model_turn_does_not_execute_tools() -> None:
    tool = Lookup()
    model = Model(
        [ModelTurn(tool_calls=(ToolCall("1", "lookup", {"key": "x"}),), finish_reason="length")]
    )
    result = Agent(model, [tool]).run("read a value")
    assert result.status == TaskStatus.FAILED
    assert tool.count == 0


def test_tasks_do_not_share_history() -> None:
    model = Model([ModelTurn(content="one"), ModelTurn(content="two")])
    agent = Agent(model)
    agent.run("first")
    agent.run("second")
    assert len(model.messages[1]) == 2
    assert model.messages[1][-1].content == "second"
