"""Agent.run follows chained tool calls, within MAX_TOOL_ROUNDS."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agntspark_core import agent as agent_module
from agntspark_core.agent import MAX_TOOL_ROUNDS, Agent
from agntspark_core.config import AgentConfig, LLMConfig, MemoryConfig

if TYPE_CHECKING:
    import pytest


class ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        self.calls.append([dict(m) for m in messages])
        return self.responses.pop(0)


def _agent(
    monkeypatch: pytest.MonkeyPatch,
    llm: ScriptedLLM,
    tools: dict[str, Any],
    *,
    memory: bool = True,
) -> Agent:
    monkeypatch.setattr(agent_module, "_build_llm_client", lambda config: llm)
    config = AgentConfig(
        name="tool-loop",
        llm=LLMConfig(model="gpt-4o"),
        memory=MemoryConfig(enabled=memory),
    )
    agent = Agent(config, tools=tools)
    agent.init()
    agent.start()
    return agent


def test_follows_chained_tool_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = ScriptedLLM(
        [
            '```json\n{"tool": "add", "args": {"a": 2, "b": 3}}\n```',
            '{"tool": "add", "args": {"a": 5, "b": 4}}',
            "The total is 9.",
        ]
    )
    agent = _agent(monkeypatch, llm, {"add": lambda a, b: a + b})

    assert agent.run("add some numbers") == "The total is 9."
    assert len(llm.calls) == 3
    assert llm.calls[2][-1] == {"role": "user", "content": "Tool 'add' returned:\n9"}


def test_tool_rounds_are_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    call = '{"tool": "noop", "args": {}}'
    llm = ScriptedLLM([call] * (MAX_TOOL_ROUNDS + 3))
    agent = _agent(monkeypatch, llm, {"noop": lambda: "ok"})

    assert agent.run("loop forever") == call
    assert len(llm.calls) == MAX_TOOL_ROUNDS + 1


def test_without_memory_tool_turns_are_still_valid_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = ScriptedLLM(['{"tool": "echo", "args": {"text": "hi"}}', "done"])
    agent = _agent(monkeypatch, llm, {"echo": lambda text: text}, memory=False)

    assert agent.run("say hi") == "done"
    assert [m["role"] for m in llm.calls[1]] == ["system", "user", "assistant", "user"]
