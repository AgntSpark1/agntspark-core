"""Tests for the Agent class — lifecycle, memory, tools, and error handling."""

from __future__ import annotations

import pytest

from agntspark_core import (
    Agent,
    AgentAlreadyRunningError,
    AgentConfig,
    AgentHealthCheckError,
    AgentNotRunningError,
    AgentState,
    LLMConfig,
    LLMProvider,
)
from agntspark_core import agent as agent_module
from agntspark_core import metrics as core_metrics
from agntspark_core.agent import ConversationMemory, Message, ToolResult
from agntspark_core.exceptions import LLMProviderNotConfiguredError

# ── Fixtures ──────────────────────────────────────────────────────────


@pytest.fixture
def mock_config() -> AgentConfig:
    return AgentConfig(
        name="test-agent",
        system_prompt="You are a test assistant.",
        llm=LLMConfig(
            provider=LLMProvider.OPENAI,
            model="gpt-4o",
            api_key_env="OPENAI_API_KEY",
        ),
        memory=__import__("agntspark_core.config", fromlist=["MemoryConfig"]).MemoryConfig(
            enabled=True,
            max_history=10,
        ),
    )


class MockLLMClient:
    """A mock LLM client that replies from a script.

    Responses come back in order; the last one repeats once the script runs out.
    """

    def __init__(self, response: str | list[str] = "Mock response") -> None:
        self.responses = [response] if isinstance(response, str) else list(response)
        self.call_count = 0
        self.last_messages: list[dict[str, str]] = []

    def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        self.call_count += 1
        self.last_messages = messages
        return self.responses[min(self.call_count, len(self.responses)) - 1]


@pytest.fixture
def mock_llm() -> MockLLMClient:
    return MockLLMClient(response="Hello from the mock LLM!")


@pytest.fixture
def agent_with_mock(
    mock_config: AgentConfig, mock_llm: MockLLMClient, monkeypatch: pytest.MonkeyPatch
) -> Agent:
    # Stand in for the provider SDK wherever the agent builds its client
    # (init and restart), so the real lifecycle runs without an API key.
    monkeypatch.setattr(agent_module, "_build_llm_client", lambda config: mock_llm)
    agent = Agent(mock_config)
    agent.init()
    return agent


# ── Lifecycle tests ──────────────────────────────────────────────────


class TestAgentLifecycle:
    def test_agent_creation(self, mock_config: AgentConfig) -> None:
        agent = Agent(mock_config)
        assert agent.state == AgentState.CREATED
        assert agent.agent_id == "test-agent"
        assert not agent.is_running
        assert agent.uptime >= 0

    def test_agent_init(self, agent_with_mock: Agent, mock_llm: MockLLMClient) -> None:
        assert agent_with_mock.state == AgentState.INITIALIZED
        assert agent_with_mock._llm is mock_llm  # type: ignore[attr-defined]
        # The system prompt seeds the conversation memory.
        [system] = agent_with_mock.memory.messages()  # type: ignore[union-attr]
        assert system.role == "system"
        assert system.content == "You are a test assistant."

    def test_init_without_api_key_fails_clearly(
        self, mock_config: AgentConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        agent = Agent(mock_config)
        with pytest.raises(LLMProviderNotConfiguredError):
            agent.init()
        assert agent.state == AgentState.CREATED

    def test_start_agent(self, agent_with_mock: Agent) -> None:
        agent_with_mock.start()
        assert agent_with_mock.is_running
        assert agent_with_mock.state == AgentState.RUNNING

    def test_start_already_running(self, agent_with_mock: Agent) -> None:
        agent_with_mock.start()
        with pytest.raises(AgentAlreadyRunningError):
            agent_with_mock.start()

    def test_stop_agent(self, agent_with_mock: Agent) -> None:
        agent_with_mock.start()
        agent_with_mock.stop()
        assert agent_with_mock.state == AgentState.STOPPED
        assert not agent_with_mock.is_running

    def test_stop_not_running(self, agent_with_mock: Agent) -> None:
        with pytest.raises(AgentNotRunningError):
            agent_with_mock.stop()

    def test_restart(self, agent_with_mock: Agent) -> None:
        agent_with_mock.start()
        active_before = core_metrics.AGENTS_ACTIVE._value.get()

        agent_with_mock.restart()

        assert agent_with_mock.is_running
        # A restarted agent is still one active agent, not two.
        assert core_metrics.AGENTS_ACTIVE._value.get() == active_before


# ── Health check tests ────────────────────────────────────────────────


class TestHealthCheck:
    def test_healthy_when_running(self, agent_with_mock: Agent) -> None:
        agent_with_mock.start()
        health = agent_with_mock.health_check()
        assert health["healthy"] is True
        assert health["state"] == "running"
        assert "llm_configured" in health
        assert health["llm_configured"] is True

    def test_health_check_failed(self, agent_with_mock: Agent) -> None:
        # Set to RUNNING but with no LLM
        agent_with_mock._state = AgentState.RUNNING  # type: ignore[attr-defined]
        agent_with_mock._llm = None  # type: ignore[attr-defined]
        with pytest.raises(AgentHealthCheckError):
            agent_with_mock.health_check()


# ── Memory tests ───────────────────────────────────────────────────────


class TestConversationMemory:
    def test_add_and_retrieve(self) -> None:
        mem = ConversationMemory(max_history=3)
        mem.add(Message(role="user", content="Hello"))
        mem.add(Message(role="assistant", content="Hi there"))
        messages = mem.messages()
        assert len(messages) == 2
        assert messages[0].role == "user"
        assert messages[1].role == "assistant"

    def test_max_history_eviction(self) -> None:
        mem = ConversationMemory(max_history=2)
        mem.add(Message(role="user", content="msg1"))
        mem.add(Message(role="assistant", content="msg2"))
        mem.add(Message(role="user", content="msg3"))
        messages = mem.messages()
        assert len(messages) == 2
        assert messages[0].content == "msg2"
        assert messages[1].content == "msg3"

    def test_clear(self) -> None:
        mem = ConversationMemory(max_history=5)
        mem.add(Message(role="user", content="Hello"))
        mem.clear()
        assert len(mem.messages()) == 0

    def test_to_dicts(self) -> None:
        mem = ConversationMemory(max_history=5)
        mem.add(Message(role="system", content="You are a bot."))
        mem.add(Message(role="user", content="Hi"))
        dicts = mem.to_dicts()
        assert dicts[0]["role"] == "system"
        assert dicts[1]["content"] == "Hi"


# ── Tool tests ─────────────────────────────────────────────────────────


class TestTools:
    def test_register_tool(self, agent_with_mock: Agent) -> None:
        def my_tool(x: str = "default") -> str:
            return f"Tool ran with: {x}"

        agent_with_mock.register_tool("my_tool", my_tool)
        assert "my_tool" in agent_with_mock._tools  # type: ignore[attr-defined]

    def test_invoke_tool(self, agent_with_mock: Agent) -> None:
        def adder(a: int = 1, b: int = 2) -> str:
            return str(a + b)

        agent_with_mock.register_tool("adder", adder)
        result = agent_with_mock._invoke_tool("adder", a=3, b=4)  # type: ignore[attr-defined]
        assert isinstance(result, ToolResult)
        assert result.success
        assert result.output == "7"
        assert result.tool == "adder"

    def test_invoke_missing_tool(self, agent_with_mock: Agent) -> None:
        result = agent_with_mock._invoke_tool("nonexistent")  # type: ignore[attr-defined]
        assert not result.success
        assert "not found" in result.output

    def test_invoke_tool_error(self, agent_with_mock: Agent) -> None:
        def broken(**kwargs):  # type: ignore[no-untyped-def]
            raise ValueError("Boom")

        agent_with_mock.register_tool("broken", broken)
        result = agent_with_mock._invoke_tool("broken")  # type: ignore[attr-defined]
        assert not result.success
        assert "Boom" in result.output


# ── Execution tests ───────────────────────────────────────────────────


class TestAgentRun:
    def test_run_not_running(self, agent_with_mock: Agent) -> None:
        with pytest.raises(AgentNotRunningError):
            agent_with_mock.run("Hello")

    def test_run_with_mock_llm(self, agent_with_mock: Agent, mock_llm: MockLLMClient) -> None:
        agent_with_mock.start()
        response = agent_with_mock.run("What is 2+2?")
        assert response == "Hello from the mock LLM!"
        assert mock_llm.call_count == 1
        assert agent_with_mock._execution_count == 1  # type: ignore[attr-defined]

    def test_run_with_memory(self, agent_with_mock: Agent, mock_llm: MockLLMClient) -> None:
        agent_with_mock.start()
        agent_with_mock.run("First message")
        agent_with_mock.run("Second message")
        # Memory should contain: system, user, assistant, user, assistant
        messages = agent_with_mock.memory.messages()  # type: ignore[union-attr]
        assert len(messages) == 5
        assert messages[0].role == "system"
        assert messages[1].role == "user"
        assert messages[1].content == "First message"
        assert messages[2].role == "assistant"
        assert messages[3].role == "user"
        assert messages[3].content == "Second message"

    def test_tool_call_parsing(self, agent_with_mock: Agent, mock_llm: MockLLMClient) -> None:
        # The first reply asks for the tool; the second answers with its result.
        mock_llm.responses = [
            '```json\n{"tool": "adder", "args": {"a": 1, "b": 2}}\n```',
            "The answer is 3.",
        ]
        agent_with_mock.register_tool("adder", lambda a=0, b=0: str(a + b))
        agent_with_mock.start()

        assert agent_with_mock.run("Add 1 and 2") == "The answer is 3."
        assert mock_llm.call_count == 2
        assert mock_llm.last_messages[-1] == {
            "role": "user",
            "content": "Tool 'adder' returned:\n3",
        }
