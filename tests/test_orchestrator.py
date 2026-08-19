"""Tests for the AgentOrchestrator — sequential, parallel, and conversational modes."""

from __future__ import annotations

import pytest

from agntspark_core import (
    Agent,
    AgentConfig,
    AgentOrchestrator,
    LLMConfig,
    LLMProvider,
    OrchestrationMode,
    PipelineResult,
    PipelineStep,
    SharedContext,
)
from agntspark_core.orchestrator import SharedContext


# ── Fixtures ──────────────────────────────────────────────────────────


def make_mock_agent(name: str, response: str = "Mock response") -> Agent:
    """Create an agent with a mock LLM client pre-injected."""
    config = AgentConfig(
        name=name,
        system_prompt="Test prompt",
        llm=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o"),
    )
    agent = Agent(config)
    # Inject mock LLM
    class MockLLM:
        def __init__(self) -> None:
            self.call_count = 0
            self.response = response

        def chat(self, messages, **kwargs):  # type: ignore[no-untyped-def]
            self.call_count += 1
            return self.response

    agent._llm = MockLLM()  # type: ignore[attr-defined]
    agent._state = __import__("agntspark_core.config", fromlist=["AgentState"]).AgentState.RUNNING
    return agent


@pytest.fixture
def agents() -> list[Agent]:
    return [
        make_mock_agent("agent-1", "Response from agent 1"),
        make_mock_agent("agent-2", "Response from agent 2"),
        make_mock_agent("agent-3", "Response from agent 3"),
    ]


@pytest.fixture
def steps(agents: list[Agent]) -> list[PipelineStep]:
    return [
        PipelineStep(agent=agents[0], name="step-1"),
        PipelineStep(agent=agents[1], name="step-2"),
        PipelineStep(agent=agents[2], name="step-3"),
    ]


# ── SharedContext tests ───────────────────────────────────────────────


class TestSharedContext:
    def test_set_and_get(self) -> None:
        ctx = SharedContext()
        ctx.set("key", "value")
        assert ctx.get("key") == "value"
        assert ctx.get("missing", "default") == "default"

    def test_add_message(self) -> None:
        ctx = SharedContext()
        ctx.add_message("user", "Hello")
        ctx.add_message("assistant", "Hi", "agent-1")
        history = ctx.history
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["agent"] == "agent-1"

    def test_to_dict(self) -> None:
        ctx = SharedContext()
        ctx.set("foo", "bar")
        ctx.add_message("user", "test")
        d = ctx.to_dict()
        assert "data" in d
        assert "history" in d
        assert d["data"]["foo"] == "bar"


# ── Sequential pipeline tests ─────────────────────────────────────────


class TestSequentialPipeline:
    def test_basic_sequential(
        self, steps: list[PipelineStep]
    ) -> None:
        orchestrator = AgentOrchestrator(mode=OrchestrationMode.SEQUENTIAL)
        result = orchestrator.run_pipeline("Test input", steps=steps)

        assert isinstance(result, PipelineResult)
        assert result.mode == "sequential"
        assert result.success
        assert result.final_output == "Response from agent 3"
        assert len(result.step_outputs) == 3
        assert result.step_outputs["step-1"] == "Response from agent 1"
        assert result.step_outputs["step-2"] == "Response from agent 2"
        assert result.step_outputs["step-3"] == "Response from agent 3"

    def test_sequential_passes_output(
        self, steps: list[PipelineStep]
    ) -> None:
        """Each step should receive the previous step's output as input."""
        orchestrator = AgentOrchestrator(mode=OrchestrationMode.SEQUENTIAL)
        orchestrator.run_pipeline("original input", steps=steps)

        # Check that agent 2 received agent 1's output
        agent2_messages = steps[1].agent.memory  # type: ignore[union-attr]
        if agent2_messages:
            user_msg = next(
                m for m in agent2_messages.messages() if m.role == "user"
            )
            assert user_msg.content == "Response from agent 1"

    def test_input_transform(self, steps: list[PipelineStep]) -> None:
        steps[0].input_transform = lambda text, ctx: text.upper()  # type: ignore[assignment]
        orchestrator = AgentOrchestrator(mode=OrchestrationMode.SEQUENTIAL)
        orchestrator.run_pipeline("hello world", steps=steps)

        # Verify the transform was applied
        mem = steps[0].agent.memory  # type: ignore[union-attr]
        user_msg = next(m for m in mem.messages() if m.role == "user")  # type: ignore[union-attr]
        assert user_msg.content == "HELLO WORLD"

    def test_condition_skips_step(
        self, steps: list[PipelineStep]
    ) -> None:
        steps[1].condition = lambda ctx: False  # type: ignore[assignment]
        orchestrator = AgentOrchestrator(mode=OrchestrationMode.SEQUENTIAL)
        result = orchestrator.run_pipeline("input", steps=steps)

        assert result.step_outputs["step-2"] == "[skipped]"
        assert result.final_output == "Response from agent 3"

    def test_empty_pipeline_raises(self) -> None:
        orchestrator = AgentOrchestrator(
            mode=OrchestrationMode.SEQUENTIAL, agents=[]
        )
        from agntspark_core.exceptions import OrchestrationError
        with pytest.raises(OrchestrationError):
            orchestrator.run_pipeline("input")


# ── Parallel pipeline tests ───────────────────────────────────────────


class TestParallelPipeline:
    def test_basic_parallel(
        self, steps: list[PipelineStep]
    ) -> None:
        orchestrator = AgentOrchestrator(mode=OrchestrationMode.PARALLEL)
        result = orchestrator.run_pipeline("Shared input", steps=steps)

        assert result.mode == "parallel"
        assert result.success
        assert len(result.step_outputs) == 3
        # All agents should have produced their respective responses
        assert "step-1" in result.step_outputs
        assert "step-2" in result.step_outputs
        assert "step-3" in result.step_outputs
        # Final output should contain all step outputs
        assert "step-1" in result.final_output
        assert "step-2" in result.final_output
        assert "step-3" in result.final_output


# ── Conversational pipeline tests ─────────────────────────────────────


class TestConversationalPipeline:
    def test_conversational_with_done_signal(
        self, steps: list[PipelineStep]
    ) -> None:
        # Make agent 2 signal completion
        steps[1].agent._llm.response = "[DONE] All done here!"  # type: ignore[attr-defined]
        orchestrator = AgentOrchestrator(
            mode=OrchestrationMode.CONVERSATIONAL,
            max_iterations=5,
        )
        result = orchestrator.run_pipeline("Let's discuss", steps=steps)

        assert result.success
        assert "All done here!" in result.final_output

    def test_conversational_max_iterations(
        self, steps: list[PipelineStep]
    ) -> None:
        orchestrator = AgentOrchestrator(
            mode=OrchestrationMode.CONVERSATIONAL,
            max_iterations=2,
        )
        result = orchestrator.run_pipeline("Discuss something", steps=steps)

        assert result.mode == "conversational"
        assert result.execution_time_s > 0


# ── Agent-to-agent messaging ──────────────────────────────────────────


class TestAgentMessaging:
    def test_send_message(
        self, agents: list[Agent]
    ) -> None:
        orchestrator = AgentOrchestrator(agents=agents)
        response = orchestrator.send_message(
            from_agent_id="agent-1",
            to_agent_id="agent-2",
            message="Can you help with this?",
        )

        assert response == "Response from agent 2"
        assert len(orchestrator.context.history) >= 2

    def test_send_message_unknown_agent(
        self, agents: list[Agent]
    ) -> None:
        orchestrator = AgentOrchestrator(agents=agents)
        from agntspark_core.exceptions import OrchestrationError
        with pytest.raises(OrchestrationError):
            orchestrator.send_message(
                from_agent_id="agent-1",
                to_agent_id="nonexistent",
                message="Hello",
            )


# ── Utility tests ─────────────────────────────────────────────────────


class TestOrchestratorUtility:
    def test_add_remove_agent(
        self, agents: list[Agent]
    ) -> None:
        orchestrator = AgentOrchestrator(agents=[agents[0]])
        assert len(orchestrator.agents) == 1

        orchestrator.add_agent(agents[1])
        assert len(orchestrator.agents) == 2

        orchestrator.remove_agent("agent-1")
        assert len(orchestrator.agents) == 1
        assert orchestrator.agents[0].agent_id == "agent-2"

    def test_get_agent(
        self, agents: list[Agent]
    ) -> None:
        orchestrator = AgentOrchestrator(agents=agents)
        found = orchestrator.get_agent("agent-2")
        assert found is not None
        assert found.agent_id == "agent-2"

        assert orchestrator.get_agent("nonexistent") is None

    def test_reset(
        self, agents: list[Agent]
    ) -> None:
        orchestrator = AgentOrchestrator(agents=agents)
        orchestrator.context.add_message("user", "test")
        orchestrator.context.set("key", "value")
        orchestrator.reset()
        assert len(orchestrator.context.history) == 0
        assert orchestrator.context.get("key") is None

    def test_repr(
        self, agents: list[Agent]
    ) -> None:
        orchestrator = AgentOrchestrator(agents=agents)
        repr_str = repr(orchestrator)
        assert "agents=3" in repr_str
        assert "sequential" in repr_str
