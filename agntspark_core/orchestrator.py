"""Multi-agent orchestration with sequential, parallel, and conversational pipelines.

The :class:`AgentOrchestrator` coordinates multiple :class:`~agntspark_core.agent.Agent`
instances, routing messages between them according to the selected
:class:`~agntspark_core.config.OrchestrationMode`.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from enum import Enum

import structlog

from .agent import Agent
from .config import OrchestrationMode
from .exceptions import OrchestratorPipelineError, OrchestrationError
from . import metrics as _metrics

log = structlog.get_logger(__name__)


# ── Data structures ───────────────────────────────────────────────────


@dataclass
class PipelineStep:
    """A single step in an orchestration pipeline.

    Attributes:
        agent: The agent to invoke.
        name: Human-readable step name.
        input_transform: Optional callable that transforms the input
            before passing it to the agent.
        output_transform: Optional callable that transforms the agent
            output before passing it downstream.
        condition: Optional callable that receives the current pipeline
            context and returns ``True`` to include this step or ``False``
            to skip it.
    """

    agent: Agent
    name: str = ""
    input_transform: Callable[[str, dict[str, Any]], str] | None = None
    output_transform: Callable[[str, dict[str, Any]], str] | None = None
    condition: Callable[[dict[str, Any]], bool] | None = None

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.agent.agent_id


@dataclass
class PipelineResult:
    """The output of running a pipeline.

    Attributes:
        final_output: The last agent's response (or the merged result
            for parallel mode).
        step_outputs: Mapping of step name → agent response.
        mode: The orchestration mode used.
        execution_time_s: Total wall-clock time.
        success: Whether all steps completed without error.
    """

    final_output: str
    step_outputs: dict[str, str] = field(default_factory=dict)
    mode: str = "sequential"
    execution_time_s: float = 0.0
    success: bool = True
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_output": self.final_output,
            "step_outputs": dict(self.step_outputs),
            "mode": self.mode,
            "execution_time_s": round(self.execution_time_s, 3),
            "success": self.success,
            "context": self.context,
        }


# ── Conversational memory for multi-agent chat ───────────────────────


class SharedContext:
    """Shared context object passed between agents in a pipeline.

    Holds arbitrary key-value data that any step can read or write,
    plus the conversation history across all agents.
    """

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._history: list[dict[str, str]] = []

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value

    def add_message(self, role: str, content: str, agent_id: str = "") -> None:
        entry: dict[str, str] = {"role": role, "content": content}
        if agent_id:
            entry["agent"] = agent_id
        self._history.append(entry)

    @property
    def history(self) -> list[dict[str, str]]:
        return list(self._history)

    def to_dict(self) -> dict[str, Any]:
        return {"data": dict(self._data), "history": list(self._history)}


# ── Orchestrator ──────────────────────────────────────────────────────


class AgentOrchestrator:
    """Coordinate multiple agents in a pipeline.

    Parameters:
        mode: How agents are arranged and communicate.
        agents: Optional initial list of agents.
        max_iterations: Maximum rounds for conversational mode (safety limit).

    Example (sequential)::

        from agntspark_core import AgentOrchestrator, PipelineStep

        orchestrator = AgentOrchestrator(mode=OrchestrationMode.SEQUENTIAL)
        result = orchestrator.run_pipeline(
            user_input="Summarise the latest AI news",
            steps=[
                PipelineStep(agent=research_agent, name="research"),
                PipelineStep(agent=summariser_agent, name="summarise"),
            ],
        )
        print(result.final_output)
    """

    def __init__(
        self,
        mode: OrchestrationMode = OrchestrationMode.SEQUENTIAL,
        *,
        agents: list[Agent] | None = None,
        max_iterations: int = 10,
    ) -> None:
        self.mode = mode
        self.agents: list[Agent] = list(agents) if agents else []
        self.max_iterations = max_iterations
        self.context = SharedContext()

    def add_agent(self, agent: Agent) -> None:
        """Append an agent to the orchestrator."""
        self.agents.append(agent)
        log.debug("Agent added to orchestrator", agent_id=agent.agent_id, total=len(self.agents))

    def remove_agent(self, agent_id: str) -> None:
        self.agents = [a for a in self.agents if a.agent_id != agent_id]

    def get_agent(self, agent_id: str) -> Agent | None:
        for a in self.agents:
            if a.agent_id == agent_id:
                return a
        return None

    # ── Pipeline execution ────────────────────────────────────────

    def run_pipeline(
        self,
        user_input: str,
        steps: list[PipelineStep] | None = None,
        *,
        context: dict[str, Any] | None = None,
    ) -> PipelineResult:
        """Execute the pipeline according to the configured mode."""
        pipeline_steps = steps or self._build_steps_from_agents()
        if not pipeline_steps:
            raise OrchestrationError("No agents in pipeline — add agents or pass steps.")

        if context:
            for k, v in context.items():
                self.context.set(k, v)

        start = time.time()
        try:
            if self.mode == OrchestrationMode.SEQUENTIAL:
                result = self._run_sequential(user_input, pipeline_steps)
            elif self.mode == OrchestrationMode.PARALLEL:
                result = self._run_parallel(user_input, pipeline_steps)
            elif self.mode == OrchestrationMode.CONVERSATIONAL:
                result = self._run_conversational(user_input, pipeline_steps)
            else:
                raise OrchestrationError(f"Unknown mode: {self.mode}")
        except OrchestratorPipelineError:
            raise
        except Exception as exc:
            raise OrchestratorPipelineError("unknown", str(exc)) from exc

        result.execution_time_s = time.time() - start
        result.mode = self.mode.value
        result.context = self.context.to_dict()
        return result

    def _build_steps_from_agents(self) -> list[PipelineStep]:
        """Construct PipelineStep objects from the orchestrator's agent list."""
        return [PipelineStep(agent=a) for a in self.agents]

    # ── Sequential ────────────────────────────────────────────────

    def _run_sequential(
        self,
        user_input: str,
        steps: list[PipelineStep],
    ) -> PipelineResult:
        """Run each agent in order, passing the previous output as input."""
        with _metrics.track_pipeline("sequential"):
            current_input = user_input
            step_outputs: dict[str, str] = {}

            for step in steps:
                if step.condition and not step.condition(self.context.to_dict()):
                    log.info("Step skipped by condition", step=step.name)
                    step_outputs[step.name] = "[skipped]"
                    continue

                # Transform input if needed
                agent_input = current_input
                if step.input_transform:
                    agent_input = step.input_transform(agent_input, self.context.to_dict())

                log.info("Running sequential step", step=step.name, agent_id=step.agent.agent_id)

                try:
                    output = step.agent.run(agent_input)
                except Exception as exc:
                    _metrics.record_error("orchestration")
                    raise OrchestratorPipelineError(step.name, str(exc)) from exc

                # Transform output if needed
                if step.output_transform:
                    output = step.output_transform(output, self.context.to_dict())

                step_outputs[step.name] = output
                self.context.add_message("assistant", output, step.agent.agent_id)
                self.context.set(f"output_{step.name}", output)

                current_input = output

            return PipelineResult(
                final_output=current_input,
                step_outputs=step_outputs,
            )

    # ── Parallel ──────────────────────────────────────────────────

    def _run_parallel(
        self,
        user_input: str,
        steps: list[PipelineStep],
    ) -> PipelineResult:
        """Run all agents concurrently with the same input, then merge."""
        with _metrics.track_pipeline("parallel"):
            step_outputs: dict[str, str] = {}

            # Use a thread pool to run agents concurrently (agents are sync)
            from concurrent.futures import ThreadPoolExecutor, as_completed

            def _run_step(step: PipelineStep) -> tuple[str, str]:
                if step.condition and not step.condition(self.context.to_dict()):
                    return step.name, "[skipped]"
                try:
                    agent_input = user_input
                    if step.input_transform:
                        agent_input = step.input_transform(agent_input, self.context.to_dict())
                    output = step.agent.run(agent_input)
                    if step.output_transform:
                        output = step.output_transform(output, self.context.to_dict())
                    return step.name, output
                except Exception as exc:
                    _metrics.record_error("orchestration")
                    raise OrchestratorPipelineError(step.name, str(exc)) from exc

            max_workers = min(len(steps), 8)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_run_step, s): s for s in steps}
                for future in as_completed(futures):
                    step_name, output = future.result()
                    step_outputs[step_name] = output
                    self.context.add_message("assistant", output, step_name)
                    self.context.set(f"output_{step_name}", output)

            # Merge outputs — concatenate with labels
            merged_parts: list[str] = []
            for step in steps:
                out = step_outputs.get(step.name, "[skipped]")
                if out != "[skipped]":
                    merged_parts.append(f"[{step.name}]\n{out}")

            merged = "\n\n---\n\n".join(merged_parts)

            return PipelineResult(
                final_output=merged,
                step_outputs=step_outputs,
            )

    # ── Conversational ───────────────────────────────────────────

    def _run_conversational(
        self,
        user_input: str,
        steps: list[PipelineStep],
    ) -> PipelineResult:
        """Run agents in a round-robin conversation until convergence.

        Each agent sees the full shared history and produces a response.
        The loop terminates when:

        * An agent explicitly signals completion by prefixing its
          response with ``[DONE]``.
        * ``max_iterations`` rounds are reached.
        """
        with _metrics.track_pipeline("conversational"):
            self.context.add_message("user", user_input)
            step_outputs: dict[str, str] = {}
            iteration = 0

            while iteration < self.max_iterations:
                log.info("Conversational round", iteration=iteration, agents=len(steps))

                for step in steps:
                    if step.condition and not step.condition(self.context.to_dict()):
                        continue

                    # Build the input from conversation history
                    history_text = self._format_history_for_agent(step.agent)

                    try:
                        output = step.agent.run(history_text)
                    except Exception as exc:
                        _metrics.record_error("orchestration")
                        raise OrchestratorPipelineError(step.name, str(exc)) from exc

                    step_outputs[f"{step.name}_round_{iteration}"] = output
                    self.context.add_message("assistant", output, step.agent.agent_id)
                    self.context.set(f"output_{step.name}_r{iteration}", output)

                    # Check for completion signal
                    if output.strip().upper().startswith("[DONE]"):
                        log.info("Agent signalled completion", agent=step.name, iteration=iteration)
                        final = output.replace("[DONE]", "").strip()
                        return PipelineResult(
                            final_output=final,
                            step_outputs=step_outputs,
                        )

                iteration += 1

            # Max iterations reached — return the last output
            last_output = step_outputs.get(
                f"{steps[-1].name}_round_{iteration - 1}",
                "No output produced.",
            )
            log.info("Conversational pipeline ended at max iterations", iterations=iteration)
            return PipelineResult(
                final_output=last_output,
                step_outputs=step_outputs,
            )

    def _format_history_for_agent(self, agent: Agent) -> str:
        """Format the shared context history as a single string for an agent."""
        history = self.context.history
        if not history:
            return "No prior conversation."

        lines: list[str] = []
        for entry in history:
            role = entry.get("role", "unknown")
            content = entry.get("content", "")
            who = entry.get("agent", role)
            lines.append(f"[{who}]: {content}")

        return "\n\n".join(lines)

    # ── Agent-to-agent direct messaging ───────────────────────────

    def send_message(
        self,
        from_agent_id: str,
        to_agent_id: str,
        message: str,
    ) -> str:
        """Send a direct message from one agent to another.

        The receiving agent processes the message with full conversation
        history.  Returns the receiving agent's response.
        """
        sender = self.get_agent(from_agent_id)
        receiver = self.get_agent(to_agent_id)

        if sender is None:
            raise OrchestrationError(f"Source agent {from_agent_id!r} not found.")
        if receiver is None:
            raise OrchestrationError(f"Target agent {to_agent_id!r} not found.")

        self.context.add_message("user", message, from_agent_id)
        log.info("Agent-to-agent message", from_=from_agent_id, to=to_agent_id)

        try:
            response = receiver.run(message)
        except Exception as exc:
            _metrics.record_error("orchestration")
            raise OrchestratorPipelineError(to_agent_id, str(exc)) from exc

        self.context.add_message("assistant", response, to_agent_id)
        return response

    # ── Utility ───────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear shared context and history."""
        self.context = SharedContext()

    def __repr__(self) -> str:
        return (
            f"AgentOrchestrator(mode={self.mode.value}, "
            f"agents={len(self.agents)})"
        )


__all__ = [
    "AgentOrchestrator",
    "PipelineStep",
    "PipelineResult",
    "SharedContext",
]
