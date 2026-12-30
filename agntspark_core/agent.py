"""Agent base class with full lifecycle management and multi-provider LLM support.

The :class:`Agent` is the fundamental unit of execution in AgntSpark.  Each
agent wraps an LLM provider, optional conversation memory, and a set of
user-defined tools.  The lifecycle is::

    CREATED → INITIALIZED → RUNNING → STOPPED → (RESTARTING → RUNNING …)
                              ↘ ERROR

All state transitions are validated and instrumented with Prometheus metrics.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import structlog
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from . import metrics as _metrics
from .config import AgentConfig, AgentState, LLMProvider
from .exceptions import (
    AgentAlreadyRunningError,
    AgentError,
    AgentHealthCheckError,
    AgentNotInitializedError,
    AgentNotRunningError,
    LLMProviderNotConfiguredError,
    LLMResponseError,
    LLMUnsupportedProviderError,
)

if TYPE_CHECKING:
    from collections.abc import Callable

log = structlog.get_logger(__name__)

#: Tool calls ``Agent.run`` will follow in a single turn before returning.
MAX_TOOL_ROUNDS = 5


# ── Protocols & tool support ─────────────────────────────────────────


class ToolFunc(Protocol):
    """Protocol that custom tools implement."""

    name: str
    description: str

    def __call__(self, **kwargs: Any) -> str: ...


@dataclass
class ToolResult:
    """Structured result of a tool invocation."""

    tool: str
    output: str
    success: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    """A single message in conversation memory."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str
    tool_name: str | None = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_name:
            d["tool_name"] = self.tool_name
        return d


class ConversationMemory:
    """In-process conversation buffer.

    History lives in this list only. :class:`~agntspark_core.config.MemoryConfig`
    supplies ``enabled`` and ``max_history``; its ``backend``, ``redis_url``,
    and ``ttl_seconds`` fields are unused.
    """

    def __init__(self, max_history: int = 50) -> None:
        self._messages: list[Message] = []
        self._max = max_history

    def add(self, message: Message) -> None:
        self._messages.append(message)
        if len(self._messages) > self._max:
            self._messages = self._messages[-self._max :]

    def messages(self) -> list[Message]:
        return list(self._messages)

    def to_dicts(self) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self._messages]

    def clear(self) -> None:
        self._messages.clear()

    def to_llm_messages(self) -> list[dict[str, str]]:
        """The history in a shape every provider's chat API accepts.

        Providers only take system/user/assistant turns here — a bare
        ``"tool"`` role needs provider-specific call ids — so tool results
        are sent as a user turn.
        """
        out: list[dict[str, str]] = []
        for m in self._messages:
            if m.role == "tool":
                out.append(
                    {"role": "user", "content": f"Tool {m.tool_name!r} returned:\n{m.content}"}
                )
            else:
                out.append({"role": m.role, "content": m.content})
        return out


# ── LLM provider abstraction ─────────────────────────────────────────


class LLMClient(Protocol):
    """Minimal interface every LLM client must implement."""

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str: ...


class OpenAIClient:
    """OpenAI-compatible chat client (also works with Azure, vLLM, Ollama)."""

    def __init__(self, config: AgentConfig) -> None:
        if not config.llm.api_key:
            raise LLMProviderNotConfiguredError("openai")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the 'openai' package to use this provider.") from exc

        kwargs: dict[str, Any] = {"api_key": config.llm.api_key}
        if config.llm.base_url:
            kwargs["base_url"] = config.llm.base_url
        self._client = OpenAI(**kwargs)
        self._model = config.llm.model
        self._timeout = config.llm.timeout
        log.debug("OpenAI client initialised", model=self._model)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        with _metrics.track_llm_call("openai") as tracker:
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    temperature=kwargs.get("temperature", 0.7),
                    max_tokens=kwargs.get("max_tokens", 4096),
                    timeout=self._timeout,
                )
                content = resp.choices[0].message.content
                if not content:
                    raise LLMResponseError("OpenAI returned an empty response.")
                tracker.success()
                return content
            except LLMResponseError:
                tracker.failure()
                raise
            except Exception as exc:
                tracker.failure()
                raise LLMResponseError(f"OpenAI API error: {exc}") from exc


class AnthropicClient:
    """Anthropic Claude chat client."""

    def __init__(self, config: AgentConfig) -> None:
        if not config.llm.api_key:
            raise LLMProviderNotConfiguredError("anthropic")
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError("Install the 'anthropic' package to use this provider.") from exc

        self._client = Anthropic(api_key=config.llm.api_key)
        self._model = config.llm.model
        self._max_tokens = config.llm.max_tokens
        self._timeout = config.llm.timeout
        log.debug("Anthropic client initialised", model=self._model)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        with _metrics.track_llm_call("anthropic") as tracker:
            try:
                system_msg = ""
                chat_msgs = []
                for m in messages:
                    if m["role"] == "system":
                        system_msg = m["content"]
                    else:
                        chat_msgs.append(m)

                resp = self._client.messages.create(
                    model=self._model,
                    system=system_msg or "You are a helpful assistant.",
                    messages=chat_msgs,
                    max_tokens=kwargs.get("max_tokens", self._max_tokens),
                    temperature=kwargs.get("temperature", 0.7),
                    timeout=self._timeout,
                )
                content = resp.content[0].text if resp.content else ""
                if not content:
                    raise LLMResponseError("Anthropic returned an empty response.")
                tracker.success()
                return content
            except LLMResponseError:
                tracker.failure()
                raise
            except Exception as exc:
                tracker.failure()
                raise LLMResponseError(f"Anthropic API error: {exc}") from exc


class GoogleClient:
    """Google Gemini chat client."""

    def __init__(self, config: AgentConfig) -> None:
        if not config.llm.api_key:
            raise LLMProviderNotConfiguredError("google")
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError("Install the 'google-genai' package to use this provider.") from exc

        self._client = genai.Client(api_key=config.llm.api_key)
        self._model = config.llm.model
        self._timeout = config.llm.timeout
        log.debug("Google Gemini client initialised", model=self._model)

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        with _metrics.track_llm_call("google") as tracker:
            try:
                contents = [
                    {"role": "user" if m["role"] == "user" else "model", "parts": [m["content"]]}
                    for m in messages
                    if m["role"] in ("user", "assistant")
                ]
                system_msg = next(
                    (m["content"] for m in messages if m["role"] == "system"),
                    "You are a helpful assistant.",
                )
                resp = self._client.models.generate_content(
                    model=self._model,
                    contents=contents,
                    config={
                        "system_instruction": system_msg,
                        "temperature": kwargs.get("temperature", 0.7),
                        "max_output_tokens": kwargs.get("max_tokens", 4096),
                    },
                )
                content = resp.text or ""
                if not content:
                    raise LLMResponseError("Google Gemini returned an empty response.")
                tracker.success()
                return content
            except LLMResponseError:
                tracker.failure()
                raise
            except Exception as exc:
                tracker.failure()
                raise LLMResponseError(f"Google API error: {exc}") from exc


_PROVIDER_CLIENTS: dict[LLMProvider, type] = {
    LLMProvider.OPENAI: OpenAIClient,
    LLMProvider.ANTHROPIC: AnthropicClient,
    LLMProvider.GOOGLE: GoogleClient,
}


def _build_llm_client(config: AgentConfig) -> LLMClient:
    provider = config.llm.provider
    client_cls = _PROVIDER_CLIENTS.get(provider)
    if client_cls is None:
        raise LLMUnsupportedProviderError(provider.value)
    return client_cls(config)  # type: ignore[return-value]


# ── The Agent ─────────────────────────────────────────────────────────


class Agent:
    """An AI agent with lifecycle management, memory, and tools.

    Parameters:
        config: Agent configuration object.
        tools: Optional mapping of tool-name → callable.

    Example::

        from agntspark_core import Agent, AgentConfig, LLMConfig, LLMProvider

        config = AgentConfig(
            name="greeter",
            system_prompt="You are a friendly greeter.",
            llm=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o"),
        )
        agent = Agent(config)
        agent.init()
        response = agent.run("Hello!")
        print(response)
        agent.stop()
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        tools: dict[str, Callable] | None = None,
    ) -> None:
        self.config = config
        self.agent_id = config.agent_id or config.name
        self._state = AgentState.CREATED
        self._memory = (
            ConversationMemory(max_history=config.memory.max_history)
            if config.memory.enabled
            else None
        )
        self._tools = dict(tools) if tools else {}
        self._llm: LLMClient | None = None
        self._created_at = time.time()
        self._last_health_check: float | None = None
        self._last_health_status: bool = True
        self._execution_count = 0
        self._last_response: str | None = None

        log.info("Agent created", agent_id=self.agent_id, name=config.name)

    # ── Properties ─────────────────────────────────────────────────

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._state == AgentState.RUNNING

    @property
    def is_healthy(self) -> bool:
        return self._last_health_status

    @property
    def memory(self) -> ConversationMemory | None:
        return self._memory

    @property
    def uptime(self) -> float:
        return time.time() - self._created_at

    # ── Lifecycle ──────────────────────────────────────────────────

    def init(self) -> None:
        """Initialise the agent — build the LLM client and register tools."""
        if self._state in (AgentState.INITIALIZED, AgentState.RUNNING):
            log.debug("Agent already initialised", agent_id=self.agent_id)
            return

        log.info("Initialising agent", agent_id=self.agent_id)
        self._llm = _build_llm_client(self.config)

        if self._memory is not None:
            self._memory.add(Message(role="system", content=self.config.system_prompt))

        self._set_state(AgentState.INITIALIZED)
        _metrics.AGENTS_TOTAL.labels(transition="init").inc()

    def start(self) -> None:
        """Transition the agent to the running state."""
        if self._state == AgentState.RUNNING:
            raise AgentAlreadyRunningError(self.agent_id)
        if self._state not in (AgentState.INITIALIZED, AgentState.STOPPED, AgentState.ERROR):
            raise AgentNotInitializedError(self.agent_id)

        if self._llm is None:
            self.init()

        self._set_state(AgentState.RUNNING)
        _metrics.AGENTS_TOTAL.labels(transition="start").inc()
        _metrics.AGENTS_ACTIVE.inc()
        log.info("Agent started", agent_id=self.agent_id)

    def stop(self) -> None:
        """Transition the agent to the stopped state."""
        if self._state != AgentState.RUNNING:
            raise AgentNotRunningError(self.agent_id)

        self._set_state(AgentState.STOPPED)
        _metrics.AGENTS_TOTAL.labels(transition="stop").inc()
        _metrics.AGENTS_ACTIVE.dec()
        log.info("Agent stopped", agent_id=self.agent_id)

    def restart(self) -> None:
        """Restart the agent — stop then start, rebuilding the LLM client."""
        if self._state not in (AgentState.RUNNING, AgentState.ERROR, AgentState.STOPPED):
            raise AgentNotInitializedError(self.agent_id)

        log.info("Restarting agent", agent_id=self.agent_id)
        # Checked before the state changes: the old code tested it afterwards,
        # never decremented, and counted a restarted agent as active twice.
        if self._state == AgentState.RUNNING:
            _metrics.AGENTS_ACTIVE.dec()
        self._set_state(AgentState.RESTARTING)
        _metrics.AGENTS_TOTAL.labels(transition="restart").inc()

        # Memory is kept, so the conversation carries on after the restart.
        self._llm = None
        self._set_state(AgentState.STOPPED)

        self._llm = _build_llm_client(self.config)
        self._set_state(AgentState.RUNNING)
        _metrics.AGENTS_ACTIVE.inc()
        log.info("Agent restarted", agent_id=self.agent_id)

    # ── Health ─────────────────────────────────────────────────────

    def health_check(self) -> dict[str, Any]:
        """Run a lightweight health check and return a status dict."""
        checks: dict[str, Any] = {}

        checks["state"] = self._state.value
        checks["llm_configured"] = self._llm is not None
        checks["uptime_s"] = round(self.uptime, 2)
        checks["executions"] = self._execution_count

        if self._memory is not None:
            checks["memory_messages"] = len(self._memory.messages())
        else:
            checks["memory_messages"] = 0

        checks["tools"] = list(self._tools.keys())

        healthy = (
            self._state in (AgentState.RUNNING, AgentState.INITIALIZED) and self._llm is not None
        )
        checks["healthy"] = healthy

        self._last_health_check = time.time()
        self._last_health_status = healthy

        if not healthy and self._state == AgentState.RUNNING:
            _metrics.record_error("health_check")
            raise AgentHealthCheckError(
                self.agent_id, f"State={self._state}, llm={self._llm is not None}"
            )

        return checks

    # ── Tools ─────────────────────────────────────────────────────

    def register_tool(self, name: str, func: Callable) -> None:
        """Register a tool callable under the given name."""
        if not callable(func):
            raise AgentError(f"Tool {name!r} must be callable.")
        self._tools[name] = func
        log.debug("Tool registered", agent_id=self.agent_id, tool=name)

    def _invoke_tool(self, name: str, **kwargs: Any) -> ToolResult:
        func = self._tools.get(name)
        if func is None:
            return ToolResult(tool=name, output=f"Tool {name!r} not found.", success=False)
        try:
            result = func(**kwargs)
            if inspect.isawaitable(result):
                result = asyncio.get_event_loop().run_until_complete(result)
            return ToolResult(tool=name, output=str(result), success=True)
        except Exception as exc:
            log.error("Tool invocation failed", tool=name, error=str(exc))
            _metrics.record_error("tool")
            return ToolResult(tool=name, output=f"Error: {exc}", success=False)

    # ── Execution ─────────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type(LLMResponseError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        reraise=True,
    )
    def run(self, user_input: str, **kwargs: Any) -> str:
        """Send ``user_input`` to the LLM and return the response.

        If the agent has memory enabled, prior messages are included
        automatically.  If the LLM response contains a JSON tool call
        (``{"tool": "...", "args": {...}}``), the tool is invoked and the
        result is fed back into the LLM — repeatedly, up to
        :data:`MAX_TOOL_ROUNDS` times — until it answers.
        """
        if self._state != AgentState.RUNNING:
            raise AgentNotRunningError(self.agent_id)

        # Add user message to memory
        if self._memory is not None:
            self._memory.add(Message(role="user", content=user_input))

        messages = (
            self._memory.to_llm_messages()
            if self._memory
            else [
                {"role": "system", "content": self.config.system_prompt},
                {"role": "user", "content": user_input},
            ]
        )

        with _metrics.track_execution(self.agent_id):
            try:
                response = self._llm.chat(messages, **kwargs)  # type: ignore[union-attr]
            except Exception:
                _metrics.record_error("llm")
                self._set_state(AgentState.ERROR)
                raise

        # Feed tool results back until the model answers. Bounded, so a model
        # that keeps asking for tools can't spin forever; after the last round
        # its reply is returned as-is.
        tool_result = self._maybe_parse_tool_call(response)
        rounds = 0
        while tool_result is not None and rounds < MAX_TOOL_ROUNDS:
            rounds += 1
            tool_msg = Message(
                role="tool",
                content=tool_result.output,
                tool_name=tool_result.tool,
            )
            if self._memory is not None:
                # Keep the assistant's tool call in the transcript so the
                # follow-up reads as a coherent conversation.
                self._memory.add(Message(role="assistant", content=response))
                self._memory.add(tool_msg)
                messages = self._memory.to_llm_messages()
            else:
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": f"Tool result: {tool_result.output}"})

            try:
                response = self._llm.chat(messages, **kwargs)  # type: ignore[union-attr]
            except Exception as exc:
                _metrics.record_error("llm")
                raise LLMResponseError(f"LLM error during tool follow-up: {exc}") from exc
            tool_result = self._maybe_parse_tool_call(response)

        # Store assistant response
        if self._memory is not None:
            self._memory.add(Message(role="assistant", content=response))

        self._last_response = response
        self._execution_count += 1
        return response

    def _maybe_parse_tool_call(self, text: str) -> ToolResult | None:
        """Attempt to parse a JSON tool call from the LLM response.

        The LLM may emit a fenced JSON block containing
        ``{"tool": "<name>", "args": {...}}``.  This is a lightweight
        convention — for function-calling support, use the provider's
        native function-calling API directly.
        """
        import re

        # Look for ```json ... ``` blocks or raw JSON
        pattern = r"```json\s*(\{.*?\})\s*```"
        match = re.search(pattern, text, re.DOTALL)
        if not match:
            # Try raw JSON
            stripped = text.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    payload = json.loads(stripped)
                except json.JSONDecodeError:
                    return None
            else:
                return None
        else:
            try:
                payload = json.loads(match.group(1))
            except json.JSONDecodeError:
                return None

        if "tool" not in payload:
            return None

        tool_name = payload["tool"]
        tool_args = payload.get("args", payload.get("arguments", {}))
        log.info("Tool call detected", tool=tool_name, args=tool_args)
        return self._invoke_tool(tool_name, **tool_args)

    # ── Internal ───────────────────────────────────────────────────

    def _set_state(self, new_state: AgentState) -> None:
        old_state = self._state
        self._state = new_state

        # Update metrics gauge
        _metrics.AGENT_STATE.labels(
            agent_id=self.agent_id,
            state=old_state.value,
        ).set(0)
        _metrics.AGENT_STATE.labels(
            agent_id=self.agent_id,
            state=new_state.value,
        ).set(1)

        log.debug(
            "State transition",
            agent_id=self.agent_id,
            old=old_state.value,
            new=new_state.value,
        )

    def __repr__(self) -> str:
        return (
            f"Agent(id={self.agent_id!r}, name={self.config.name!r}, "
            f"state={self._state.value}, provider={self.config.llm.provider.value})"
        )


__all__ = [
    "Agent",
    "AgentState",
    "Message",
    "ConversationMemory",
    "ToolResult",
    "ToolFunc",
    "LLMClient",
    "OpenAIClient",
    "AnthropicClient",
    "GoogleClient",
]
