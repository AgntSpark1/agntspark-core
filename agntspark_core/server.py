"""HTTP server every hosted agent runs — AgntSpark runtime contract v1.

The platform starts agent containers from ``agntspark/agent-runtime`` (or an
image built on top of it) and routes ``https://<slug>.run.agntspark.com`` to
``$PORT`` (default 8080) inside them. This module answers there::

    GET  /         {"agent_id", "name", "provider", "model", "template", "tools", "contract"}
    GET  /health   200 {"status": "ok", ...} once the agent can serve requests,
                   503 {"status": "unconfigured", "error": {...}} otherwise
                   (typically a missing LLM API key)
    POST /invoke   {"input": "...", "session_id": "..."?}
                   → 200 {"output": "...", "session_id": "...", "agent_id": "..."}

Errors are always ``{"error": {"code": "...", "message": "..."}}``: 400 invalid
request, 502 the LLM provider failed, 503 not configured, 500 anything else.
Omitting ``session_id`` starts a new conversation; pass the returned one back
to continue it.

Configuration comes from the environment the platform injects (``AGENT_ID``,
``AGENT_NAME``, ``SYSTEM_PROMPT``, ``LLM_PROVIDER``, ``LLM_MODEL`` and provider
keys such as ``OPENAI_API_KEY``), layered over an optional template directory
(``AGNTSPARK_TEMPLATE_DIR``) holding ``agent.yaml`` and the modules its tools
point at. Needs the ``server`` and ``llm`` extras.
"""

from __future__ import annotations

import importlib.util
import os
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from tenacity import stop_after_attempt

from . import agent as agent_module
from .agent import Agent
from .config import AgentConfig, LLMConfig, LLMProvider, MemoryConfig
from .exceptions import AgntSparkError, ConfigError, LLMError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

    from .agent import Message

CONTRACT_VERSION = "v1"
DEFAULT_SYSTEM_PROMPT = "You are a helpful AI assistant."

log = structlog.get_logger(__name__)


# ── Settings ─────────────────────────────────────────────────────────


@dataclass
class ToolSpec:
    name: str
    func: Callable[..., Any]
    description: str = ""
    parameters: dict[str, str] = field(default_factory=dict)


@dataclass
class ServerSettings:
    agent_id: str
    name: str
    system_prompt: str
    provider: LLMProvider
    model: str
    temperature: float = 0.7
    max_tokens: int = 4096
    max_history: int = 50
    max_sessions: int = 200
    template: str | None = None
    tools: list[ToolSpec] = field(default_factory=list)

    def agent_config(self) -> AgentConfig:
        return AgentConfig(
            name=self.name,
            agent_id=self.agent_id,
            system_prompt=_with_tool_instructions(self.system_prompt, self.tools),
            llm=LLMConfig(
                provider=self.provider,
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            ),
            memory=MemoryConfig(enabled=True, max_history=self.max_history),
        )


def load_settings(environ: Mapping[str, str] | None = None) -> ServerSettings:
    """Resolve settings: platform environment first, then the template, then defaults.

    ``SYSTEM_PROMPT`` only overrides the template when non-empty, and an
    explicit ``LLM_MODEL`` without ``LLM_PROVIDER`` infers the provider from
    the model name rather than inheriting the template's.
    """
    env = os.environ if environ is None else environ

    manifest: dict[str, Any] = {}
    tools: list[ToolSpec] = []
    template_dir = env.get("AGNTSPARK_TEMPLATE_DIR")
    if template_dir:
        manifest, tools = load_template(Path(template_dir))
    llm = manifest.get("llm") or {}

    name = env.get("AGENT_NAME") or manifest.get("name") or "agent"
    model = env.get("LLM_MODEL") or llm.get("model") or "gpt-4o"
    provider_name = env.get("LLM_PROVIDER") or (
        None if env.get("LLM_MODEL") else llm.get("provider")
    )
    provider = (
        LLMProvider.from_str(provider_name) if provider_name else LLMProvider.for_model(model)
    )

    return ServerSettings(
        agent_id=env.get("AGENT_ID") or name,
        name=name,
        system_prompt=env.get("SYSTEM_PROMPT")
        or manifest.get("system_prompt")
        or DEFAULT_SYSTEM_PROMPT,
        provider=provider,
        model=model,
        temperature=float(llm.get("temperature", 0.7)),
        max_tokens=int(llm.get("max_tokens", 4096)),
        max_history=int(env.get("AGNTSPARK_MAX_HISTORY", "50")),
        max_sessions=int(env.get("AGNTSPARK_MAX_SESSIONS", "200")),
        template=manifest.get("name") if template_dir else None,
        tools=tools,
    )


def load_template(template_dir: Path) -> tuple[dict[str, Any], list[ToolSpec]]:
    """Read ``agent.yaml`` and resolve each tool's ``handler: module:function``."""
    manifest_path = template_dir / "agent.yaml"
    try:
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"Cannot read template manifest {manifest_path}: {exc}") from exc

    modules: dict[str, ModuleType] = {}
    tools: list[ToolSpec] = []
    for entry in manifest.get("tools") or []:
        tool_name = str(entry.get("name", ""))
        handler = str(entry.get("handler", ""))
        module_name, sep, func_name = handler.partition(":")
        if not (sep and module_name.isidentifier() and func_name.isidentifier()):
            raise ConfigError(
                f"Tool {tool_name!r}: handler must look like 'module:function', got {handler!r}"
            )
        if module_name not in modules:
            modules[module_name] = _load_module(template_dir, module_name)
        func = getattr(modules[module_name], func_name, None)
        if not callable(func):
            raise ConfigError(f"Tool {tool_name!r}: {handler!r} is not a function")
        tools.append(
            ToolSpec(
                name=tool_name,
                func=func,
                description=str(entry.get("description", "")),
                parameters={str(k): str(v) for k, v in (entry.get("parameters") or {}).items()},
            )
        )
    return manifest, tools


def _load_module(template_dir: Path, module_name: str) -> ModuleType:
    path = template_dir / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(f"agntspark_template_{module_name}", path)
    if not path.is_file() or spec is None or spec.loader is None:
        raise ConfigError(f"Template module {path} not found")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _with_tool_instructions(system_prompt: str, tools: list[ToolSpec]) -> str:
    """Teach the model the JSON tool-call convention ``Agent.run`` parses."""
    if not tools:
        return system_prompt
    lines = [system_prompt.rstrip(), "", "## Tools", "", "You can call these tools:"]
    for tool in tools:
        signature = f"{tool.name}({', '.join(tool.parameters)})"
        lines.append(f"- {signature}: {tool.description}" if tool.description else f"- {signature}")
        lines.extend(f"    - {param}: {desc}" for param, desc in tool.parameters.items())
    lines += [
        "",
        "To call a tool, reply with only a JSON code block and nothing else, for example:",
        '```json\n{"tool": "tool_name", "args": {"param": "value"}}\n```',
        "You will then receive the tool's result; use it to answer the user.",
    ]
    return "\n".join(lines)


# ── Sessions ─────────────────────────────────────────────────────────


class _Session:
    def __init__(self, agent: Agent) -> None:
        self.agent = agent
        self.lock = threading.Lock()


class AgentService:
    """One ``Agent`` per conversation, LRU-bounded.

    Thread-safe: FastAPI runs the sync endpoints below in a thread pool, and
    concurrent requests for the same session are serialised.
    """

    def __init__(self, settings: ServerSettings) -> None:
        self.settings = settings
        self._sessions: OrderedDict[str, _Session] = OrderedDict()
        self._lock = threading.Lock()
        self.config_error = self._check_config()

    def _check_config(self) -> AgntSparkError | None:
        try:
            agent_module._build_llm_client(self.settings.agent_config())
        except AgntSparkError as exc:
            return exc
        except ImportError as exc:
            return AgntSparkError(str(exc), code="LLM_PROVIDER_NOT_INSTALLED")
        return None

    def invoke(self, text: str, session_id: str) -> str:
        session = self._session(session_id)
        with session.lock:
            try:
                # One attempt per request: a failed call leaves the Agent in
                # ERROR, so Agent.run's own retry could never succeed, and the
                # caller is better placed to decide whether to retry.
                run_once = Agent.run.retry_with(stop=stop_after_attempt(1))  # type: ignore[attr-defined]
                return str(
                    run_once(
                        session.agent,
                        text,
                        temperature=self.settings.temperature,
                        max_tokens=self.settings.max_tokens,
                    )
                )
            except Exception:
                session.agent = self._recover(session.agent)
                raise

    def _session(self, session_id: str) -> _Session:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is not None:
                self._sessions.move_to_end(session_id)
                return session
            session = _Session(self._new_agent())
            self._sessions[session_id] = session
            while len(self._sessions) > self.settings.max_sessions:
                _, evicted = self._sessions.popitem(last=False)
                if evicted.agent.is_running:
                    evicted.agent.stop()
            return session

    def _new_agent(self, history: list[Message] | None = None) -> Agent:
        agent = Agent(
            self.settings.agent_config(),
            tools={tool.name: tool.func for tool in self.settings.tools},
        )
        agent.init()
        agent.start()
        if history and agent.memory is not None:
            for message in history:
                agent.memory.add(message)
        return agent

    def _recover(self, failed: Agent) -> Agent:
        """Fresh agent carrying the conversation so far, minus the failed turn."""
        history = [
            m for m in (failed.memory.messages() if failed.memory else []) if m.role != "system"
        ]
        if history and history[-1].role == "user":
            history.pop()
        return self._new_agent(history)


# ── HTTP ─────────────────────────────────────────────────────────────


class InvokeRequest(BaseModel):
    input: str = Field(min_length=1, max_length=100_000)
    session_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")


class InvokeResponse(BaseModel):
    output: str
    session_id: str
    agent_id: str


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: ServerSettings | None = None) -> FastAPI:
    service = AgentService(settings or load_settings())
    app = FastAPI(
        title=f"AgntSpark agent: {service.settings.name}",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.agent_service = service
    if service.config_error is not None:
        log.warning(
            "Agent is not configured; /invoke will return 503",
            agent_id=service.settings.agent_id,
            reason=service.config_error.message,
        )

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        message = first.get("msg", "Invalid request body.")
        return _error(400, "INVALID_REQUEST", f"{where}: {message}" if where else message)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error("Unhandled error", error=str(exc))
        return _error(500, "INTERNAL_ERROR", "The agent hit an unexpected error.")

    @app.get("/")
    def info() -> dict[str, Any]:
        s = service.settings
        return {
            "agent_id": s.agent_id,
            "name": s.name,
            "provider": s.provider.value,
            "model": s.model,
            "template": s.template,
            "tools": [tool.name for tool in s.tools],
            "contract": CONTRACT_VERSION,
        }

    @app.get("/health")
    def health() -> JSONResponse:
        err = service.config_error
        if err is not None:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "unconfigured",
                    "contract": CONTRACT_VERSION,
                    "error": {"code": err.code, "message": err.message},
                },
            )
        return JSONResponse(
            content={
                "status": "ok",
                "contract": CONTRACT_VERSION,
                "agent_id": service.settings.agent_id,
            }
        )

    @app.post("/invoke", response_model=InvokeResponse)
    def invoke(body: InvokeRequest) -> InvokeResponse | JSONResponse:
        err = service.config_error
        if err is not None:
            return _error(503, err.code, err.message)

        session_id = body.session_id or uuid.uuid4().hex
        try:
            output = service.invoke(body.input, session_id)
        except LLMError as exc:
            log.warning("LLM call failed", agent_id=service.settings.agent_id, error=exc.message)
            return _error(502, exc.code, exc.message)
        except AgntSparkError as exc:
            log.error("Invocation failed", agent_id=service.settings.agent_id, error=exc.message)
            return _error(500, exc.code, exc.message)
        return InvokeResponse(
            output=output, session_id=session_id, agent_id=service.settings.agent_id
        )

    return app


def serve(host: str = "0.0.0.0", port: int | None = None) -> None:
    """Run the contract server (``python -m agntspark_core serve``)."""
    import uvicorn

    uvicorn.run(
        create_app(),
        host=host,
        port=port or int(os.environ.get("PORT", "8080")),
        log_level=os.environ.get("AGNTSPARK_LOG_LEVEL", "info").lower(),
    )


__all__ = [
    "CONTRACT_VERSION",
    "AgentService",
    "ServerSettings",
    "ToolSpec",
    "create_app",
    "load_settings",
    "load_template",
    "serve",
]
