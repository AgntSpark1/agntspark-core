"""Configuration management for AgntSpark Core.

Provides Pydantic models for every configuration surface, environment-variable
parsing, and YAML config-file loading with deep-merge semantics.
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Enums ─────────────────────────────────────────────────────────────


class LLMProvider(str, Enum):
    """Supported LLM backends."""

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"

    @classmethod
    def from_str(cls, value: str) -> LLMProvider:
        try:
            return cls(value.lower().strip())
        except ValueError as exc:
            raise ValueError(
                f"Unknown LLM provider {value!r}. Supported: {[p.value for p in cls]}"
            ) from exc

    @classmethod
    def for_model(cls, model: str) -> LLMProvider:
        """Best guess at the provider serving ``model`` (``claude-*`` → Anthropic, …).

        Anything unrecognised is treated as OpenAI-compatible, which also covers
        self-hosted endpoints reached through ``LLMConfig.base_url``.
        """
        name = model.lower().strip()
        if name.startswith("claude"):
            return cls.ANTHROPIC
        if name.startswith(("gemini", "models/gemini")):
            return cls.GOOGLE
        return cls.OPENAI


class AgentState(str, Enum):
    """Lifecycle states an agent can occupy."""

    CREATED = "created"
    INITIALIZED = "initialized"
    RUNNING = "running"
    STOPPED = "stopped"
    ERROR = "error"
    RESTARTING = "restarting"


class OrchestrationMode(str, Enum):
    """How agents are arranged in a pipeline."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONVERSATIONAL = "conversational"


# ── Pydantic sub-models ──────────────────────────────────────────────


class LLMConfig(BaseModel):
    """Per-agent LLM configuration."""

    provider: LLMProvider = LLMProvider.OPENAI
    model: str = "gpt-4o"
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(4096, gt=0)
    top_p: float = Field(1.0, ge=0.0, le=1.0)
    api_key_env: str | None = Field(
        None,
        description="Name of the environment variable holding the API key.",
    )
    base_url: str | None = Field(
        None,
        description="Custom base URL for OpenAI-compatible endpoints.",
    )
    timeout: float = Field(120.0, gt=0)

    @property
    def api_key(self) -> str | None:
        if self.api_key_env:
            return os.environ.get(self.api_key_env)
        # fall back to conventional env-var names
        fallback = {
            LLMProvider.OPENAI: "OPENAI_API_KEY",
            LLMProvider.ANTHROPIC: "ANTHROPIC_API_KEY",
            LLMProvider.GOOGLE: "GOOGLE_API_KEY",
        }
        return os.environ.get(fallback[self.provider])


class MemoryConfig(BaseModel):
    """Agent memory / conversation history settings.

    ``Agent`` reads ``enabled`` and ``max_history`` only.  ``backend``,
    ``redis_url``, and ``ttl_seconds`` are retained for config-file
    compatibility and are not used by the in-process conversation buffer.
    """

    enabled: bool = True
    backend: str = "redis"
    redis_url: str = "redis://localhost:6379/0"
    max_history: int = Field(50, gt=0, description="Maximum messages to retain.")
    ttl_seconds: int = Field(3600, gt=0, description="TTL for memory entries.")

    model_config = SettingsConfigDict(env_prefix="AGNTSPARK_MEMORY_")


class ToolConfig(BaseModel):
    """Declarative definition of a tool an agent can call."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class ResourceLimits(BaseModel):
    """Compute limits for a single agent container."""

    cpu_limit: str = "1.0"
    memory_limit: str = "512m"
    cpu_request: str = "0.5"
    memory_request: str = "256m"
    gpu: bool = False
    gpu_count: int = 0


class AgentConfig(BaseModel):
    """Full configuration for a single agent instance."""

    name: str
    agent_id: str | None = None
    system_prompt: str = "You are a helpful AI assistant."
    llm: LLMConfig = Field(default_factory=LLMConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    tools: list[ToolConfig] = Field(default_factory=list)
    resources: ResourceLimits = Field(default_factory=ResourceLimits)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def name_must_be_nonempty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Agent name must not be empty.")
        return v.strip()

    @model_validator(mode="after")
    def _assign_id_if_missing(self) -> AgentConfig:
        if not self.agent_id:
            self.agent_id = self.name.lower().replace(" ", "-").replace("_", "-")
        return self


# ── Top-level settings ────────────────────────────────────────────────


class RuntimeSettings(BaseSettings):
    """Global runtime settings, populated from the environment.

    Prefix: ``AGNTSPARK_`` — e.g. ``AGNTSPARK_DOCKER_SOCKET``.

    ``AgentRuntime`` reads ``docker_socket``, ``docker_image``,
    ``docker_network``, ``auto_scale``, ``min_replicas``, ``max_replicas``,
    and ``scale_target_cpu``.  The Kubernetes, auth, metrics-port, and
    health-check interval fields are stored here and unused by the runtime
    and by the contract server.
    """

    model_config = SettingsConfigDict(
        env_prefix="AGNTSPARK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    docker_socket: str = "unix:///var/run/docker.sock"
    docker_image: str = "agntspark/agent-runtime:latest"
    docker_network: str = "agntspark-net"
    # Present on the settings object; AgentRuntime does not read these.
    kubernetes_namespace: str = "agntspark"
    kubernetes_config_path: str | None = None
    orchestration_mode: OrchestrationMode = OrchestrationMode.SEQUENTIAL
    health_check_interval: int = 30
    health_check_timeout: int = 10
    auto_scale: bool = True
    min_replicas: int = 1
    max_replicas: int = 10
    scale_target_cpu: float = 0.75
    metrics_port: int = 9090
    auth_enabled: bool = True
    auth_api_keys: str = ""
    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, v: str) -> str:
        return v.upper()


# ── YAML config loader ────────────────────────────────────────────────


class ConfigLoader:
    """Load and merge configuration from YAML files and environment."""

    DEFAULT_SEARCH_PATHS = [
        "agntspark.yaml",
        "agntspark.yml",
        "config.yaml",
        "agntspark/config.yaml",
    ]

    @classmethod
    def load_yaml(cls, path: str | Path) -> dict[str, Any]:
        """Load a YAML file and return it as a dict.

        Raises:
            ConfigFileNotFoundError: If the file does not exist.
            ConfigError: If the file contains invalid YAML.
        """
        from .exceptions import ConfigError, ConfigFileNotFoundError

        p = Path(path)
        if not p.is_file():
            raise ConfigFileNotFoundError(str(p))
        try:
            with p.open() as fh:
                data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {p}: {exc}") from exc
        return data or {}

    @classmethod
    def load_agent_config(cls, path: str | Path) -> AgentConfig:
        """Load a single agent config from YAML."""
        data = cls.load_yaml(path)
        if "agents" in data and isinstance(data["agents"], list) and data["agents"]:
            data = data["agents"][0]
        return AgentConfig(**data)

    @classmethod
    def load_agent_configs(cls, path: str | Path) -> list[AgentConfig]:
        """Load multiple agent configs from a YAML file."""
        from .exceptions import ConfigError

        data = cls.load_yaml(path)
        if "agents" not in data:
            raise ConfigError("Config file must contain an 'agents' key.")
        agents_list = data["agents"]
        if not isinstance(agents_list, list):
            raise ConfigError("'agents' must be a list.")
        return [AgentConfig(**a) for a in agents_list]

    @classmethod
    def discover(cls) -> dict[str, Any] | None:
        """Search default paths for a config file and load it."""
        for candidate in cls.DEFAULT_SEARCH_PATHS:
            if Path(candidate).is_file():
                return cls.load_yaml(candidate)
        return None


__all__ = [
    "LLMProvider",
    "AgentState",
    "OrchestrationMode",
    "LLMConfig",
    "MemoryConfig",
    "ToolConfig",
    "ResourceLimits",
    "AgentConfig",
    "RuntimeSettings",
    "ConfigLoader",
]
