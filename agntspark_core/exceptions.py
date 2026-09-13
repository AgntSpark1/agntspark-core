"""Custom exception hierarchy for AgntSpark Core.

All exceptions inherit from :class:`AgntSparkError` so callers can catch
every library-raised error with a single ``except`` clause when needed.
"""

from __future__ import annotations

from typing import Any


class AgntSparkError(Exception):
    """Base exception for every error raised by AgntSpark Core.

    Attributes:
        message: Human-readable description of what went wrong.
        code: Machine-readable error code suitable for API responses.
        details: Optional structured payload with extra context.
    """

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "AGNTSPARK_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}" if self.message else self.code

    def to_dict(self) -> dict[str, Any]:
        """Serialise the error for JSON API responses."""
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


# ── Configuration errors ──────────────────────────────────────────────


class ConfigError(AgntSparkError):
    """Raised when configuration is missing, invalid, or cannot be loaded."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "CONFIG_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class ConfigFileNotFoundError(ConfigError):
    """Raised when a specified configuration file does not exist on disk."""

    def __init__(self, path: str) -> None:
        super().__init__(
            f"Configuration file not found: {path}",
            code="CONFIG_FILE_NOT_FOUND",
            details={"path": path},
        )


# ── Agent lifecycle errors ─────────────────────────────────────────────


class AgentError(AgntSparkError):
    """Base class for all agent-related errors."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "AGENT_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class AgentNotInitializedError(AgentError):
    """Raised when an operation is attempted before the agent is initialised."""

    def __init__(self, agent_id: str) -> None:
        super().__init__(
            f"Agent {agent_id!r} has not been initialised. Call init() first.",
            code="AGENT_NOT_INITIALIZED",
            details={"agent_id": agent_id},
        )


class AgentAlreadyRunningError(AgentError):
    """Raised when start() is called on an agent that is already running."""

    def __init__(self, agent_id: str) -> None:
        super().__init__(
            f"Agent {agent_id!r} is already running.",
            code="AGENT_ALREADY_RUNNING",
            details={"agent_id": agent_id},
        )


class AgentNotRunningError(AgentError):
    """Raised when stop() or restart() is called on a stopped agent."""

    def __init__(self, agent_id: str) -> None:
        super().__init__(
            f"Agent {agent_id!r} is not running.",
            code="AGENT_NOT_RUNNING",
            details={"agent_id": agent_id},
        )


class AgentHealthCheckError(AgentError):
    """Raised when an agent's health check fails."""

    def __init__(self, agent_id: str, reason: str) -> None:
        super().__init__(
            f"Health check failed for agent {agent_id!r}: {reason}",
            code="AGENT_HEALTH_CHECK_FAILED",
            details={"agent_id": agent_id, "reason": reason},
        )


class AgentTimeoutError(AgentError):
    """Raised when an agent operation exceeds its timeout."""

    def __init__(self, agent_id: str, timeout_s: float) -> None:
        super().__init__(
            f"Agent {agent_id!r} timed out after {timeout_s}s.",
            code="AGENT_TIMEOUT",
            details={"agent_id": agent_id, "timeout_s": timeout_s},
        )


# ── LLM provider errors ────────────────────────────────────────────────


class LLMError(AgntSparkError):
    """Base class for LLM provider errors."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "LLM_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class LLMProviderNotConfiguredError(LLMError):
    """Raised when a provider is selected but no API key is available."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"LLM provider {provider!r} is not configured. "
            f"Set the corresponding API key environment variable.",
            code="LLM_PROVIDER_NOT_CONFIGURED",
            details={"provider": provider},
        )


class LLMUnsupportedProviderError(LLMError):
    """Raised when an unknown provider string is requested."""

    def __init__(self, provider: str) -> None:
        super().__init__(
            f"Unsupported LLM provider: {provider!r}. "
            f"Supported: openai, anthropic, google.",
            code="LLM_UNSUPPORTED_PROVIDER",
            details={"provider": provider, "supported": ["openai", "anthropic", "google"]},
        )


class LLMResponseError(LLMError):
    """Raised when the provider returns a malformed or empty response."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="LLM_RESPONSE_ERROR", details=details)


# ── Runtime / container errors ────────────────────────────────────────


class RuntimeError_(AgntSparkError):  # noqa: N818 — avoid shadowing builtin
    """Base class for container-runtime errors."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "RUNTIME_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class ContainerNotFoundError(RuntimeError_):
    """Raised when a referenced container does not exist."""

    def __init__(self, container_id: str) -> None:
        super().__init__(
            f"Container {container_id!r} not found.",
            code="CONTAINER_NOT_FOUND",
            details={"container_id": container_id},
        )


class ContainerStartError(RuntimeError_):
    """Raised when a container fails to start."""

    def __init__(self, container_id: str, reason: str) -> None:
        super().__init__(
            f"Failed to start container {container_id!r}: {reason}",
            code="CONTAINER_START_FAILED",
            details={"container_id": container_id, "reason": reason},
        )


class ScalingError(RuntimeError_):
    """Raised when auto-scaling cannot satisfy a request."""

    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, code="SCALING_ERROR", details=details)


# ── Orchestration errors ───────────────────────────────────────────────


class OrchestrationError(AgntSparkError):
    """Base class for multi-agent orchestration errors."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "ORCHESTRATION_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class OrchestratorPipelineError(OrchestrationError):
    """Raised when a pipeline step fails during execution."""

    def __init__(self, step: str, reason: str) -> None:
        super().__init__(
            f"Pipeline step {step!r} failed: {reason}",
            code="PIPELINE_STEP_FAILED",
            details={"step": step, "reason": reason},
        )


# ── Authentication / authorisation errors ─────────────────────────────


class AuthError(AgntSparkError):
    """Base class for authentication and authorisation errors."""

    def __init__(
        self,
        message: str = "",
        *,
        code: str = "AUTH_ERROR",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, details=details)


class AuthenticationError(AuthError):
    """Raised when an API key is missing or invalid."""

    def __init__(self, message: str = "Authentication failed.") -> None:
        super().__init__(message, code="AUTHENTICATION_FAILED")


class AuthorisationError(AuthError):
    """Raised when an authenticated principal lacks required permissions."""

    def __init__(self, principal: str, action: str) -> None:
        super().__init__(
            f"Principal {principal!r} is not authorised to {action!r}.",
            code="AUTHORISATION_DENIED",
            details={"principal": principal, "action": action},
        )


__all__ = [
    "AgntSparkError",
    "ConfigError",
    "ConfigFileNotFoundError",
    "AgentError",
    "AgentNotInitializedError",
    "AgentAlreadyRunningError",
    "AgentNotRunningError",
    "AgentHealthCheckError",
    "AgentTimeoutError",
    "LLMError",
    "LLMProviderNotConfiguredError",
    "LLMUnsupportedProviderError",
    "LLMResponseError",
    "RuntimeError_",
    "ContainerNotFoundError",
    "ContainerStartError",
    "ScalingError",
    "OrchestrationError",
    "OrchestratorPipelineError",
    "AuthError",
    "AuthenticationError",
    "AuthorisationError",
]
