"""AgntSpark Core — Agent runtime engine for the AgntSpark hosting platform.

Agent lifecycle management, multi-provider LLM integration, Docker container
deployment, CPU-based auto-scaling helpers, and multi-agent orchestration.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from .agent import (
    Agent,
    AnthropicClient,
    ConversationMemory,
    GoogleClient,
    LLMClient,
    Message,
    OpenAIClient,
    ToolResult,
)
from .config import (
    AgentConfig,
    AgentState,
    ConfigLoader,
    LLMConfig,
    LLMProvider,
    MemoryConfig,
    OrchestrationMode,
    ResourceLimits,
    RuntimeSettings,
    ToolConfig,
)
from .exceptions import (
    AgentAlreadyRunningError,
    AgentError,
    AgentHealthCheckError,
    AgentNotInitializedError,
    AgentNotRunningError,
    AgentTimeoutError,
    AgntSparkError,
    AuthenticationError,
    AuthError,
    AuthorisationError,
    ConfigError,
    ConfigFileNotFoundError,
    ContainerNotFoundError,
    ContainerStartError,
    LLMError,
    LLMProviderNotConfiguredError,
    LLMResponseError,
    LLMUnsupportedProviderError,
    OrchestrationError,
    OrchestratorPipelineError,
    RuntimeError_,
    ScalingError,
)
from .metrics import (
    AGENTS_ACTIVE,
    AGENTS_TOTAL,
    ERROR_RATE,
    LLM_LATENCY,
    PIPELINE_DURATION,
    record_error,
    set_build_info,
    track_execution,
    track_llm_call,
    track_pipeline,
)
from .metrics import (
    export as export_metrics,
)
from .orchestrator import (
    AgentOrchestrator,
    PipelineResult,
    PipelineStep,
    SharedContext,
)
from .runtime import AgentRuntime, ContainerInfo, DeploymentStatus

try:
    __version__ = _pkg_version("agntspark-core")
except PackageNotFoundError:  # pragma: no cover — not installed as a package
    __version__ = "1.0.0"

__author__ = "AgntSpark LLC"
__email__ = "dev@agntspark.com"
__license__ = "MIT"

# Populate build info for Prometheus
set_build_info(__version__, "main", "2026-01-01")

__all__ = [
    # Version
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    # Config
    "AgentConfig",
    "AgentState",
    "LLMConfig",
    "LLMProvider",
    "MemoryConfig",
    "OrchestrationMode",
    "ResourceLimits",
    "RuntimeSettings",
    "ToolConfig",
    "ConfigLoader",
    # Exceptions
    "AgntSparkError",
    "AgentError",
    "AgentAlreadyRunningError",
    "AgentHealthCheckError",
    "AgentNotInitializedError",
    "AgentNotRunningError",
    "AgentTimeoutError",
    "AuthError",
    "AuthenticationError",
    "AuthorisationError",
    "ConfigError",
    "ConfigFileNotFoundError",
    "ContainerNotFoundError",
    "ContainerStartError",
    "LLMError",
    "LLMProviderNotConfiguredError",
    "LLMResponseError",
    "LLMUnsupportedProviderError",
    "OrchestrationError",
    "OrchestratorPipelineError",
    "RuntimeError_",
    "ScalingError",
    # Agent
    "Agent",
    "AnthropicClient",
    "ConversationMemory",
    "GoogleClient",
    "LLMClient",
    "Message",
    "OpenAIClient",
    "ToolResult",
    # Runtime
    "AgentRuntime",
    "ContainerInfo",
    "DeploymentStatus",
    # Orchestrator
    "AgentOrchestrator",
    "PipelineResult",
    "PipelineStep",
    "SharedContext",
    # Metrics
    "AGENTS_ACTIVE",
    "AGENTS_TOTAL",
    "ERROR_RATE",
    "LLM_LATENCY",
    "PIPELINE_DURATION",
    "export_metrics",
    "record_error",
    "set_build_info",
    "track_execution",
    "track_llm_call",
    "track_pipeline",
]
