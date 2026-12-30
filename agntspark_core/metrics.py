"""Prometheus metrics exporter for AgntSpark Core.

Exposes counters, gauges, and histograms covering agent lifecycle events,
LLM call latency, error rates, and resource utilisation.  ``export()``
returns the Prometheus text exposition for the process-local registry.
The CLI ``agntspark metrics`` prints that payload to stdout.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from time import perf_counter
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
)

# A single, library-wide registry so multiple imports don't create
# duplicate-collector errors when tests reload modules.
REGISTRY = CollectorRegistry()

# ── Metrics ───────────────────────────────────────────────────────────


INFO = Info(
    "agntspark",
    "AgntSpark Core build metadata",
    registry=REGISTRY,
)

AGENTS_TOTAL = Counter(
    "agntspark_agents_total",
    "Total number of agents created, by state transition",
    labelnames=("transition",),
    registry=REGISTRY,
)

AGENTS_ACTIVE = Gauge(
    "agntspark_agents_active",
    "Number of agents currently in the running state",
    registry=REGISTRY,
)

AGENT_STATE = Gauge(
    "agntspark_agent_state",
    "Current state of each agent (1 = in this state, 0 otherwise)",
    labelnames=("agent_id", "state"),
    registry=REGISTRY,
)

LLM_CALLS_TOTAL = Counter(
    "agntspark_llm_calls_total",
    "Total LLM API calls, by provider and status",
    labelnames=("provider", "status"),
    registry=REGISTRY,
)

LLM_LATENCY = Histogram(
    "agntspark_llm_latency_seconds",
    "Latency of LLM API calls in seconds",
    labelnames=("provider",),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0),
    registry=REGISTRY,
)

AGENT_EXECUTION_TIME = Histogram(
    "agntspark_agent_execution_seconds",
    "Wall-clock time for an agent to produce a response",
    labelnames=("agent_id",),
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0),
    registry=REGISTRY,
)

ERROR_RATE = Counter(
    "agntspark_errors_total",
    "Total errors, by category",
    labelnames=("category",),
    registry=REGISTRY,
)

CONTAINER_COUNT = Gauge(
    "agntspark_containers_active",
    "Number of active agent containers managed by the runtime",
    registry=REGISTRY,
)

CONTAINER_CPU = Gauge(
    "agntspark_container_cpu_percent",
    "CPU utilisation percentage per agent container",
    labelnames=("container_id",),
    registry=REGISTRY,
)

CONTAINER_MEMORY = Gauge(
    "agntspark_container_memory_mb",
    "Memory usage in MB per agent container",
    labelnames=("container_id",),
    registry=REGISTRY,
)

PIPELINE_DURATION = Histogram(
    "agntspark_pipeline_duration_seconds",
    "Total execution time of an orchestrator pipeline",
    labelnames=("mode",),
    buckets=(0.1, 0.5, 1.0, 5.0, 10.0, 30.0, 60.0, 300.0),
    registry=REGISTRY,
)


# ── Convenience decorators / context managers ─────────────────────────


def record_agent_lifecycle(transition: str) -> Callable:
    """Decorator that increments the agent lifecycle counter on call.

    Usage::

        @record_agent_lifecycle("start")
        def start_agent(self): ...
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            AGENTS_TOTAL.labels(transition=transition).inc()
            return fn(*args, **kwargs)

        return wrapper

    return decorator


@contextmanager
def track_llm_call(provider: str) -> Iterator[None]:
    """Context manager that records LLM call latency and outcome.

    Usage::

        with track_llm_call("openai") as tracker:
            ...
            tracker.success()
    """
    start = perf_counter()

    class _Tracker:
        def success(self) -> None:
            LLM_CALLS_TOTAL.labels(provider=provider, status="success").inc()

        def failure(self) -> None:
            LLM_CALLS_TOTAL.labels(provider=provider, status="error").inc()

    tracker = _Tracker()
    try:
        yield tracker
    finally:
        LLM_LATENCY.labels(provider=provider).observe(perf_counter() - start)


@contextmanager
def track_execution(agent_id: str) -> Iterator[None]:
    """Context manager for measuring total agent execution time."""
    start = perf_counter()
    try:
        yield
    finally:
        AGENT_EXECUTION_TIME.labels(agent_id=agent_id).observe(perf_counter() - start)


@contextmanager
def track_pipeline(mode: str) -> Iterator[None]:
    """Context manager for measuring total pipeline duration."""
    start = perf_counter()
    try:
        yield
    finally:
        PIPELINE_DURATION.labels(mode=mode).observe(perf_counter() - start)


def record_error(category: str) -> None:
    """Record an error under a specific category."""
    ERROR_RATE.labels(category=category).inc()


def set_build_info(version: str, commit: str, build_date: str) -> None:
    """Populate the build info metric."""
    INFO.info(
        {
            "version": version,
            "commit": commit,
            "build_date": build_date,
        }
    )


def export() -> bytes:
    """Return the full Prometheus exposition for the current registry."""
    return generate_latest(REGISTRY)


__all__ = [
    "REGISTRY",
    "AGENTS_TOTAL",
    "AGENTS_ACTIVE",
    "AGENT_STATE",
    "LLM_CALLS_TOTAL",
    "LLM_LATENCY",
    "AGENT_EXECUTION_TIME",
    "ERROR_RATE",
    "CONTAINER_COUNT",
    "CONTAINER_CPU",
    "CONTAINER_MEMORY",
    "PIPELINE_DURATION",
    "record_agent_lifecycle",
    "track_llm_call",
    "track_execution",
    "track_pipeline",
    "record_error",
    "set_build_info",
    "export",
]
