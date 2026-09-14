"""Agent containers run with reduced privileges, and scaled-up replicas inherit
the first replica's environment (including secrets) and resource limits."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agntspark_core.config import AgentConfig, LLMConfig, LLMProvider, RuntimeSettings
from agntspark_core.runtime import AgentRuntime


def _container(
    container_id: str,
    *,
    env: list[str] | None = None,
    memory: int | None = None,
    cpu_quota: int | None = None,
) -> MagicMock:
    container = MagicMock()
    container.id = container_id + "0" * (64 - len(container_id))
    container.name = f"agntspark-hard-{container_id}"
    container.status = "running"
    container.image.tags = ["agntspark/agent-runtime:latest"]
    container.attrs = {
        "NetworkSettings": {"Networks": {"agntspark-net": {"IPAddress": "10.89.0.9"}}},
        "Config": {
            "Env": env or [],
            "Labels": {"agntspark.agent_id": "hard", "agntspark.name": "Hardened"},
        },
        "HostConfig": {"Memory": memory, "CpuQuota": cpu_quota},
    }
    return container


@pytest.fixture
def mock_docker() -> MagicMock:
    return MagicMock()


@pytest.fixture
def runtime(mock_docker: MagicMock) -> AgentRuntime:
    return AgentRuntime(settings=RuntimeSettings(auth_enabled=False), docker_client=mock_docker)


@pytest.fixture
def agent_config() -> AgentConfig:
    return AgentConfig(
        name="Hardened",
        agent_id="hard",
        llm=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o"),
    )


def test_deploy_drops_privileges(
    runtime: AgentRuntime, mock_docker: MagicMock, agent_config: AgentConfig
) -> None:
    mock_docker.containers.run.return_value = _container("aaa")

    runtime.deploy(agent_config)

    kwargs = mock_docker.containers.run.call_args.kwargs
    assert kwargs["cap_drop"] == ["ALL"]
    assert "NET_RAW" not in kwargs["cap_add"]
    assert "NET_BIND_SERVICE" in kwargs["cap_add"]
    assert kwargs["security_opt"] == ["no-new-privileges:true"]
    assert kwargs["pids_limit"] == AgentRuntime.AGENT_PIDS_LIMIT
    assert kwargs["memswap_limit"] == kwargs["mem_limit"]


def test_scaled_replica_copies_env_limits_and_hardening(
    runtime: AgentRuntime, mock_docker: MagicMock, agent_config: AgentConfig
) -> None:
    first = _container(
        "aaa", env=["AGENT_ID=hard", "OPENAI_API_KEY=sk-test"], memory=268_435_456, cpu_quota=50_000
    )
    mock_docker.containers.run.side_effect = [first, _container("bbb")]
    mock_docker.containers.get.return_value = first

    runtime.deploy(agent_config)
    runtime.scale("hard", "up", 1)

    kwargs = mock_docker.containers.run.call_args.kwargs
    assert kwargs["environment"] == ["AGENT_ID=hard", "OPENAI_API_KEY=sk-test"]
    assert kwargs["mem_limit"] == 268_435_456
    assert kwargs["memswap_limit"] == 268_435_456
    assert kwargs["cpu_quota"] == 50_000
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["labels"]["agntspark.name"] == "Hardened"
