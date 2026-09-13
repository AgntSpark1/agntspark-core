"""Tests for AgentRuntime — Docker-backed deploy/logs/scale/reconcile.

Uses a MagicMock in place of the real docker-py client (docker-py is not a
test dependency, and these tests should not require a live Docker daemon).
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from agntspark_core.config import AgentConfig, LLMConfig, LLMProvider, RuntimeSettings
from agntspark_core.exceptions import ContainerNotFoundError, ScalingError
from agntspark_core.runtime import AgentRuntime, DeploymentStatus


def _make_mock_container(container_id: str, name: str, agent_id: str, replica: str = "0"):
    container = MagicMock()
    container.id = container_id + "0" * (64 - len(container_id))
    container.name = name
    container.status = "running"
    container.image.tags = ["agntspark/agent-runtime:latest"]
    container.labels = {
        "agntspark.agent_id": agent_id,
        "agntspark.name": agent_id,
        "agntspark.replica": replica,
    }
    container.attrs = {"NetworkSettings": {"IPAddress": "172.17.0.2", "Ports": {}}}
    container.reload.return_value = None
    container.logs.return_value = (
        b"2026-01-01T00:00:00.000000000Z first line\n2026-01-01T00:00:01.000000000Z second line\n"
    )
    return container


@pytest.fixture
def mock_docker() -> MagicMock:
    return MagicMock()


@pytest.fixture
def runtime(mock_docker: MagicMock) -> AgentRuntime:
    settings = RuntimeSettings(auth_enabled=False)
    return AgentRuntime(settings=settings, docker_client=mock_docker)


@pytest.fixture
def agent_config() -> AgentConfig:
    return AgentConfig(
        name="test-agent",
        agent_id="test-agent",
        llm=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o"),
    )


class TestDeploy:
    def test_deploy_uses_default_image(self, runtime, mock_docker, agent_config) -> None:
        container = _make_mock_container("abc123", "agntspark-test-agent-0", "test-agent")
        mock_docker.containers.run.return_value = container

        result = runtime.deploy(agent_config)

        assert len(result) == 1
        assert (
            mock_docker.containers.run.call_args.kwargs["image"] == "agntspark/agent-runtime:latest"
        )

    def test_deploy_uses_custom_image_override(self, runtime, mock_docker, agent_config) -> None:
        container = _make_mock_container("def456", "agntspark-test-agent-0", "test-agent")
        mock_docker.containers.run.return_value = container

        runtime.deploy(agent_config, image="ghcr.io/myorg/my-agent:1.0")

        assert mock_docker.containers.run.call_args.kwargs["image"] == "ghcr.io/myorg/my-agent:1.0"

    def test_deploy_rejects_zero_replicas(self, runtime, agent_config) -> None:
        with pytest.raises(ScalingError):
            runtime.deploy(agent_config, replicas=0)

    def test_ip_address_read_from_user_defined_network(
        self, runtime, mock_docker, agent_config
    ) -> None:
        # Docker leaves the top-level IPAddress empty for user-defined networks.
        container = _make_mock_container("fed789", "agntspark-test-agent-0", "test-agent")
        container.attrs = {
            "NetworkSettings": {
                "IPAddress": "",
                "Ports": {},
                "Networks": {
                    "bridge": {"IPAddress": ""},
                    runtime.settings.docker_network: {"IPAddress": "172.20.0.7"},
                },
            }
        }
        mock_docker.containers.run.return_value = container

        [info] = runtime.deploy(agent_config)

        assert info.ip_address == "172.20.0.7"


class TestLogs:
    def test_get_logs_parses_docker_timestamped_lines(
        self, runtime, mock_docker, agent_config
    ) -> None:
        container = _make_mock_container("abc123", "agntspark-test-agent-0", "test-agent")
        mock_docker.containers.run.return_value = container
        runtime.deploy(agent_config)
        mock_docker.containers.get.return_value = container

        entries = runtime.get_logs("test-agent")

        assert len(entries) == 2
        assert entries[0]["message"] == "first line"
        assert entries[1]["message"] == "second line"
        assert entries[0]["timestamp"] < entries[1]["timestamp"]

    def test_get_logs_raises_for_unknown_agent(self, runtime) -> None:
        with pytest.raises(ContainerNotFoundError):
            runtime.get_logs("nonexistent-agent")


class TestScale:
    def test_scale_up_adds_replica(self, runtime, mock_docker, agent_config) -> None:
        c0 = _make_mock_container("aaa111", "agntspark-test-agent-0", "test-agent", "0")
        c1 = _make_mock_container("bbb222", "agntspark-test-agent-1", "test-agent", "1")
        mock_docker.containers.run.side_effect = [c0, c1]

        runtime.deploy(agent_config)
        status = runtime.scale("test-agent", "up", count=1)

        assert status == DeploymentStatus.SCALED_UP
        assert len(runtime.get_containers("test-agent")) == 2

    def test_scale_down_removes_replica_but_keeps_one(
        self, runtime, mock_docker, agent_config
    ) -> None:
        c0 = _make_mock_container("aaa111", "agntspark-test-agent-0", "test-agent", "0")
        c1 = _make_mock_container("bbb222", "agntspark-test-agent-1", "test-agent", "1")
        mock_docker.containers.run.side_effect = [c0, c1]
        mock_docker.containers.get.return_value = c1

        runtime.deploy(agent_config, replicas=2)
        status = runtime.scale("test-agent", "down", count=5)  # more than available

        assert status == DeploymentStatus.SCALED_DOWN
        assert len(runtime.get_containers("test-agent")) == 1

    def test_scale_rejects_invalid_direction(self, runtime, mock_docker, agent_config) -> None:
        container = _make_mock_container("abc123", "agntspark-test-agent-0", "test-agent")
        mock_docker.containers.run.return_value = container
        runtime.deploy(agent_config)

        with pytest.raises(ScalingError):
            runtime.scale("test-agent", "sideways")

    def test_scale_rejects_unknown_agent(self, runtime) -> None:
        with pytest.raises(ScalingError):
            runtime.scale("nonexistent-agent", "up")


class TestReconcile:
    def test_reconcile_rebuilds_state_from_labels(self, runtime, mock_docker) -> None:
        container = _make_mock_container("abc123", "agntspark-orphan-agent-0", "orphan-agent")
        mock_docker.containers.list.return_value = [container]

        found = runtime.reconcile()

        assert found == 1
        containers = runtime.get_containers("orphan-agent")
        assert len(containers) == 1
        assert containers[0].agent_id == "orphan-agent"

    def test_reconcile_clears_stale_state_first(self, runtime, mock_docker, agent_config) -> None:
        stale = _make_mock_container("aaa111", "agntspark-test-agent-0", "test-agent")
        mock_docker.containers.run.return_value = stale
        runtime.deploy(agent_config)

        mock_docker.containers.list.return_value = []  # nothing live anymore
        runtime.reconcile()

        assert runtime.get_containers("test-agent") == []
