"""Agent runtime — container management, deployment, and auto-scaling.

The :class:`AgentRuntime` sits between the :class:`~agntspark_core.agent.Agent`
abstraction and the underlying container engine (Docker).  It is responsible
for:

* Starting, stopping, restarting, and removing agent containers from an
  existing image (default ``agntspark/agent-runtime:latest``).
* Polling container health and resource usage.
* Manual replica changes and CPU-based auto-scale decisions when a caller
  invokes :meth:`AgentRuntime.auto_scale`.
* Fetching container logs and rebuilding in-memory tracking from Docker labels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog

from . import metrics as _metrics
from .config import AgentConfig, RuntimeSettings
from .exceptions import (
    ContainerNotFoundError,
    ContainerStartError,
    ScalingError,
)

log = structlog.get_logger(__name__)


# ── Data classes ─────────────────────────────────────────────────────


@dataclass
class ContainerInfo:
    """Snapshot of a running agent container."""

    container_id: str
    agent_id: str
    name: str
    image: str
    status: str
    ip_address: str | None = None
    ports: dict[str, int] = field(default_factory=dict)
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    created_at: float = field(default_factory=time.time)
    restart_count: int = 0

    def is_running(self) -> bool:
        return self.status.lower() in ("running", "healthy")

    def to_dict(self) -> dict[str, Any]:
        return {
            "container_id": self.container_id,
            "agent_id": self.agent_id,
            "name": self.name,
            "image": self.image,
            "status": self.status,
            "ip_address": self.ip_address,
            "ports": self.ports,
            "cpu_percent": round(self.cpu_percent, 2),
            "memory_mb": round(self.memory_mb, 2),
            "created_at": self.created_at,
            "restart_count": self.restart_count,
        }


class DeploymentStatus(str, Enum):
    """Outcome of a deploy/scale operation."""

    DEPLOYED = "deployed"
    SCALED_UP = "scaled_up"
    SCALED_DOWN = "scaled_down"
    REMOVED = "removed"
    FAILED = "failed"


# ── Runtime ──────────────────────────────────────────────────────────


class AgentRuntime:
    """Manages agent containers via the Docker SDK.

    Parameters:
        settings: Global runtime settings.
        docker_client: Optional pre-config Docker client (for testing).
    """

    def __init__(
        self,
        settings: RuntimeSettings | None = None,
        *,
        docker_client: Any | None = None,
    ) -> None:
        self.settings = settings or RuntimeSettings()
        self._docker = docker_client
        self._containers: dict[str, list[ContainerInfo]] = {}  # agent_id → replicas
        self._scaling_cooldown: dict[str, float] = {}  # agent_id → last scale time
        self._health_failures: dict[str, int] = {}  # agent_id → consecutive failures

        log.info(
            "AgentRuntime initialised",
            docker_socket=self.settings.docker_socket,
            image=self.settings.docker_image,
        )

    # ── Lazy Docker client ────────────────────────────────────────

    def _get_docker(self) -> Any:
        if self._docker is None:
            try:
                import docker

                self._docker = docker.DockerClient(base_url=self.settings.docker_socket)
            except ImportError as exc:
                raise ImportError(
                    "Install the 'docker' package to use container runtime features."
                ) from exc
            except Exception as exc:
                raise RuntimeError(f"Failed to connect to Docker: {exc}") from exc
        return self._docker

    # ── Deployment ────────────────────────────────────────────────

    def deploy(
        self,
        config: AgentConfig,
        *,
        replicas: int = 1,
        env: dict[str, str] | None = None,
        image: str | None = None,
    ) -> list[ContainerInfo]:
        """Deploy an agent container with the specified number of replicas.

        ``image`` overrides ``self.settings.docker_image`` for this
        deployment — callers (e.g. a control plane) use this to run a
        per-agent image rather than the single global default.
        """
        if replicas < 1:
            raise ScalingError("replicas must be >= 1")

        log.info(
            "Deploying agent",
            agent_id=config.agent_id,
            name=config.name,
            replicas=replicas,
        )

        containers: list[ContainerInfo] = []
        for i in range(replicas):
            container = self._create_and_start_container(config, i, env, image)
            containers.append(container)

        self._containers[config.agent_id or config.name] = containers
        _metrics.CONTAINER_COUNT.inc(len(containers))
        _metrics.AGENTS_TOTAL.labels(transition="deploy").inc()

        log.info(
            "Deployment complete",
            agent_id=config.agent_id,
            containers=[c.container_id for c in containers],
        )
        return containers

    #: Linux capabilities agent containers keep: Docker's defaults minus the ones
    #: a hosted agent has no use for (NET_RAW for spoofing/ping, MKNOD,
    #: SYS_CHROOT, AUDIT_WRITE, SETPCAP, SETFCAP). Still enough for images that
    #: start as root and drop to a service user, such as nginx.
    AGENT_CAPABILITIES: tuple[str, ...] = (
        "CHOWN",
        "DAC_OVERRIDE",
        "FOWNER",
        "FSETID",
        "KILL",
        "SETGID",
        "SETUID",
        "NET_BIND_SERVICE",
    )
    #: Caps runaway process creation (fork bombs) per container.
    AGENT_PIDS_LIMIT = 512

    @classmethod
    def _isolation_options(cls) -> dict[str, Any]:
        """``docker run`` options applied to every agent container."""
        return {
            "cap_drop": ["ALL"],
            "cap_add": list(cls.AGENT_CAPABILITIES),
            "security_opt": ["no-new-privileges:true"],
            "pids_limit": cls.AGENT_PIDS_LIMIT,
        }

    def _create_and_start_container(
        self,
        config: AgentConfig,
        replica_idx: int,
        env: dict[str, str] | None,
        image: str | None = None,
    ) -> ContainerInfo:
        docker = self._get_docker()
        agent_id = config.agent_id or config.name
        container_name = f"agntspark-{agent_id}-{replica_idx}"

        # Build environment
        container_env = {
            "AGENT_ID": agent_id,
            "AGENT_NAME": config.name,
            "SYSTEM_PROMPT": config.system_prompt,
            "LLM_PROVIDER": config.llm.provider.value,
            "LLM_MODEL": config.llm.model,
        }
        if env:
            container_env.update(env)

        ports = {"8080/tcp": None}  # dynamic port

        try:
            container = docker.containers.run(
                image=image or self.settings.docker_image,
                name=container_name,
                environment=container_env,
                network=self.settings.docker_network,
                detach=True,
                ports=ports,
                mem_limit=config.resources.memory_limit,
                memswap_limit=config.resources.memory_limit,  # no swap beyond the limit
                cpu_quota=int(float(config.resources.cpu_limit) * 100000),
                labels={
                    "agntspark.agent_id": agent_id,
                    "agntspark.name": config.name,
                    "agntspark.replica": str(replica_idx),
                },
                **self._isolation_options(),
            )
        except Exception as exc:
            raise ContainerStartError(container_name, str(exc)) from exc

        container.reload()
        container_info = self._build_container_info(container, agent_id, config.name)
        log.info("Container started", container_id=container_info.container_id, name=container_name)
        return container_info

    def _build_container_info(
        self,
        container: Any,
        agent_id: str,
        name: str,
    ) -> ContainerInfo:
        container.reload()
        status = container.status
        ip_address = None
        ports: dict[str, int] = {}

        try:
            net_settings = container.attrs.get("NetworkSettings", {})
            # The top-level IPAddress is only filled in for the default bridge;
            # on a user-defined network (what docker_network always is) the
            # address lives under Networks.<name>.
            networks = net_settings.get("Networks") or {}
            ip_address = (
                (networks.get(self.settings.docker_network) or {}).get("IPAddress")
                or net_settings.get("IPAddress")
                or next((n.get("IPAddress") for n in networks.values() if n.get("IPAddress")), None)
                or None
            )
            ports_raw = net_settings.get("Ports", {})
            for port_key, bindings in ports_raw.items():
                if bindings and isinstance(bindings, list):
                    ports[port_key] = bindings[0].get("HostPort", 0)
        except (AttributeError, KeyError):
            pass

        return ContainerInfo(
            container_id=container.id[:12],
            agent_id=agent_id,
            name=container.name,
            image=container.image.tags[0] if container.image.tags else self.settings.docker_image,
            status=status,
            ip_address=ip_address,
            ports=ports,
        )

    # ── Lifecycle operations ──────────────────────────────────────

    def stop(self, agent_id: str) -> list[str]:
        """Stop all containers for a given agent. Returns stopped container IDs."""
        containers = self._containers.get(agent_id, [])
        stopped: list[str] = []
        docker = self._get_docker()

        for c_info in containers:
            try:
                container = docker.containers.get(c_info.container_id)
                container.stop(timeout=10)
                stopped.append(c_info.container_id)
                log.info("Container stopped", container_id=c_info.container_id)
            except Exception as exc:
                log.error(
                    "Failed to stop container", container_id=c_info.container_id, error=str(exc)
                )

        _metrics.CONTAINER_COUNT.dec(len(stopped))
        return stopped

    def remove(self, agent_id: str, *, force: bool = True) -> list[str]:
        """Stop and remove all containers for a given agent."""
        stopped = self.stop(agent_id)
        docker = self._get_docker()

        for c_info in self._containers.get(agent_id, []):
            try:
                container = docker.containers.get(c_info.container_id)
                container.remove(force=force)
                log.info("Container removed", container_id=c_info.container_id)
            except Exception as exc:
                if "not found" in str(exc).lower():
                    log.debug("Container already removed", container_id=c_info.container_id)
                else:
                    log.error(
                        "Failed to remove container",
                        container_id=c_info.container_id,
                        error=str(exc),
                    )

        self._containers.pop(agent_id, None)
        self._scaling_cooldown.pop(agent_id, None)
        self._health_failures.pop(agent_id, None)
        return stopped

    def restart(self, agent_id: str) -> list[str]:
        """Restart all containers for a given agent."""
        docker = self._get_docker()
        containers = self._containers.get(agent_id, [])
        restarted: list[str] = []

        for c_info in containers:
            try:
                container = docker.containers.get(c_info.container_id)
                container.restart(timeout=10)
                c_info.restart_count += 1
                restarted.append(c_info.container_id)
                log.info("Container restarted", container_id=c_info.container_id)
            except Exception as exc:
                log.error(
                    "Failed to restart container", container_id=c_info.container_id, error=str(exc)
                )

        return restarted

    # ── Status / inspection ──────────────────────────────────────

    def get_containers(self, agent_id: str) -> list[ContainerInfo]:
        """Return container info for a given agent."""
        return list(self._containers.get(agent_id, []))

    def list_all(self) -> dict[str, list[ContainerInfo]]:
        """Return all managed containers, keyed by agent_id."""
        return dict(self._containers)

    def get_container_info(self, container_id: str) -> ContainerInfo:
        """Return info for a single container by its short ID."""
        for containers in self._containers.values():
            for c in containers:
                if c.container_id == container_id or c.container_id.startswith(container_id):
                    return c
        raise ContainerNotFoundError(container_id)

    def get_logs(
        self,
        agent_id: str,
        *,
        replica_id: str | None = None,
        tail: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch recent log lines for an agent's container(s).

        Returns a list of ``{"replica_id", "timestamp", "message"}`` dicts,
        newest last. When ``replica_id`` is omitted, logs from every replica
        are merged and sorted by timestamp.
        """
        containers = self._containers.get(agent_id, [])
        if replica_id is not None:
            containers = [c for c in containers if c.container_id == replica_id]
        if not containers:
            raise ContainerNotFoundError(replica_id or agent_id)

        docker = self._get_docker()
        entries: list[dict[str, Any]] = []
        for c_info in containers:
            try:
                container = docker.containers.get(c_info.container_id)
                raw = container.logs(tail=tail, timestamps=True).decode("utf-8", errors="replace")
            except Exception as exc:
                log.warning(
                    "Failed to fetch logs", container_id=c_info.container_id, error=str(exc)
                )
                continue

            for line in raw.splitlines():
                if not line:
                    continue
                # Docker prefixes each line with an RFC3339 timestamp + a space.
                timestamp, _, message = line.partition(" ")
                entries.append(
                    {
                        "replica_id": c_info.container_id,
                        "timestamp": timestamp,
                        "message": message,
                    }
                )

        entries.sort(key=lambda e: e["timestamp"])
        return entries

    # ── Reconciliation ─────────────────────────────────────────────

    def reconcile(self) -> int:
        """Rebuild in-memory container tracking from live Docker state.

        Call this once at process startup (e.g. after a control-plane
        restart) so previously-deployed agents aren't orphaned — the
        runtime otherwise only knows about containers it started in this
        process's lifetime. Matches containers by the ``agntspark.agent_id``
        label this runtime always sets. Returns the number of agents found.
        """
        docker = self._get_docker()
        self._containers.clear()

        for container in docker.containers.list(all=True, filters={"label": "agntspark.agent_id"}):
            container.reload()
            agent_id = container.labels.get("agntspark.agent_id")
            name = container.labels.get("agntspark.name", agent_id)
            if not agent_id:
                continue
            info = self._build_container_info(container, agent_id, name)
            self._containers.setdefault(agent_id, []).append(info)

        for agent_id, containers in self._containers.items():
            containers.sort(key=lambda c: c.name)
            log.info("Reconciled agent", agent_id=agent_id, replicas=len(containers))

        return len(self._containers)

    # ── Health monitoring ─────────────────────────────────────────

    def health_check(self, agent_id: str) -> dict[str, Any]:
        """Check the health of all containers for a given agent."""
        containers = self._containers.get(agent_id, [])
        if not containers:
            return {"agent_id": agent_id, "healthy": False, "reason": "no containers"}

        all_healthy = True
        container_statuses: list[dict[str, Any]] = []

        for c_info in containers:
            docker = self._get_docker()
            try:
                container = docker.containers.get(c_info.container_id)
                container.reload()
                c_info.status = container.status
                self._update_resource_stats(container, c_info)
            except Exception:
                c_info.status = "not_found"
                all_healthy = False

            healthy = c_info.is_running()
            if not healthy:
                all_healthy = False
                self._health_failures[agent_id] = self._health_failures.get(agent_id, 0) + 1
            else:
                self._health_failures[agent_id] = 0

            container_statuses.append(
                {
                    "container_id": c_info.container_id,
                    "status": c_info.status,
                    "healthy": healthy,
                    "cpu_percent": c_info.cpu_percent,
                    "memory_mb": c_info.memory_mb,
                }
            )

        return {
            "agent_id": agent_id,
            "healthy": all_healthy,
            "containers": container_statuses,
            "consecutive_failures": self._health_failures.get(agent_id, 0),
        }

    def _update_resource_stats(self, container: Any, c_info: ContainerInfo) -> None:
        """Update CPU and memory stats from Docker stats API."""
        try:
            stats = container.stats(stream=False)
            # Memory
            mem_usage = stats.get("memory_stats", {}).get("usage", 0)
            c_info.memory_mb = round(mem_usage / (1024 * 1024), 2)

            # CPU
            cpu_delta = stats.get("cpu_stats", {}).get("cpu_usage", {}).get(
                "total_usage", 0
            ) - stats.get("precpu_stats", {}).get("cpu_usage", {}).get("total_usage", 0)
            sys_delta = stats.get("cpu_stats", {}).get("system_cpu_usage", 0) - stats.get(
                "precpu_stats", {}
            ).get("system_cpu_usage", 0)
            n_cpus = stats.get("cpu_stats", {}).get("online_cpus", 1) or 1

            if sys_delta > 0 and cpu_delta > 0:
                c_info.cpu_percent = round((cpu_delta / sys_delta) * n_cpus * 100, 2)
            else:
                c_info.cpu_percent = 0.0

            # Update Prometheus metrics
            _metrics.CONTAINER_CPU.labels(container_id=c_info.container_id).set(c_info.cpu_percent)
            _metrics.CONTAINER_MEMORY.labels(container_id=c_info.container_id).set(c_info.memory_mb)
        except Exception as exc:
            log.debug(
                "Failed to update resource stats", container_id=c_info.container_id, error=str(exc)
            )

    # ── Auto-scaling ──────────────────────────────────────────────

    def auto_scale(self, agent_id: str) -> DeploymentStatus:
        """Evaluate scaling for a single agent based on CPU utilisation.

        Returns the action taken (or ``DeploymentStatus.DEPLOYED`` if no
        scaling was needed).
        """
        if not self.settings.auto_scale:
            return DeploymentStatus.DEPLOYED

        containers = self._containers.get(agent_id, [])
        if not containers:
            return DeploymentStatus.DEPLOYED

        # Cooldown check — avoid thrashing
        last_scale = self._scaling_cooldown.get(agent_id, 0)
        if time.time() - last_scale < 60:
            log.debug("Scaling on cooldown", agent_id=agent_id)
            return DeploymentStatus.DEPLOYED

        # Calculate average CPU
        avg_cpu = sum(c.cpu_percent / 100.0 for c in containers) / len(containers)
        current_replicas = len(containers)

        log.debug(
            "Auto-scale evaluation",
            agent_id=agent_id,
            avg_cpu=round(avg_cpu, 2),
            replicas=current_replicas,
        )

        if (
            avg_cpu > self.settings.scale_target_cpu
            and current_replicas < self.settings.max_replicas
        ):
            return self._scale_up(agent_id, current_replicas + 1)
        elif (
            avg_cpu < self.settings.scale_target_cpu * 0.3
            and current_replicas > self.settings.min_replicas
        ):
            return self._scale_down(agent_id)
        return DeploymentStatus.DEPLOYED

    def scale(self, agent_id: str, direction: str, count: int = 1) -> DeploymentStatus:
        """Manually scale an agent up or down by ``count`` replicas.

        Unlike :meth:`auto_scale`, this ignores the CPU-based cooldown and
        threshold logic — it's driven by an explicit operator/API request.
        Returns the status of the *last* replica change applied.
        """
        if direction not in ("up", "down"):
            raise ScalingError(f"Invalid scale direction: {direction!r} (expected 'up' or 'down').")
        if count < 1:
            raise ScalingError("count must be >= 1")

        containers = self._containers.get(agent_id, [])
        if not containers:
            raise ScalingError(f"Cannot scale {agent_id!r}: no existing containers.")

        status = DeploymentStatus.DEPLOYED
        for _ in range(count):
            if direction == "up":
                current = len(self._containers.get(agent_id, []))
                status = self._scale_up(agent_id, current + 1)
            else:
                if len(self._containers.get(agent_id, [])) <= 1:
                    break
                status = self._scale_down(agent_id)
        return status

    def _scale_up(self, agent_id: str, target: int) -> DeploymentStatus:
        """Add a replica for the given agent."""
        containers = self._containers.get(agent_id, [])
        if not containers:
            raise ScalingError(
                f"Cannot scale up {agent_id!r}: no existing containers to template from."
            )

        # Use the first container as a template
        template = containers[0]
        docker = self._get_docker()
        replica_idx = len(containers)

        try:
            # A new replica must match the existing ones: the agent's settings
            # and secrets (e.g. its LLM key) live in the container env, and
            # the resource limits are part of tenant isolation.
            source = docker.containers.get(template.container_id)
            source_config = source.attrs.get("Config") or {}
            host_config = source.attrs.get("HostConfig") or {}
            memory = host_config.get("Memory") or None
            container = docker.containers.run(
                image=template.image,
                name=f"agntspark-{agent_id}-{replica_idx}",
                environment=source_config.get("Env") or [],
                network=self.settings.docker_network,
                detach=True,
                ports={"8080/tcp": None},
                mem_limit=memory,
                memswap_limit=memory,
                cpu_quota=host_config.get("CpuQuota") or None,
                labels={
                    "agntspark.agent_id": agent_id,
                    "agntspark.name": (source_config.get("Labels") or {}).get(
                        "agntspark.name", agent_id
                    ),
                    "agntspark.replica": str(replica_idx),
                },
                **self._isolation_options(),
            )
            container.reload()
            c_info = self._build_container_info(container, agent_id, agent_id)
            containers.append(c_info)
            self._scaling_cooldown[agent_id] = time.time()
            _metrics.CONTAINER_COUNT.inc()
            log.info("Scaled up", agent_id=agent_id, new_replica=c_info.container_id)
            return DeploymentStatus.SCALED_UP
        except Exception as exc:
            log.error("Scale-up failed", agent_id=agent_id, error=str(exc))
            raise ScalingError(f"Scale-up failed for {agent_id!r}: {exc}") from exc

    def _scale_down(self, agent_id: str) -> DeploymentStatus:
        """Remove the last replica for the given agent."""
        containers = self._containers.get(agent_id, [])
        if len(containers) <= 1:
            return DeploymentStatus.DEPLOYED

        docker = self._get_docker()
        victim = containers[-1]
        try:
            container = docker.containers.get(victim.container_id)
            container.stop(timeout=10)
            container.remove(force=True)
            containers.pop()
            self._scaling_cooldown[agent_id] = time.time()
            _metrics.CONTAINER_COUNT.dec()
            log.info("Scaled down", agent_id=agent_id, removed=victim.container_id)
            return DeploymentStatus.SCALED_DOWN
        except Exception as exc:
            log.error("Scale-down failed", agent_id=agent_id, error=str(exc))
            raise ScalingError(f"Scale-down failed for {agent_id!r}: {exc}") from exc

    # ── Context manager support ───────────────────────────────────

    def __enter__(self) -> AgentRuntime:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Stop and remove all managed containers."""
        agent_ids = list(self._containers.keys())
        for agent_id in agent_ids:
            try:
                self.remove(agent_id, force=True)
            except Exception as exc:
                log.error("Cleanup failed for agent", agent_id=agent_id, error=str(exc))

    def __repr__(self) -> str:
        total = sum(len(c) for c in self._containers.values())
        return f"AgentRuntime(containers={total}, agents={len(self._containers)})"


__all__ = [
    "AgentRuntime",
    "ContainerInfo",
    "DeploymentStatus",
]
