# Changelog

All notable changes in this repository, reconstructed from git history. The package version in `pyproject.toml` is `1.0.0` for every commit below.

## Unreleased

- Document the library, CLI, contract server, and `AgentRuntime` as implemented in code.

## 2026-09-15 — agent lifecycle tests

- `Agent.restart` decrements the active-agent gauge before leaving `RUNNING`, so a restarted agent is counted once.
- Agent tests exercise `init` / `start` / `restart` through a patched LLM client builder.

## 2026-09-14 — container hardening and replica parity

- Agent containers drop all capabilities except a small allow-list, set `no-new-privileges`, cap PIDs at 512, and disable swap beyond the memory limit.
- Scale-up copies the first replica's environment, memory limit, and CPU quota.

## 2026-09-14 — chained tool calls

- `Agent.run` follows JSON tool calls for up to `MAX_TOOL_ROUNDS` (5) before returning.

## 2026-09-14 — runtime contract v1

- Added `agntspark_core.server` (`GET /`, `GET /health`, `POST /invoke`) and `python -m agntspark_core serve`.
- Dockerfile builds `agntspark/agent-runtime` with the `llm` and `server` extras.
- Split optional dependencies into `llm`, `server`, and `runtime`. Dropped unused declared dependencies (`kubernetes`, LangChain, CrewAI, Redis, `python-ulid`, httpx from the base install).
- Added this README.

## 2026-09-14 — lint

- Ruff lint and format clean-up.

## 2026-09-14 — container IP on user-defined networks

- Read replica IP from `NetworkSettings.Networks.<docker_network>` when the top-level `IPAddress` is empty.

## 2026-09-14 — runtime operations for the control plane

- `AgentRuntime.get_logs`, `scale`, per-deploy `image` override, and `reconcile`.

## 2026-09-14 — exception codes

- Exception subclasses can override the base class error `code`.

## 2026-08-20 — initial import

- `Agent`, multi-provider LLM clients, in-memory conversation buffer, Docker `AgentRuntime` with deploy/stop/health/auto-scale, orchestrator, Prometheus metrics, API-key helpers, examples, and tests.
