# agntspark-core

Agent library and runtime for the AgntSpark AI agent hosting platform.

| Module | What it actually does |
|---|---|
| `agntspark_core.agent` | `Agent`: lifecycle, in-process conversation memory, OpenAI / Anthropic / Google chat clients, and a JSON tool-call convention (`MAX_TOOL_ROUNDS = 5`). |
| `agntspark_core.server` | FastAPI server that implements runtime contract v1 (`GET /`, `GET /health`, `POST /invoke`). Needs the `llm` and `server` extras. |
| `agntspark_core.runtime` | `AgentRuntime`: Docker SDK wrapper used by the control plane (`agntspark-gateway`) to deploy, scale, log, and reconcile agent containers. Needs the `runtime` extra. |
| `agntspark_core.orchestrator` | `AgentOrchestrator`: sequential, parallel, and conversational multi-agent pipelines, plus direct agent-to-agent messages. |
| `agntspark_core.config` | Pydantic models (`AgentConfig`, `LLMConfig`, `RuntimeSettings`, …) and `ConfigLoader` for YAML files. |
| `agntspark_core.metrics` | In-process Prometheus collectors. `agntspark metrics` prints the current exposition to stdout. |
| `agntspark_core.auth` | In-memory API-key store and FastAPI helpers (`X-API-Key`). Callers wire these into their own FastAPI apps; the contract server leaves them unused. |
| `agntspark_core.exceptions` | Shared error types with a machine-readable `code`. |

## Install

The base package is the library (Pydantic, YAML, structlog, tenacity, Prometheus client). Add extras for what you run:

```bash
pip install "agntspark-core[llm]"          # provider SDKs Agent calls
pip install "agntspark-core[llm,server]"   # + the runtime contract server
pip install "agntspark-core[runtime]"      # Docker-backed AgentRuntime (control planes)
pip install -e ".[dev]"                    # everything, plus test/lint tools
```

`pyproject.toml` also declares a `docs` extra (`mkdocs`, `mkdocs-material`). This repository has no MkDocs project files.

Requires Python 3.11+. The published package version is `1.0.0`.

## CLI

The `agntspark` entry point (`python -m agntspark_core`) exposes:

| Command | Behaviour |
|---|---|
| `agntspark version` | Prints `agntspark-core v1.0.0`. |
| `agntspark serve [--host] [--port]` | Starts the contract server. Port defaults to `$PORT`, else `8080`. Bind address defaults to `0.0.0.0`. |
| `agntspark metrics [--port]` | Writes Prometheus text to stdout. `--port` is accepted and unused; scrape collectors should read this process output or call `agntspark_core.metrics.export()`. |
| `agntspark health [--agent-id]` | Always exits `1` with `Health check requires a running runtime. Start the server first.` Probe a running `serve` process with `GET /health`. |

## Runtime contract v1

Every agent container the platform hosts serves this on `$PORT` (default `8080`); the platform exposes it at `https://<slug>.run.agntspark.com`.

| Request | Response |
|---|---|
| `GET /health` | `200 {"status": "ok", "contract": "v1", "agent_id": "…"}` when an LLM client can be built; `503 {"status": "unconfigured", "contract": "v1", "error": {"code", "message"}}` otherwise (typically a missing provider API key, or the matching SDK extra not installed). |
| `POST /invoke` `{"input", "session_id"?}` | `200 {"output", "session_id", "agent_id"}`. `input` must be 1–100_000 characters. `session_id`, when sent, must match `^[A-Za-z0-9_-]{1,128}$`. Omitting it starts a new conversation and returns a 32-character hex id. |
| `GET /` | `{"agent_id", "name", "provider", "model", "template", "tools", "contract"}`. The system prompt is not included. |

Errors are `{"error": {"code", "message"}}`:

| Status | When |
|---|---|
| `400` | Request body failed validation (`INVALID_REQUEST`). |
| `502` | The LLM provider call failed (`LLM_*` codes). |
| `503` | The process cannot build an LLM client. |
| `500` | Anything else (`INTERNAL_ERROR` for unhandled exceptions). |

`/invoke` keeps one `Agent` per `session_id` in an LRU map (`AGNTSPARK_MAX_SESSIONS`, default 200). History is in-memory, per process, and capped by `AGNTSPARK_MAX_HISTORY` (default 50 messages). Concurrent requests for the same session are serialised. After a failed turn the session is rebuilt from the prior history with the failed user message dropped. The contract server calls `Agent.run` with retries disabled, so each `/invoke` makes one LLM attempt.

`POST /invoke` accepts requests with no `X-API-Key`. When this process runs on the AgntSpark platform, access keys are checked before traffic reaches the container.

`Agent.run` follows JSON tool calls of the form `{"tool": "<name>", "args": {…}}` (raw object or a fenced ` ```json ` block), up to five rounds, then returns the model's last reply. Tool results are fed back as a user turn.

### Configuration

Highest precedence first:

1. Platform environment: `AGENT_ID`, `AGENT_NAME`, `SYSTEM_PROMPT` (only when non-empty), `LLM_MODEL`, `LLM_PROVIDER` (inferred from the model name when unset: names starting with `claude` → Anthropic, `gemini` or `models/gemini` → Google, otherwise OpenAI-compatible), and the provider key — `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or `GOOGLE_API_KEY`. Also read: `AGNTSPARK_TEMPLATE_DIR`, `AGNTSPARK_MAX_HISTORY`, `AGNTSPARK_MAX_SESSIONS`, `AGNTSPARK_LOG_LEVEL`.
2. A template directory, `AGNTSPARK_TEMPLATE_DIR`, containing `agent.yaml`:

   ```yaml
   name: calculator
   system_prompt: You add numbers.
   llm: {provider: anthropic, model: claude-sonnet-4-5, temperature: 0.2}
   tools:
     - name: add
       description: Add two integers.
       handler: tools:add        # function `add` in tools.py next to agent.yaml
       parameters: {a: first number, b: second number}
   ```

   If `LLM_MODEL` is set and `LLM_PROVIDER` is not, the provider is inferred from that model name and the template's `llm.provider` is ignored. Tools are plain Python functions called with keyword arguments; their return value is sent back to the model as text. The server appends a tool-calling instruction block to the system prompt when the template declares tools.
3. Defaults (`gpt-4o`, `"You are a helpful AI assistant."`).

`LLMConfig.base_url` exists on the library model for OpenAI-compatible endpoints. The contract server builds `LLMConfig` from provider, model, temperature, and max tokens only.

Run locally:

```bash
OPENAI_API_KEY=... python -m agntspark_core serve --port 8080
curl -s localhost:8080/health
curl -s localhost:8080/invoke -H 'content-type: application/json' -d '{"input": "Hello"}'
```

## Agent library

```python
from agntspark_core import Agent, AgentConfig, LLMConfig, LLMProvider

config = AgentConfig(
    name="greeter",
    system_prompt="You are a friendly greeter.",
    llm=LLMConfig(provider=LLMProvider.OPENAI, model="gpt-4o"),
)
agent = Agent(config)
agent.init()
agent.start()
print(agent.run("Hello!"))
agent.stop()
```

Lifecycle: `CREATED → INITIALIZED → RUNNING → STOPPED`, with `ERROR` after a failed `run` and `RESTARTING` during `restart`. `run` requires `RUNNING`. Tools are passed to `Agent(..., tools={...})` or `register_tool`; `AgentConfig.tools` is stored on the config object and is not loaded automatically.

Conversation memory is an in-process list (`ConversationMemory`). `MemoryConfig.backend` defaults to `"redis"`; `backend`, `redis_url`, and `ttl_seconds` stay on the model for config-file compatibility. History is kept in process memory.

A direct `agent.run(...)` call uses temperature `0.7` and, for OpenAI and Google, `max_tokens` `4096` unless the caller passes those kwargs. The contract server is the path that forwards template `llm.temperature` and `llm.max_tokens`.

## AgentRuntime

`AgentRuntime` talks to Docker through the Docker SDK (`unix:///var/run/docker.sock` by default). Tracking of containers lives in process memory; call `reconcile()` after a control-plane restart to rebuild it from the `agntspark.agent_id` label.

| Method | Behaviour |
|---|---|
| `deploy(config, replicas=1, env=None, image=None)` | Starts `agntspark-<agent_id>-<n>` on `RuntimeSettings.docker_network` (default `agntspark-net`). Injects `AGENT_ID`, `AGENT_NAME`, `SYSTEM_PROMPT`, `LLM_PROVIDER`, `LLM_MODEL`. Pass provider API keys in the `env` mapping. Publishes `8080/tcp` to a dynamic host port. Applies memory/CPU limits from `config.resources`. |
| `stop` / `remove` / `restart` | Operate on the in-memory replica list for that `agent_id`. |
| `get_logs` | Docker logs with timestamps, optional `replica_id`, default `tail=100`. |
| `scale(agent_id, "up"\|"down", count=1)` | Manual replica change. Scale-up copies the first replica's env, memory, CPU quota, and hardening options. Scale-down never removes the last replica. |
| `auto_scale` | CPU-based, 60s cooldown, respects `min_replicas` / `max_replicas` / `scale_target_cpu`. A caller (typically the control plane) invokes it; this package has no background scaler loop. |
| `health_check` | Reloads Docker status and CPU/memory stats. Treats `running` and `healthy` as healthy. |
| `cleanup` | Stop and remove every tracked agent. |

Every created container sets `cap_drop=["ALL"]`, a reduced `cap_add` list, `no-new-privileges:true`, `pids_limit=512`, and `memswap_limit` equal to the memory limit.

Callers must already have the Docker network and the image available. `AgentRuntime` starts containers from an existing image on that network. `RuntimeSettings.kubernetes_namespace`, `kubernetes_config_path`, `auth_enabled`, `auth_api_keys`, `health_check_interval`, `health_check_timeout`, and `metrics_port` are defined on the settings object and unused by `AgentRuntime` and by the contract server.

## Runtime image

`Dockerfile` builds `agntspark/agent-runtime`: Python 3.12 slim, `pip install ".[llm,server]"`, user `agntspark` (uid 1000), `ENTRYPOINT ["python", "-m", "agntspark_core", "serve"]`. The image `HEALTHCHECK` requests `GET /health`; HTTP 503 counts as unhealthy.

```bash
docker build -t agntspark/agent-runtime:latest .
```

Official templates are expected to `FROM` this image and add `agent.yaml` plus tool modules under `/template`. That layout is a platform convention; templates live outside this repository.

## Examples

`examples/` contains scripts that call a live OpenAI API (`OPENAI_API_KEY` required):

- `examples/simple_agent.py` — one agent, multi-turn memory
- `examples/custom_tool.py` — JSON tool-call convention
- `examples/multi_agent.py` — sequential orchestrator pipeline

## Development

```bash
pip install -e ".[dev]"
ruff check agntspark_core/ tests/ examples/
ruff format --check agntspark_core/ tests/ examples/
pytest --cov=agntspark_core --cov-report=term-missing
```

CI (`.github/workflows/ci.yml`) runs ruff, a non-blocking mypy pass (`mypy … \|\| true`), pytest on Ubuntu and macOS for Python 3.11–3.13, a package build, and `docker build`. Runtime tests mock the Docker client and run without a daemon.

## License

MIT. See `LICENSE`.
