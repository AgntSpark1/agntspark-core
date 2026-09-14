# agntspark-core

Agent library and runtime for the AgntSpark AI agent hosting platform.

- `agntspark_core.agent` — `Agent`: an LLM (OpenAI, Anthropic, Google) with
  conversation memory and a JSON tool-call convention.
- `agntspark_core.server` — the HTTP server every hosted agent runs
  (runtime contract v1, below).
- `agntspark_core.runtime` — `AgentRuntime`: the Docker-backed container
  manager the control plane (`agntspark-gateway`) drives.

## Install

The base package is only the library. Add extras for what you run:

```bash
pip install "agntspark-core[llm]"          # provider SDKs Agent calls
pip install "agntspark-core[llm,server]"   # + the runtime contract server
pip install "agntspark-core[runtime]"      # Docker-backed AgentRuntime (control planes)
pip install -e ".[dev]"                    # everything, plus test/lint tools
```

## Runtime contract v1

Every agent container the platform hosts serves this on `$PORT` (default
`8080`); the platform exposes it at `https://<slug>.run.agntspark.com`.

| Request | Response |
|---|---|
| `GET /health` | `200 {"status": "ok", "contract": "v1", "agent_id"}` when ready; `503 {"status": "unconfigured", "error"}` otherwise (e.g. no LLM API key) |
| `POST /invoke` `{"input", "session_id"?}` | `200 {"output", "session_id", "agent_id"}` |
| `GET /` | `{"agent_id", "name", "provider", "model", "template", "tools", "contract"}` |

Errors are `{"error": {"code", "message"}}` — `400` invalid request, `502` the
LLM provider failed, `503` not configured, `500` anything else. Omit
`session_id` to start a conversation; send the returned one back to continue
it (history is in-memory and per replica).

Configuration, highest precedence first:

1. Platform environment: `AGENT_ID`, `AGENT_NAME`, `SYSTEM_PROMPT` (only when
   non-empty), `LLM_MODEL`, `LLM_PROVIDER` (inferred from the model name when
   unset: `claude-*` → Anthropic, `gemini-*` → Google, else OpenAI-compatible),
   and the provider key — `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
   `GOOGLE_API_KEY`.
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

   Tools are plain Python functions called with keyword arguments; their
   return value is sent back to the model as text.
3. Defaults (`gpt-4o`, a generic assistant prompt).

Run locally:

```bash
OPENAI_API_KEY=... python -m agntspark_core serve --port 8080
curl -s localhost:8080/invoke -H 'content-type: application/json' -d '{"input": "Hello"}'
```

## Runtime image

`Dockerfile` builds `agntspark/agent-runtime`, the platform's default agent
image: `python -m agntspark_core serve` with the `llm` and `server` extras.

```bash
docker build -t agntspark/agent-runtime:latest .
```
