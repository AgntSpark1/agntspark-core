"""Tests for the runtime contract v1 HTTP server (agntspark_core.server).

The LLM is replaced by a scripted fake via ``agent._build_llm_client``, so no
provider SDK or network access is needed.
"""

from __future__ import annotations

import json
import re
import textwrap
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agntspark_core import agent as agent_module
from agntspark_core.config import LLMProvider
from agntspark_core.exceptions import ConfigError, LLMResponseError
from agntspark_core.server import create_app, load_settings

_ENV_VARS = (
    "AGENT_ID",
    "AGENT_NAME",
    "SYSTEM_PROMPT",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "AGNTSPARK_TEMPLATE_DIR",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
)
_BASE_ENV = {"AGENT_ID": "agt_test", "AGENT_NAME": "tester"}


class FakeLLM:
    def __init__(self) -> None:
        self.responses: list[str | Exception] = []
        self.calls: list[list[dict[str, Any]]] = []

    def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        self.calls.append([dict(m) for m in messages])
        reply = self.responses.pop(0) if self.responses else "ok"
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    fake = FakeLLM()
    monkeypatch.setattr(agent_module, "_build_llm_client", lambda config: fake)
    return fake


@pytest.fixture
def template_dir(tmp_path):
    (tmp_path / "agent.yaml").write_text(
        textwrap.dedent(
            """
            name: calculator
            system_prompt: You add numbers.
            llm:
              provider: anthropic
              model: claude-sonnet-4-5
            tools:
              - name: add
                description: Add two integers.
                handler: tools:add
                parameters:
                  a: first number
                  b: second number
            """
        )
    )
    (tmp_path / "tools.py").write_text("def add(a, b):\n    return int(a) + int(b)\n")
    return tmp_path


def _client(env: dict[str, str] | None = None) -> TestClient:
    return TestClient(create_app(load_settings(env or _BASE_ENV)))


class TestHealth:
    def test_ok_when_llm_is_configured(self, fake_llm: FakeLLM) -> None:
        resp = _client().get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "contract": "v1", "agent_id": "agt_test"}

    def test_unconfigured_without_api_key(self) -> None:
        resp = _client().get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "unconfigured"
        assert body["error"]["code"] == "LLM_PROVIDER_NOT_CONFIGURED"

    def test_invoke_is_503_when_unconfigured(self) -> None:
        resp = _client().post("/invoke", json={"input": "hi"})
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "LLM_PROVIDER_NOT_CONFIGURED"


class TestInvoke:
    def test_returns_output_and_new_session(self, fake_llm: FakeLLM) -> None:
        fake_llm.responses = ["Hello!"]
        resp = _client().post("/invoke", json={"input": "Hi"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["output"] == "Hello!"
        assert body["agent_id"] == "agt_test"
        assert re.fullmatch(r"[0-9a-f]{32}", body["session_id"])

    def test_session_keeps_history(self, fake_llm: FakeLLM) -> None:
        client = _client()
        client.post("/invoke", json={"input": "My name is Ada", "session_id": "s1"})
        client.post("/invoke", json={"input": "What is my name?", "session_id": "s1"})
        contents = [m["content"] for m in fake_llm.calls[-1]]
        assert "My name is Ada" in contents
        assert "What is my name?" in contents

    def test_sessions_are_isolated(self, fake_llm: FakeLLM) -> None:
        client = _client()
        client.post("/invoke", json={"input": "secret-a", "session_id": "s1"})
        client.post("/invoke", json={"input": "hello", "session_id": "s2"})
        assert all(m["content"] != "secret-a" for m in fake_llm.calls[-1])

    def test_llm_failure_is_502_and_session_recovers(self, fake_llm: FakeLLM) -> None:
        client = _client()
        client.post("/invoke", json={"input": "remember 42", "session_id": "s1"})

        fake_llm.responses = [LLMResponseError("provider down")]
        failed = client.post("/invoke", json={"input": "boom", "session_id": "s1"})
        assert failed.status_code == 502
        assert failed.json()["error"]["code"] == "LLM_RESPONSE_ERROR"

        ok = client.post("/invoke", json={"input": "still there?", "session_id": "s1"})
        assert ok.status_code == 200
        contents = [m["content"] for m in fake_llm.calls[-1]]
        assert "remember 42" in contents
        assert "boom" not in contents

    @pytest.mark.parametrize(
        "payload",
        [{}, {"input": ""}, {"input": "hi", "session_id": "../etc"}],
    )
    def test_invalid_request_is_400(self, fake_llm: FakeLLM, payload: dict[str, Any]) -> None:
        resp = _client().post("/invoke", json=payload)
        assert resp.status_code == 400
        assert resp.json()["error"]["code"] == "INVALID_REQUEST"

    def test_info_does_not_expose_system_prompt(self, fake_llm: FakeLLM) -> None:
        client = _client(
            {
                **_BASE_ENV,
                "SYSTEM_PROMPT": "top secret instructions",
                "LLM_MODEL": "claude-sonnet-4-5",
            }
        )
        body = client.get("/").json()
        assert body["provider"] == "anthropic"
        assert body["contract"] == "v1"
        assert "top secret" not in json.dumps(body)


class TestTemplates:
    def test_template_supplies_prompt_model_and_tools(self, template_dir) -> None:
        settings = load_settings({"AGNTSPARK_TEMPLATE_DIR": str(template_dir)})
        assert settings.name == "calculator"
        assert settings.template == "calculator"
        assert settings.provider is LLMProvider.ANTHROPIC
        assert settings.model == "claude-sonnet-4-5"
        assert [t.name for t in settings.tools] == ["add"]

    def test_platform_env_overrides_template(self, template_dir) -> None:
        settings = load_settings(
            {
                "AGNTSPARK_TEMPLATE_DIR": str(template_dir),
                "SYSTEM_PROMPT": "Be terse.",
                "LLM_MODEL": "gpt-4o-mini",
            }
        )
        assert settings.system_prompt == "Be terse."
        assert settings.provider is LLMProvider.OPENAI

    def test_empty_system_prompt_keeps_template_prompt(self, template_dir) -> None:
        settings = load_settings({"AGNTSPARK_TEMPLATE_DIR": str(template_dir), "SYSTEM_PROMPT": ""})
        assert settings.system_prompt == "You add numbers."

    def test_tool_call_round_trip(self, fake_llm: FakeLLM, template_dir) -> None:
        fake_llm.responses = [
            '```json\n{"tool": "add", "args": {"a": 2, "b": 3}}\n```',
            "The sum is 5.",
        ]
        client = TestClient(
            create_app(load_settings({"AGNTSPARK_TEMPLATE_DIR": str(template_dir)}))
        )

        body = client.post("/invoke", json={"input": "2+3?"}).json()

        assert body["output"] == "The sum is 5."
        system = fake_llm.calls[0][0]
        assert system["role"] == "system"
        assert "add(a, b): Add two integers." in system["content"]
        follow_up = fake_llm.calls[1]
        # Providers reject a bare "tool" role, so the result goes back as a user turn.
        assert {m["role"] for m in follow_up} <= {"system", "user", "assistant"}
        assert follow_up[-2]["role"] == "assistant"
        assert follow_up[-1]["role"] == "user"
        assert "5" in follow_up[-1]["content"]

    def test_bad_handler_is_config_error(self, tmp_path) -> None:
        (tmp_path / "agent.yaml").write_text(
            "name: broken\ntools:\n  - name: x\n    handler: tools.x\n"
        )
        with pytest.raises(ConfigError):
            load_settings({"AGNTSPARK_TEMPLATE_DIR": str(tmp_path)})


@pytest.mark.parametrize(
    ("model", "provider"),
    [
        ("claude-sonnet-4-5", LLMProvider.ANTHROPIC),
        ("gemini-2.5-pro", LLMProvider.GOOGLE),
        ("gpt-4o", LLMProvider.OPENAI),
        ("o3-mini", LLMProvider.OPENAI),
    ],
)
def test_provider_inferred_from_model(model: str, provider: LLMProvider) -> None:
    assert LLMProvider.for_model(model) is provider
