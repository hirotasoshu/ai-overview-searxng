"""The ChatGPT plan backend must never fall back to API billing."""

import sys
from dataclasses import replace
from typing import Any
from unittest.mock import Mock

import pytest
from test_providers import RecordingTransport, frame, payload

from ai_overview.config import Config, Profile
from ai_overview.errors import OverviewError
from ai_overview.models import Message
from ai_overview.providers.adapter import Provider
from ai_overview.providers.transport import SearXNGTransport
from ai_overview.routing import selected_profile
from ai_overview.state import initial_state

FILE = "/private/overview/credentials.json"


def profile(**changes: Any) -> Profile:
    settings = {"backend": "chatgpt", "model": "gpt-6-luna", "credentials_file": FILE, **changes}
    return Config.from_dict({"default_profile": "plan", "profiles": {"plan": settings}}).profiles[
        "plan"
    ]


def test_plan_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    monkeypatch.setenv("AI_OVERVIEW_BACKEND", "chatgpt")
    monkeypatch.setenv("AI_OVERVIEW_MODEL", "gpt-6-luna")
    monkeypatch.setenv("AI_OVERVIEW_CREDENTIALS_FILE", FILE)
    config = Config.from_environment()
    plan = config.profiles["default"]
    assert plan == profile()
    assert plan.protocol == "responses" and not plan.api_key
    assert FILE not in repr(config)
    assert not config.warnings()
    monkeypatch.setenv("AI_OVERVIEW_API_KEY", "unused")
    with pytest.raises(ValueError):
        Config.from_environment()


@pytest.mark.parametrize(
    "change",
    [
        {"credentials_file": None},
        {"credentials_file": "relative.json"},
        {"backend": "openai"},
        {"api_key_env": "OPENAI_API_KEY"},
        {"endpoint": "https://example.org/v1/responses"},
        {"protocol": "chat"},
        {"headers": {"Authorization": "Bearer example"}},
        {"max_output_tokens": 400},
        {"planning_max_output_tokens": 400},
        {"options": {"temperature": 0.1}},
        {"options": {"top_p": 0.2}},
        {"options": {"reasoning": {"effort": []}}},
    ],
)
def test_reject_unsupported_plan_settings(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        profile(**change)


def test_plan_stream_and_token_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    token = Mock(side_effect=[("first-token", "account-1"), ("second-token", None)])
    monkeypatch.setattr("ai_overview.chatgpt.access_token", token)
    transport = RecordingTransport(payload("responses"))
    plan = profile(options={"reasoning": {"effort": "low"}})
    provider = Provider(plan, transport)
    messages = [
        Message("system", "Use the sources."),
        Message("user", "question"),
        Message("assistant", "answer"),
        Message("user", "follow-up"),
    ]
    for expected in ["first-token", "second-token"]:
        assert "".join(provider.stream(messages, "session", max_tokens=50)) == "café [1]"
        token.assert_called_with(FILE, deadline=None)
        url, headers, body = transport.calls[-1]
        assert url == "https://chatgpt.com/backend-api/codex/responses"
        assert headers["Authorization"] == f"Bearer {expected}"
        assert headers["Accept"] == "text/event-stream"
        assert headers["originator"] == "searxng_ai_overview"
        assert headers["session_id"] == "session"
        assert headers["User-Agent"].startswith("searxng-ai-overview/")
        if expected == "first-token":
            assert headers["ChatGPT-Account-Id"] == "account-1"
        else:
            assert "ChatGPT-Account-Id" not in headers
        assert body == {
            "model": "gpt-6-luna",
            "instructions": "Use the sources.",
            "input": [
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "follow-up"},
            ],
            "stream": True,
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": "low"},
        }
    assert len(transport.calls) == 2


def test_plan_headers_reject_line_breaks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "ai_overview.chatgpt.access_token",
        Mock(return_value=("token", "account\r\nBad-Header: private")),
    )
    transport = RecordingTransport(b"")
    with pytest.raises(OverviewError) as caught:
        list(Provider(profile(), transport).stream([], "session"))
    assert caught.value.code == "provider_auth"
    assert "private" not in str(caught.value)
    assert not transport.calls


def test_bad_plan_route_and_denied_grant_never_send(monkeypatch: pytest.MonkeyPatch) -> None:
    token = Mock(side_effect=OverviewError("provider_auth", "Sign in again."))
    monkeypatch.setattr("ai_overview.chatgpt.access_token", token)
    transport = RecordingTransport(b"")
    plan = profile()
    state = replace(initial_state("q?", (), "plan"), model=plan.model, protocol="chat")
    with pytest.raises(OverviewError):
        selected_profile(plan, state)
    for bad in (replace(plan, endpoint="https://other.invalid"), replace(plan, protocol="chat")):
        with pytest.raises(OverviewError):
            Provider(bad, transport).request([], "session")
    token.assert_not_called()
    with pytest.raises(OverviewError, match="Sign in"):
        list(Provider(plan, transport).stream([], "session", deadline=123.0))
    token.assert_called_once_with(FILE, deadline=123.0)
    assert not transport.calls


@pytest.mark.parametrize(
    "error,code",
    [
        ("usage_limit_reached", "provider_limit"),
        ("rate_limit_exceeded", "provider_limit"),
        ("token_expired", "provider_auth"),
        ("model_not_found", "configuration"),
    ],
)
@pytest.mark.parametrize("event", ["response.failed", "error"])
def test_plan_failure_after_stream_start(
    monkeypatch: pytest.MonkeyPatch, error: str, code: str, event: str
) -> None:
    monkeypatch.setattr("ai_overview.chatgpt.access_token", Mock(return_value=("example", None)))
    if event == "response.failed":
        failed = {"type": event, "response": {"error": {"code": error, "message": "private"}}}
    else:
        failed = {"type": event, "error": {"type": error, "message": "private"}}
    transport = RecordingTransport(payload("responses", finish=False) + frame(failed))
    stream = Provider(profile(), transport).stream([], "session")
    assert next(stream) == "café [1]"
    with pytest.raises(OverviewError) as caught:
        next(stream)
    assert caught.value.code == code
    assert "private" not in str(caught.value)
    assert len(transport.calls) == 1 and transport.closed


@pytest.mark.parametrize(
    "status,code",
    [
        (307, "provider_error"),
        (400, "configuration"),
        (401, "provider_auth"),
        (403, "provider_auth"),
        (429, "provider_limit"),
        (503, "provider_limit"),
    ],
)
def test_plan_errors_are_private(
    status: int, code: str, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "ai_overview.chatgpt.access_token", Mock(return_value=("private-token", "private-account"))
    )
    searx = Mock()
    monkeypatch.setitem(sys.modules, "searx", searx)
    response = Mock(status_code=status)
    searx.network.stream.return_value = (response, [b'{"detail":"private grant"}'])
    with pytest.raises(OverviewError) as caught:
        list(
            Provider(profile(), SearXNGTransport()).stream([Message("user", "private query")], "s")
        )
    assert caught.value.code == code
    assert "private" not in str(caught.value) + caplog.text
    searx.network.stream.assert_called_once()
    params = searx.network.stream.call_args.kwargs
    assert params["allow_redirects"] is False and params["verify"] is True
    response.close.assert_called_once()
