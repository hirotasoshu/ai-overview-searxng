"""No real device login, secrets, file writes or delays."""

from io import StringIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import pytest

from ai_overview import chatgpt_login as auth
from ai_overview.errors import OverviewError

PATH = "/private/overview/auth.json"
DEVICE = {"device_auth_id": "device-id", "user_code": "TEST-CODE", "interval": "6"}
GRANT = {"authorization_code": "issued", "code_challenge": "challenge", "code_verifier": "verifier"}
TOKENS = {
    "access_token": "access-secret",
    "refresh_token": "refresh-secret",
    "id_token": "identity",
}


@pytest.fixture
def terminal(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    tty = StringIO()
    monkeypatch.setattr(tty, "isatty", lambda: True)
    monkeypatch.setattr(auth, "sys", SimpleNamespace(stdin=tty, stderr=tty))
    monkeypatch.setattr(auth, "post", Mock())
    monkeypatch.setattr(auth, "save_login", Mock())
    return tty


def test_sign_in(terminal: StringIO, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Mock()
    clock.monotonic.return_value = 10
    monkeypatch.setattr(auth, "time", clock)
    post = Mock(
        side_effect=[
            (200, DEVICE),
            (404, {}),
            (403, {}),
            (400, {"error": "slow_down"}),
            (200, GRANT),
            (200, TOKENS),
        ]
    )
    monkeypatch.setattr(auth, "post", post)
    save = Mock()
    monkeypatch.setattr(auth, "save_login", save)
    assert auth.main([PATH]) == 0
    poll = call(
        "/api/accounts/deviceauth/token",
        {"device_auth_id": "device-id", "user_code": "TEST-CODE"},
        timeout=30,
    )
    assert post.call_args_list == [
        call("/api/accounts/deviceauth/usercode", {"client_id": auth.CLIENT_ID}),
        poll,
        poll,
        poll,
        poll,
        call(
            "/oauth/token",
            {
                "client_id": auth.CLIENT_ID,
                "grant_type": "authorization_code",
                "code": "issued",
                "code_verifier": "verifier",
                "redirect_uri": "https://auth.openai.com/deviceauth/callback",
            },
            form=True,
            timeout=30,
        ),
    ]
    assert clock.sleep.call_args_list == [call(6), call(6), call(11)]
    save.assert_called_once_with(PATH, TOKENS)
    output = terminal.getvalue()
    assert "https://auth.openai.com/codex/device" in output and "TEST-CODE" in output
    assert all(value not in output for value in [*TOKENS.values(), *GRANT.values(), "device-id"])


@pytest.mark.parametrize("stream", ["stdin", "stderr"])
def test_no_redirects(terminal: StringIO, stream: str, monkeypatch: pytest.MonkeyPatch) -> None:
    post = Mock()
    monkeypatch.setattr(auth, "post", post)
    monkeypatch.setattr(auth.sys, stream, StringIO())
    assert auth.main([PATH]) == 1
    post.assert_not_called()


def test_expiry_limits_poll(terminal: StringIO, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = Mock()
    clock.monotonic.side_effect = [10, 10, 11, 12]
    monkeypatch.setattr(auth, "time", clock)
    post = Mock(
        side_effect=[
            (200, {"usercode": "TEST-CODE", "device_auth_id": "device-id", "expires_in": "2"}),
            (403, {}),
        ]
    )
    monkeypatch.setattr(auth, "post", post)
    assert auth.main([PATH]) == 1
    assert post.call_args.kwargs["timeout"] == 2
    clock.sleep.assert_called_once_with(1)
    assert "expired" in terminal.getvalue()


@pytest.mark.parametrize(
    "responses",
    [
        [(400, {"error": "secret-detail"})],
        [(200, {"device_auth_id": "secret-detail"})],
        [(200, {**DEVICE, "interval": "secret-detail"})],
        [(200, {**DEVICE, "user_code": "\x1b[31msecret-detail"})],
        [(200, DEVICE), (403, {"error": "access_denied"})],
        [(200, DEVICE), (500, {"detail": "secret-detail"})],
        [(200, DEVICE), (200, {**GRANT, "code_verifier": None})],
        [(200, DEVICE), (200, GRANT), (401, {"detail": "secret-detail"})],
        [OverviewError("timeout", "Try again.")],
        [OSError("secret-detail")],
    ],
)
def test_failure_never_replaces_credentials(
    terminal: StringIO, monkeypatch: pytest.MonkeyPatch, responses: list[Any]
) -> None:
    monkeypatch.setattr(auth, "post", Mock(side_effect=responses))
    save = Mock()
    monkeypatch.setattr(auth, "save_login", save)
    assert auth.main([PATH]) == 1
    save.assert_not_called()
    assert "secret-detail" not in terminal.getvalue()


def test_cancel(terminal: StringIO, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "post", Mock(side_effect=KeyboardInterrupt))
    assert auth.main([PATH]) == 130
    assert "cancelled" in terminal.getvalue()
