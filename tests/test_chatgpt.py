"""Offline checks for LiteLLM-compatible credentials and rotation."""

import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs

import pytest

from ai_overview import chatgpt as auth
from ai_overview.errors import OverviewError


def jwt(**fields: Any) -> str:
    payload = base64.urlsafe_b64encode(json.dumps(fields).encode()).decode().rstrip("=")
    return f"test.{payload}.fixture"


def grant(**changes: Any) -> dict[str, Any]:
    claims = {"https://api.openai.com/auth": {"chatgpt_account_id": "test-account"}}
    return {
        "access_token": jwt(exp=int(time.time()) + 3600),
        "id_token": jwt(**claims),
        "refresh_token": "fixture-refresh",
        **changes,
    }


@pytest.fixture
def saved(tmp_path: Path) -> Path:
    path = tmp_path / "auth.json"
    auth.save_login(str(path), grant())
    return path


def test_new_login_and_litellm_compatibility(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(auth, "post", Mock(side_effect=AssertionError))
    record = json.loads(saved.read_text())
    assert set(record) == {"access_token", "id_token", "refresh_token", "expires_at", "account_id"}
    assert saved.stat().st_mode & 0o777 == 0o600
    assert auth.access_token(str(saved)) == (record["access_token"], "test-account")
    # Earlier records can lack the cached metadata.
    del record["account_id"], record["expires_at"]
    saved.write_text(json.dumps(record))
    assert auth.access_token(str(saved)) == (record["access_token"], "test-account")


def test_refresh_rotates_once_for_concurrent_workers(
    saved: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = json.loads(saved.read_text())
    record["expires_at"] = time.time() + 10
    saved.write_text(json.dumps(record))
    response = grant(access_token="replacement", expires_in=3600, refresh_token="new-refresh")
    post = Mock(return_value=(200, response))
    monkeypatch.setattr(auth, "post", post)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(auth.access_token, [str(saved)] * 4))
    assert results == [("replacement", "test-account")] * 4
    post.assert_called_once()
    endpoint, data = post.call_args.args
    assert endpoint == "/oauth/token"
    assert data == {
        "client_id": auth.CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": "fixture-refresh",
        "scope": "openid profile email",
    }
    assert json.loads(saved.read_text())["refresh_token"] == "new-refresh"
    assert saved.stat().st_mode & 0o777 == 0o600


def test_optional_refresh_fields(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    record = json.loads(saved.read_text())
    record["expires_at"] = 0
    saved.write_text(json.dumps(record))
    updated = grant(id_token="opaque")
    del updated["refresh_token"]
    monkeypatch.setattr(auth, "post", Mock(return_value=(200, updated)))
    assert auth.access_token(str(saved)) == (updated["access_token"], "test-account")
    assert json.loads(saved.read_text())["refresh_token"] == "fixture-refresh"


@pytest.mark.parametrize(
    "reply",
    [
        (200, {}),
        (200, grant(access_token="malformed")),
        (
            200,
            grant(id_token=jwt(**{"https://api.openai.com/auth": {"chatgpt_account_id": "other"}})),
        ),
        (401, {"error": "private"}),
        (503, {"error": "private"}),
    ],
)
def test_failed_refresh_leaves_file_intact(
    saved: Path, reply: tuple[int, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = json.dumps({**grant(), "expires_at": 1})
    saved.write_text(original)
    monkeypatch.setattr(auth, "post", Mock(return_value=reply))
    with pytest.raises(OverviewError) as error:
        auth.access_token(str(saved))
    assert "private" not in str(error.value)
    assert saved.read_text() == original


def test_failed_atomic_save(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = saved.read_bytes()
    monkeypatch.setattr(auth.os, "replace", Mock(side_effect=OSError("private")))
    with pytest.raises(OverviewError):
        auth.save_login(str(saved), grant(refresh_token="changed"))
    assert saved.read_bytes() == original
    assert sorted(p.name for p in saved.parent.iterdir()) == ["auth.json", "auth.json.lock"]


def test_no_implicit_login_or_insecure_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(auth, "post", Mock(side_effect=AssertionError))
    target = tmp_path / "auth.json"
    with pytest.raises(OverviewError, match="sign-in"):
        auth.access_token(str(target))
    target.write_text(json.dumps(grant()))
    target.chmod(0o644)
    with pytest.raises(OverviewError, match="permissions"):
        auth.access_token(str(target))
    target.chmod(0o600)
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(OverviewError, match="permissions"):
        auth.access_token(str(link))
    with pytest.raises(OverviewError, match="timed out"):
        auth.access_token(str(target), deadline=time.monotonic() - 1)


def test_oauth_http_encoding_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    factory = Mock()
    monkeypatch.setattr(auth, "HTTPSConnection", factory)
    connection = factory.return_value
    response = connection.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"ok":true}'
    body = {"code": "foo+bar&baz"}
    assert auth.post("/oauth/token", body, form=True) == (200, {"ok": True})
    factory.assert_called_with("auth.openai.com", timeout=30)
    assert parse_qs(connection.request.call_args.kwargs["body"]) == {"code": ["foo+bar&baz"]}
    response.status = 403
    response.read.return_value = b'{"error":"access_denied","message":"private"}'
    assert auth.post("/poll", body) == (403, {"error": "access_denied"})
    assert json.loads(connection.request.call_args.kwargs["body"]) == body
    response.status = 404
    response.read.return_value = b"private"
    assert auth.post("/poll", body) == (404, {})
    response.status = 200
    with pytest.raises(OverviewError, match="authorization"):
        auth.post("/poll", body)
    assert connection.close.call_count == 4
