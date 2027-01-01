"""ChatGPT device credentials, compatible with LiteLLM's ChatGPT provider.

Adapted from BerriAI/litellm, litellm/llms/chatgpt/{authenticator,common_utils}.py
at 3a9adf2d93c410b4872e6293d731121d0e5ae83b. See LiteLLM.LICENSE.txt.
Only the operator CLI can begin a login. Search workers can refresh a saved grant.
"""

import base64
import fcntl
import json
import os
import stat
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException, HTTPSConnection
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlencode

from .errors import OverviewError

# Public OAuth client identifier used by LiteLLM for the device flow.
CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
SKEW = 60
MAX_BYTES = 128 * 1024
SIGN_IN = "ChatGPT needs a new device sign-in on the server."


def post(
    path: str, data: dict[str, str], *, form: bool = False, timeout: float = 30
) -> tuple[int, dict[str, Any]]:
    """Talk only to the OAuth host. Never follow redirects or log raw responses."""
    conn = HTTPSConnection("auth.openai.com", timeout=timeout)
    try:
        body = urlencode(data) if form else json.dumps(data)
        mime = "application/x-www-form-urlencoded" if form else "application/json"
        conn.request("POST", path, body=body, headers={"Content-Type": mime})
        response = conn.getresponse()
        raw = response.read(MAX_BYTES + 1)
        try:
            result = json.loads(raw) if len(raw) <= MAX_BYTES else None
        except (ValueError, RecursionError):
            result = None
        if response.status != 200:
            error = result.get("error") if isinstance(result, dict) else None
            if error in ("access_denied", "expired_token", "authorization_pending", "slow_down"):
                return response.status, {"error": error}
            return response.status, {}
        if isinstance(result, dict):
            return response.status, result
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        conn.close()
    raise OverviewError("connection", "Could not complete ChatGPT authorization.")


def _claims(token: str) -> dict[str, Any]:
    # Expiry and account routing hints only. The provider authenticates the bearer.
    try:
        payload = token.split(".")[1]
        value = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if isinstance(value, dict):
            return value
    except (ValueError, IndexError, RecursionError):
        pass
    return {}


def _text(value: object) -> str:
    if isinstance(value, str) and value.isascii() and value.isprintable() and not value.isspace():
        return value
    return ""


def _account(data: dict[str, Any]) -> Optional[str]:
    account = _text(data.get("account_id"))
    if account:
        return account
    for field in ("id_token", "access_token"):
        auth = _claims(_text(data.get(field))).get("https://api.openai.com/auth")
        if isinstance(auth, dict) and (account := _text(auth.get("chatgpt_account_id"))):
            return account
    return None


def _expiry(data: dict[str, Any]) -> float:
    value = data.get("expires_at")
    if value is None:
        value = _claims(_text(data.get("access_token"))).get("exp")
    if isinstance(value, (int, float)) and 0 < value < 10**12:
        return float(value)
    return 0


def _record(tokens: dict[str, Any], previous: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    old = previous or {}
    record: dict[str, Any] = {
        "access_token": _text(tokens.get("access_token")),
        "id_token": _text(tokens.get("id_token")),
        "refresh_token": _text(tokens.get("refresh_token")) or _text(old.get("refresh_token")),
    }
    if not all(record.values()):
        raise OverviewError("provider_auth", "Incomplete ChatGPT token response.")
    account = _account(record)
    if previous and account and _account(old) not in (None, account):
        raise OverviewError("provider_auth", "The ChatGPT account changed. Sign in again.")
    record["account_id"] = account or _account(old)
    expiry = _expiry(record)
    lifetime = tokens.get("expires_in")
    if not expiry and isinstance(lifetime, (int, float)) and 0 < lifetime < 10**9:
        expiry = time.time() + lifetime
    if expiry <= time.time():
        raise OverviewError("provider_auth", "Invalid ChatGPT token expiry.")
    record["expires_at"] = expiry
    return record


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OverviewError("timeout", "ChatGPT authorization timed out.")
    return remaining


@contextmanager
def _locked(path: Path, deadline: float) -> Iterator[None]:
    # The lock must survive replacement of auth.json, including across workers.
    try:
        if not path.is_absolute() or path.parent.stat().st_mode & 0o022:
            raise OSError
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        with os.fdopen(os.open(str(path) + ".lock", flags, 0o600), "r+b") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(min(0.05, _remaining(deadline)))
            _remaining(deadline)
            yield
    except (OSError, ValueError):
        raise OverviewError(
            "configuration", "Check the ChatGPT credentials directory and file permissions."
        ) from None


def _read(path: Path) -> dict[str, Any]:
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
                raise OSError
            raw = f.read(MAX_BYTES + 1)
        if len(raw) <= MAX_BYTES:
            record = json.loads(raw)
            if isinstance(record, dict):
                return record
    except (FileNotFoundError, ValueError, RecursionError):
        pass
    raise OverviewError("provider_auth", SIGN_IN)


def _write(path: Path, record: dict[str, Any]) -> None:
    # mkstemp uses 0600. A failed write leaves the previous file intact.
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(record, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_login(path: str, tokens: dict[str, Any]) -> None:
    target = Path(path)
    with _locked(target, time.monotonic() + 30):
        _write(target, _record(tokens))


def access_token(path: str, *, deadline: Optional[float] = None) -> tuple[str, Optional[str]]:
    """Read fresh credentials from disk or rotate once under an interprocess lock."""
    target = Path(path)
    if deadline is None:
        deadline = time.monotonic() + 30
    with _locked(target, deadline):
        record = _read(target)
        access = _text(record.get("access_token"))
        if access and time.time() < _expiry(record) - SKEW:
            return access, _account(record)
        refresh = _text(record.get("refresh_token"))
        if not refresh:
            raise OverviewError("provider_auth", SIGN_IN)
        status, tokens = post(
            "/oauth/token",
            {
                "client_id": CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh,
                "scope": "openid profile email",
            },
            timeout=min(30, _remaining(deadline)),
        )
        if status in (400, 401, 403):
            raise OverviewError("provider_auth", SIGN_IN)
        if status != 200:
            raise OverviewError("connection", "ChatGPT authorization is temporarily unavailable.")
        replacement = _record(tokens, record)
        _write(target, replacement)
        return replacement["access_token"], replacement["account_id"]
