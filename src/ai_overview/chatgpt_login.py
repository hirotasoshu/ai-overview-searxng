"""Interactive ChatGPT device sign-in, adapted from LiteLLM (see LiteLLM.LICENSE.txt)."""

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

from .chatgpt import CLIENT_ID, post, save_login
from .errors import OverviewError

_DEVICE = "/api/accounts/deviceauth"


def _seconds(value: Any) -> int:
    if not re.fullmatch(r"[0-9]{1,6}", str(value)) or int(value) <= 0:
        raise OverviewError("provider_auth", "Invalid device sign-in timer.")
    return int(value)


def _timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise OverviewError("provider_auth", "Device code expired. Start sign-in again.")
    return min(30, remaining)


def _login(path: str) -> None:
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise OverviewError("provider_auth", "Device sign-in requires an interactive terminal.")
    if not Path(path).is_absolute():
        raise OverviewError("configuration", "Provide an absolute path for the credentials file.")
    status, device = post(f"{_DEVICE}/usercode", {"client_id": CLIENT_ID})
    code = device.get("user_code") or device.get("usercode")
    device_id = device.get("device_auth_id")
    if (
        status != 200
        or not isinstance(device_id, str)
        or not device_id
        or not isinstance(code, str)
        or not re.fullmatch(r"[a-zA-Z0-9-]{1,64}", code)
    ):
        raise OverviewError("provider_auth", "ChatGPT did not issue a device code.")
    interval = max(5, _seconds(device.get("interval", 5)))
    deadline = time.monotonic() + min(900, _seconds(device.get("expires_in", 900)))
    print(
        f"Open https://auth.openai.com/codex/device and enter {code}.\n"
        "Keep this code private. Only approve a sign-in you started.",
        file=sys.stderr,
        flush=True,
    )
    while True:
        status, reply = post(
            f"{_DEVICE}/token",
            {"device_auth_id": device_id, "user_code": code},
            timeout=_timeout(deadline),
        )
        if status == 200:
            break
        error = reply.get("error")
        if error == "slow_down":
            interval += 5
        elif error in ("access_denied", "expired_token") or (
            status not in (403, 404) and error != "authorization_pending"
        ):
            raise OverviewError("provider_auth", "Device sign-in was declined or interrupted.")
        time.sleep(min(interval, max(0, deadline - time.monotonic())))

    for name in ("authorization_code", "code_challenge", "code_verifier"):
        if not isinstance(reply.get(name), str) or not reply[name]:
            raise OverviewError("provider_auth", "Incomplete device authorization.")
    status, tokens = post(
        "/oauth/token",
        {
            "client_id": CLIENT_ID,
            "grant_type": "authorization_code",
            "code": reply["authorization_code"],
            "code_verifier": reply["code_verifier"],
            "redirect_uri": "https://auth.openai.com/deviceauth/callback",
        },
        form=True,
        timeout=_timeout(deadline),
    )
    if status != 200:
        raise OverviewError("provider_auth", "Could not complete ChatGPT sign-in.")
    save_login(path, tokens)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("credentials_file", help="Absolute path to the plugin's private auth.json")
    args = parser.parse_args(argv)
    try:
        _login(args.credentials_file)
    except KeyboardInterrupt:
        print("Device sign-in cancelled.", file=sys.stderr)
        return 130
    except OverviewError as error:
        print(error.message, file=sys.stderr)
        return 1
    except (OSError, ValueError):
        print("Could not complete sign-in or save credentials.", file=sys.stderr)
        return 1
    print("ChatGPT sign-in saved.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
