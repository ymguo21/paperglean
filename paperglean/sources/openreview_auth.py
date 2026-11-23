"""Interactive OpenReview login and unattended access-token reuse."""

import base64
import getpass
import json
import logging
import os
import sys
import tempfile
import time
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from stat import S_IMODE
from typing import Any

import httpx

from paperglean.paths import shared_paths

API_URL = "https://api2.openreview.net"
LOGIN_COMMAND = "Run `paperglean openreview-login` in a terminal."
_LOGIN_LIFETIME = 7 * 24 * 60 * 60
_REFRESH_WINDOW = 2 * 24 * 60 * 60
_CODE_PROMPTS = {
    "totp": "OpenReview authenticator code: ",
    "emailOtp": "OpenReview code sent by email: ",
}
_log = logging.getLogger(__name__)


class OpenReviewAuthError(RuntimeError):
    """An authentication failure safe to report to the user or run log."""


class OpenReviewCodeRequired(OpenReviewAuthError):
    """Interactive verification is needed to finish an OpenReview login."""


@dataclass(frozen=True)
class _Token:
    value: str = field(repr=False)
    expires_at: int

    @classmethod
    def parse(cls, value: Any) -> "_Token":
        try:
            if not isinstance(value, str):
                raise ValueError
            _, encoded, _ = value.split(".")
            claims = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
            expires_at = claims["exp"]
            if type(expires_at) is not int:
                raise ValueError
        except (ValueError, TypeError, KeyError):
            raise OpenReviewAuthError("OpenReview returned an invalid session token.") from None
        return cls(value, expires_at)


def _save_token(path: Path, token: _Token) -> None:
    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".openreview-", delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            json.dump({"token": token.value}, stream)
        temporary.replace(path)
    except OSError:
        raise OpenReviewAuthError("Could not save the OpenReview token cache.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _post(
    client: httpx.Client, endpoint: str, action: str, **kwargs: Any
) -> dict[str, Any]:
    try:
        response = client.post(endpoint, **kwargs)
    except httpx.RequestError:
        raise OpenReviewAuthError(f"Could not reach OpenReview to {action}.") from None
    if not response.is_success:
        status = response.status_code
        if endpoint == "/refreshToken" and status in (401, 403):
            raise OpenReviewAuthError(f"OpenReview rejected the cached token. {LOGIN_COMMAND}")
        if endpoint == "/login" and status == 403:
            raise OpenReviewAuthError("OpenReview refused API login (HTTP 403).")
        raise OpenReviewAuthError(f"OpenReview could not {action} (HTTP {status}).")
    try:
        payload = response.json()
    except ValueError:
        raise OpenReviewAuthError(f"OpenReview returned an invalid response while trying to {action}.") from None
    if not isinstance(payload, dict):
        raise OpenReviewAuthError(f"OpenReview returned an invalid response while trying to {action}.")
    return payload


def _client() -> httpx.Client:
    return httpx.Client(base_url=API_URL, timeout=30, headers={"User-Agent": "paperglean/0.1"})


def _verify(client: httpx.Client, pending: dict[str, Any]) -> dict[str, Any]:
    methods = pending.get("mfaMethods") or ()
    preferred = pending.get("preferredMethod")
    method = next((option for option in (preferred, *_CODE_PROMPTS) if option in _CODE_PROMPTS and option in methods), None)
    if method is None:
        raise OpenReviewAuthError("OpenReview did not offer a terminal verification method (authenticator or email).")
    if not sys.stdin.isatty():
        raise OpenReviewCodeRequired(f"OpenReview requires a two-factor verification code. {LOGIN_COMMAND}")
    pending_token = pending.get("mfaPendingToken")
    if not isinstance(pending_token, str) or not pending_token:
        raise OpenReviewAuthError("OpenReview did not return a pending verification session.")
    challenge = {"mfaPendingToken": pending_token, "method": method}
    if method == "emailOtp":
        _post(client, "/mfa/challenge", "send a verification code", json=challenge)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            code = getpass.getpass(_CODE_PROMPTS[method]).strip()
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        raise OpenReviewCodeRequired(f"OpenReview verification was interrupted. {LOGIN_COMMAND}") from None
    if not code:
        raise OpenReviewCodeRequired(f"An OpenReview verification code is required. {LOGIN_COMMAND}")
    return _post(client, "/mfa/verify", "verify the code", json={**challenge, "code": code})


def login_and_cache(env: Mapping[str, str], path: Path | None = None) -> datetime:
    """Log in using configured credentials and return the cached token's expiry."""
    username = env.get("OPENREVIEW_USERNAME")
    password = env.get("OPENREVIEW_PASSWORD")
    if not username or not password:
        raise OpenReviewAuthError(
            "Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD in the user .env file or the environment."
        )
    with _client() as client:
        result = _post(client, "/login", "sign in", json={
            "id": username, "password": password, "expiresIn": _LOGIN_LIFETIME,
        })
        if result.get("mfaPending"):
            result = _verify(client, result)
    token = _Token.parse(result.get("token"))
    if token.expires_at <= time.time():
        raise OpenReviewAuthError("OpenReview returned an expired session token.")
    _save_token(path or shared_paths().openreview_token, token)
    return datetime.fromtimestamp(token.expires_at, timezone.utc)


def cached_token(path: Path | None = None, *, refresh: bool = True) -> str:
    """Read a valid cached token and refresh it when it is near expiry."""
    path = path or shared_paths().openreview_token
    try:
        with path.open() as stream:
            if S_IMODE(os.fstat(stream.fileno()).st_mode) != 0o600:
                raise OpenReviewAuthError(f"The OpenReview token cache must have mode 600. {LOGIN_COMMAND}")
            token = _Token.parse(json.load(stream)["token"])
    except FileNotFoundError:
        raise OpenReviewAuthError(f"The OpenReview token cache is missing. {LOGIN_COMMAND}") from None
    except (ValueError, TypeError, KeyError, OSError):
        raise OpenReviewAuthError(f"Could not read the OpenReview token cache. {LOGIN_COMMAND}") from None
    except OpenReviewAuthError as error:
        if str(error).endswith(LOGIN_COMMAND):
            raise
        raise OpenReviewAuthError(f"The OpenReview token cache is invalid. {LOGIN_COMMAND}") from None
    remaining = token.expires_at - time.time()
    if remaining <= 0:
        raise OpenReviewAuthError(f"The OpenReview token has expired. {LOGIN_COMMAND}")
    if not refresh or remaining > _REFRESH_WINDOW:
        return token.value
    with _client() as client:
        client.cookies.set("openreview.accessToken", token.value)
        try:
            response = _post(client, "/refreshToken", "refresh the session")
            replacement = _Token.parse(response.get("token"))
        except OpenReviewAuthError as error:
            if str(error).endswith(LOGIN_COMMAND):
                raise
            _log.warning("OpenReview token refresh failed. Using the current token until it expires.")
            return token.value
    if replacement.expires_at <= token.expires_at:
        return token.value
    _save_token(path, replacement)
    return replacement.value
