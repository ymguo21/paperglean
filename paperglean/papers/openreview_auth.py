"""Interactive OpenReview login and unattended session refresh."""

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

from .host import login_command, state_dir
from .locks import lock_directory
from .rate import PacingError, source_client

API_URL = "https://api2.openreview.net"
LOGIN_COMMAND = login_command()  # read on import, after the host is configured
_REFRESH_COOKIE = "openreview.refreshToken"
_LEGACY_REFRESH_WINDOW = 2 * 60 * 60
_CODE_PROMPTS = {
    "totp": "OpenReview authenticator code: ",
    "emailOtp": "OpenReview code sent by email: ",
}
_log = logging.getLogger(__name__)


def _token_path() -> Path:
    return state_dir() / "openreview_token.json"


class OpenReviewAuthError(RuntimeError):
    """An authentication failure safe to report to the user or run log."""


class OpenReviewCodeRequired(OpenReviewAuthError):
    """Interactive verification is needed to finish an OpenReview login."""


@dataclass(frozen=True)
class _Token:
    value: str = field(repr=False)
    expires_at: int
    issued_at: int | None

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
            issued_at = claims.get("iat")
        except (ValueError, TypeError, KeyError):
            raise OpenReviewAuthError("OpenReview returned an invalid session token.") from None
        return cls(value, expires_at, issued_at if type(issued_at) is int and issued_at < expires_at else None)

    def needs_refresh(self) -> bool:
        """Refresh in the second half of the token lifetime, or the last two hours without iat."""
        window = _LEGACY_REFRESH_WINDOW if self.issued_at is None else (self.expires_at - self.issued_at) / 2
        return self.expires_at - time.time() <= window


@dataclass(frozen=True)
class _Session:
    access: _Token
    refresh_token: str | None = field(default=None, repr=False)


_failed_refreshes: dict[Path, _Session] = {}
_unchanged_refreshes: dict[Path, _Session] = {}


def _save_session(path: Path, session: _Session) -> None:
    temporary = None
    try:
        payload = {"token": session.access.value}
        if session.refresh_token:
            payload["refreshToken"] = session.refresh_token
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".openreview-", delete=False) as stream:
            temporary = Path(stream.name)
            os.fchmod(stream.fileno(), 0o600)
            json.dump(payload, stream)
        temporary.replace(path)
    except OSError:
        raise OpenReviewAuthError("Could not save the OpenReview token cache.") from None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _post(
    client: httpx.Client, endpoint: str, action: str, **kwargs: Any
) -> tuple[dict[str, Any], httpx.Cookies]:
    try:
        response = client.post(endpoint, **kwargs)
    except PacingError as exc:
        raise OpenReviewAuthError(str(exc)) from None
    except httpx.RequestError:
        raise OpenReviewAuthError(f"Could not reach OpenReview to {action}.") from None
    if not response.is_success:
        status = response.status_code
        if endpoint == "/login" and status == 403:
            raise OpenReviewAuthError("OpenReview refused API login (HTTP 403).")
        raise OpenReviewAuthError(f"OpenReview could not {action} (HTTP {status}).")
    try:
        payload = response.json()
    except ValueError:
        raise OpenReviewAuthError(f"OpenReview returned an invalid response while trying to {action}.") from None
    if not isinstance(payload, dict):
        raise OpenReviewAuthError(f"OpenReview returned an invalid response while trying to {action}.")
    return payload, response.cookies


def _client() -> httpx.Client:
    return source_client(base_url=API_URL, timeout=30)


def _verify(client: httpx.Client, pending: dict[str, Any]) -> tuple[dict[str, Any], httpx.Cookies]:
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


def _response_session(
    payload: dict[str, Any], cookies: httpx.Cookies, previous_refresh: str | None = None
) -> _Session:
    access = _Token.parse(payload.get("token"))
    if access.expires_at <= time.time():
        raise OpenReviewAuthError("OpenReview returned an expired session token.")
    refresh_token = cookies.get(_REFRESH_COOKIE) or payload.get("refreshToken")
    return _Session(access, refresh_token if isinstance(refresh_token, str) and refresh_token else previous_refresh)


def login_and_cache(env: Mapping[str, str], path: Path | None = None) -> datetime:
    """Log in using configured credentials and return the access token's expiry."""
    username = env.get("OPENREVIEW_USERNAME")
    password = env.get("OPENREVIEW_PASSWORD")
    if not username or not password:
        raise OpenReviewAuthError(
            "Set OPENREVIEW_USERNAME and OPENREVIEW_PASSWORD in the user .env file or the environment."
        )
    with _client() as client:
        result, cookies = _post(client, "/login", "sign in", json={"id": username, "password": password})
        if result.get("mfaPending"):
            result, cookies = _verify(client, result)
    session = _response_session(result, cookies)
    path = path or _token_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with lock_directory(path.parent):
            _save_session(path, session)
    except OSError:
        raise OpenReviewAuthError("Could not save the OpenReview token cache.") from None
    return datetime.fromtimestamp(session.access.expires_at, timezone.utc)


def _read_session(path: Path) -> _Session:
    try:
        with path.open() as stream:
            if S_IMODE(os.fstat(stream.fileno()).st_mode) != 0o600:
                raise OpenReviewAuthError(f"The OpenReview token cache must have mode 600. {LOGIN_COMMAND}")
            payload = json.load(stream)
            if not isinstance(payload, dict):
                raise ValueError
            token = payload["token"]
            refresh_token = payload.get("refreshToken")
            if refresh_token is not None and (not isinstance(refresh_token, str) or not refresh_token):
                raise ValueError
    except FileNotFoundError:
        raise OpenReviewAuthError(f"The OpenReview token cache is missing. {LOGIN_COMMAND}") from None
    except (ValueError, TypeError, KeyError, OSError):
        raise OpenReviewAuthError(f"Could not read the OpenReview token cache. {LOGIN_COMMAND}") from None
    try:
        return _Session(_Token.parse(token), refresh_token)
    except OpenReviewAuthError:
        raise OpenReviewAuthError(f"The OpenReview token cache is invalid. {LOGIN_COMMAND}") from None


def session_status(path: Path | None = None) -> str:
    """Report cached token expiry times without making an API request."""
    session = _read_session(path or _token_path())
    access_expiry = datetime.fromtimestamp(session.access.expires_at, timezone.utc)
    details = f"access token expires {access_expiry:%Y-%m-%d %H:%M UTC}"
    if not session.refresh_token:
        return f"no refresh token cached, {details}"
    try:
        refresh_expiry = datetime.fromtimestamp(_Token.parse(session.refresh_token).expires_at, timezone.utc)
    except (OpenReviewAuthError, OverflowError, OSError, ValueError):
        return f"refresh token cached with unknown expiry, {details}"
    return f"refresh token cached, expires {refresh_expiry:%Y-%m-%d %H:%M UTC}, {details}"


def _valid_access(session: _Session) -> str:
    if session.access.expires_at <= time.time():
        raise OpenReviewAuthError(f"The OpenReview access token has expired. {LOGIN_COMMAND}")
    return session.access.value


def _refresh_failed(path: Path, session: _Session, reason: str) -> str:
    if _failed_refreshes.get(path) != session:
        _failed_refreshes[path] = session
        _log.warning("OpenReview token refresh failed. %s %s", reason, LOGIN_COMMAND)
    return _valid_access(session)


def _refresh_access(path: Path, session: _Session) -> str:
    if _failed_refreshes.get(path) == session:
        return _valid_access(session)
    if _unchanged_refreshes.get(path) == session and session.access.expires_at > time.time():
        return session.access.value
    refresh_token = session.refresh_token
    if not refresh_token:
        return _refresh_failed(path, session, "No OpenReview refresh token is cached.")
    try:
        with _client() as client:
            client.cookies.set(_REFRESH_COOKIE, refresh_token)
            result, cookies = _post(client, "/refreshToken", "refresh the session")
        updated = _response_session(result, cookies, refresh_token)
        _save_session(path, updated)
    except OpenReviewAuthError as error:
        return _refresh_failed(path, session, str(error))
    _failed_refreshes.pop(path, None)
    if updated.access.expires_at <= session.access.expires_at:
        _unchanged_refreshes[path] = updated
    else:
        _unchanged_refreshes.pop(path, None)
    return updated.access.value


def cached_token(path: Path | None = None, *, refresh: bool = True) -> str:
    """Read a usable access token, refreshing it when due."""
    path = path or _token_path()
    session = _read_session(path)
    if not refresh or _failed_refreshes.get(path) == session:
        return _valid_access(session)
    if not session.access.needs_refresh():
        return session.access.value
    try:
        with lock_directory(path.parent):
            session = _read_session(path)
            if not session.access.needs_refresh():
                return session.access.value
            return _refresh_access(path, session)
    except OSError:
        return _refresh_failed(path, session, "Could not lock the OpenReview token cache.")
