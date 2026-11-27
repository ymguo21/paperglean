import base64
import json
import stat
from contextlib import contextmanager
from datetime import datetime, timezone

import httpx
import pytest
import respx

from paperglean import check
from paperglean.cli import main
from paperglean.papers import openreview as paper_openreview
from paperglean.paths import shared_paths, user_paths
from paperglean.papers import openreview_auth as auth
from paperglean.sources import openreview

NOW = 1_800_000_000
DAY = 86400
LOGIN = f"{auth.API_URL}/login"
REFRESH = f"{auth.API_URL}/refreshToken"
COOKIE = "openreview.refreshToken"
ENV = {"OPENREVIEW_USERNAME": "offline-account", "OPENREVIEW_PASSWORD": "offline-password"}


def example_token(expiry, issued_at=None):
    claims = {"exp": expiry}
    if issued_at is not None:
        claims["iat"] = issued_at
    encoded = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"e30.{encoded}.synthetic"


def refresh_cookie(token):
    return {"Set-Cookie": f"{COOKIE}={token}; Domain=.openreview.net; Path=/; Secure; HttpOnly"}


def write_cache(path, token, refresh_token=None):
    payload = {"token": token}
    if refresh_token is not None:
        payload["refreshToken"] = refresh_token
    path.write_text(json.dumps(payload))
    path.chmod(0o600)


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(auth.time, "time", lambda: NOW)
    return shared_paths().openreview_token


@respx.mock
def test_cli_login_without_mfa_writes_both_tokens_to_private_cache(cache, monkeypatch, capsys):
    token = example_token(NOW + DAY, NOW)
    refresh_token = example_token(NOW + 30 * DAY, NOW)
    route = respx.post(LOGIN).respond(json={"token": token}, headers=refresh_cookie(refresh_token))

    def no_prompt(_):
        pytest.fail("A plain login should never prompt")

    monkeypatch.setattr(auth.getpass, "getpass", no_prompt)
    user_paths().directory.rmdir()
    monkeypatch.delenv("PAPERGLEAN_USER")
    shared_paths().env_file.write_text("".join(f"{name}={value}\n" for name, value in ENV.items()))
    assert main(["openreview-login"]) == 0
    assert json.loads(route.calls[0].request.content) == {
        "id": ENV["OPENREVIEW_USERNAME"], "password": ENV["OPENREVIEW_PASSWORD"],
    }
    assert json.loads(cache.read_text()) == {"token": token, "refreshToken": refresh_token}
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    result = capsys.readouterr()
    assert "OpenReview login complete" in result.out
    assert token not in result.out + result.err
    assert refresh_token not in result.out + result.err
    assert ENV["OPENREVIEW_PASSWORD"] not in result.out + result.err


@pytest.mark.parametrize("method", ["emailOtp", "totp"])
@respx.mock
def test_login_completes_mfa_challenge(cache, monkeypatch, method):
    pending = {"mfaPendingToken": "synthetic-pending", "method": method}
    body = {"mfaPending": True, "mfaMethods": ["totp", "emailOtp"], "preferredMethod": method}
    respx.post(LOGIN).respond(json={**body, **pending})
    challenge = respx.post(f"{auth.API_URL}/mfa/challenge").respond(json={})
    token = example_token(NOW + DAY, NOW)
    refresh_token = example_token(NOW + 30 * DAY, NOW)
    verify = respx.post(f"{auth.API_URL}/mfa/verify").respond(
        json={"token": token}, headers=refresh_cookie(refresh_token),
    )
    monkeypatch.setattr(auth.sys.stdin, "isatty", lambda: True)

    def read_code(prompt):
        assert "code" in prompt
        assert challenge.called == (method == "emailOtp")
        return "offline-code"

    monkeypatch.setattr(auth.getpass, "getpass", read_code)
    assert auth.login_and_cache(ENV) == datetime.fromtimestamp(NOW + DAY, timezone.utc)
    if method == "emailOtp":
        assert json.loads(challenge.calls[0].request.content) == pending
    assert json.loads(verify.calls[0].request.content) == {**pending, "code": "offline-code"}
    assert json.loads(cache.read_text()) == {"token": token, "refreshToken": refresh_token}


@respx.mock
def test_login_accepts_a_refresh_token_in_json(cache):
    token = example_token(NOW + DAY, NOW)
    refresh_token = example_token(NOW + 30 * DAY, NOW)
    respx.post(LOGIN).respond(json={"token": token, "refreshToken": refresh_token})
    auth.login_and_cache(ENV)
    assert json.loads(cache.read_text()) == {"token": token, "refreshToken": refresh_token}


@respx.mock
def test_headless_login_stops_when_code_is_needed(cache, monkeypatch):
    respx.post(LOGIN).respond(json={
        "mfaPending": True, "mfaPendingToken": "synthetic-pending", "mfaMethods": ["emailOtp"],
    })
    monkeypatch.setattr(auth.sys.stdin, "isatty", lambda: False)
    with pytest.raises(auth.OpenReviewCodeRequired, match="verification code.*paperglean openreview-login"):
        auth.login_and_cache(ENV)
    assert not cache.exists()


@respx.mock
def test_cached_token_passes_to_adapter_without_password_login(cache):
    token = example_token(NOW + 604800)
    login = respx.post(LOGIN).respond(json={"token": token})
    auth.login_and_cache(ENV)
    adapter = openreview.OpenReviewAdapter("iclr-2026", {}, env=ENV)
    assert adapter.client.headers["Authorization"] == f"Bearer {token}"
    assert adapter.client is adapter.client
    assert login.call_count == 1


@respx.mock
def test_refresh_waits_until_half_the_actual_lifetime(cache, monkeypatch):
    issued_at = NOW - 15 * DAY // 24
    original = example_token(issued_at + 2 * DAY, issued_at)
    refresh_token = example_token(NOW + 30 * DAY, issued_at)
    renewed = example_token(NOW + 2 * DAY, NOW)
    write_cache(cache, original, refresh_token)
    route = respx.post(REFRESH).respond(json={"token": renewed})
    assert auth.cached_token() == original
    assert not route.called
    monkeypatch.setattr(auth.time, "time", lambda: issued_at + DAY)
    assert auth.cached_token() == renewed
    assert route.call_count == 1
    assert json.loads(cache.read_text()) == {"token": renewed, "refreshToken": refresh_token}


@pytest.mark.parametrize("remaining", [3600, -1])
@respx.mock
def test_refresh_uses_current_cookie_and_saves_rotation(cache, monkeypatch, remaining):
    original = example_token(NOW + remaining, NOW - DAY)
    refresh_token = example_token(NOW + 30 * DAY, NOW - DAY)
    renewed = example_token(NOW + DAY, NOW)
    rotated = example_token(NOW + 31 * DAY, NOW)
    write_cache(cache, original, refresh_token)
    locked = False
    lock_directory = auth.lock_directory

    @contextmanager
    def lock(directory):
        nonlocal locked
        assert directory == cache.parent
        with lock_directory(directory):
            locked = True
            try:
                yield
            finally:
                assert json.loads(cache.read_text()) == {"token": renewed, "refreshToken": rotated}
                locked = False

    def refresh(request):
        assert locked
        assert request.headers["cookie"] == f"{COOKIE}={refresh_token}"
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"token": renewed}, headers=refresh_cookie(rotated))

    monkeypatch.setattr(auth, "lock_directory", lock)
    route = respx.post(REFRESH).mock(side_effect=refresh)
    assert auth.cached_token() == renewed
    assert auth.cached_token() == renewed
    assert route.call_count == 1
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600


@respx.mock
def test_refresh_rereads_cache_after_locking(cache, monkeypatch):
    write_cache(cache, example_token(NOW - 1, NOW - DAY), example_token(NOW + 25 * DAY, NOW - DAY))
    renewed = example_token(NOW + DAY, NOW)
    rotated = example_token(NOW + 30 * DAY, NOW)
    lock_directory = auth.lock_directory

    @contextmanager
    def lock(directory):
        with lock_directory(directory):
            write_cache(cache, renewed, rotated)
            yield

    monkeypatch.setattr(auth, "lock_directory", lock)
    route = respx.post(REFRESH)
    assert auth.cached_token() == renewed
    assert not route.called


@pytest.mark.parametrize("status", [400, 401, 403, 503])
@respx.mock
def test_failed_refresh_warns_once_and_uses_access_token_until_expiry(cache, monkeypatch, caplog, status):
    token = example_token(NOW + 3600, NOW - DAY)
    refresh_token = example_token(NOW + 30 * DAY, NOW - DAY)
    write_cache(cache, token, refresh_token)
    route = respx.post(REFRESH).respond(status, json={"message": f"Sensitive data {refresh_token}"})
    assert auth.cached_token() == auth.cached_token() == token
    monkeypatch.setattr(auth.time, "time", lambda: NOW + 3600)
    with pytest.raises(auth.OpenReviewAuthError, match="expired.*paperglean openreview-login") as error:
        auth.cached_token()
    assert refresh_token not in str(error.value)
    assert route.call_count == 1
    assert caplog.text.count("OpenReview token refresh failed") == 1
    assert f"HTTP {status}" in caplog.text
    assert auth.LOGIN_COMMAND in caplog.text
    assert token not in caplog.text and refresh_token not in caplog.text


@respx.mock
def test_refresh_lock_failure_warns_once_and_uses_access_token_until_expiry(cache, monkeypatch, caplog):
    token = example_token(NOW + 3600, NOW - DAY)
    write_cache(cache, token, example_token(NOW + 30 * DAY, NOW - DAY))

    def lock_directory(_):
        raise OSError("lock unavailable")

    monkeypatch.setattr(auth, "lock_directory", lock_directory)
    route = respx.post(REFRESH)
    assert auth.cached_token() == auth.cached_token() == token
    monkeypatch.setattr(auth.time, "time", lambda: NOW + 3600)
    with pytest.raises(auth.OpenReviewAuthError, match="expired.*paperglean openreview-login"):
        auth.cached_token()
    assert not route.called
    assert caplog.text.count("OpenReview token refresh failed") == 1
    assert auth.LOGIN_COMMAND in caplog.text


@respx.mock
def test_unchanged_access_token_is_reused_until_it_expires(cache, monkeypatch):
    token = example_token(NOW + 3600, NOW - DAY)
    refresh_token = example_token(NOW + 30 * DAY, NOW - DAY)
    renewed = example_token(NOW + DAY, NOW + 3600)
    write_cache(cache, token, refresh_token)
    route = respx.post(REFRESH)
    route.side_effect = [httpx.Response(200, json={"token": value}) for value in (token, renewed)]
    assert auth.cached_token() == auth.cached_token() == token
    assert route.call_count == 1
    monkeypatch.setattr(auth.time, "time", lambda: NOW + 3600)
    assert auth.cached_token() == renewed
    assert route.call_count == 2


@respx.mock
def test_legacy_cache_warns_once_near_expiry_and_works_until_expiry(cache, monkeypatch, caplog):
    token = example_token(NOW + DAY)
    write_cache(cache, token)
    route = respx.post(REFRESH)
    assert auth.cached_token() == token
    assert not caplog.records
    monkeypatch.setattr(auth.time, "time", lambda: NOW + DAY - 3600)
    assert auth.cached_token(refresh=False) == token
    assert auth.cached_token() == auth.cached_token() == token
    monkeypatch.setattr(auth.time, "time", lambda: NOW + DAY)
    with pytest.raises(auth.OpenReviewAuthError, match="expired.*paperglean openreview-login"):
        auth.cached_token()
    assert not route.called
    assert caplog.text.count("OpenReview token refresh failed") == 1
    assert auth.LOGIN_COMMAND in caplog.text


@respx.mock
def test_paper_lookup_uses_refreshed_token(cache):
    renewed = example_token(NOW + DAY, NOW)
    write_cache(cache, example_token(NOW - 1), example_token(NOW + 30 * DAY))
    refresh = respx.post(REFRESH).respond(json={"token": renewed})
    notes = respx.get(f"{auth.API_URL}/notes", params={"id": "test-note"}).respond(
        json={"notes": [{"id": "test-note"}]},
    )
    assert paper_openreview.lookup("test-note").openreview_id == "test-note"
    assert refresh.call_count == 1
    assert notes.calls.last.request.headers["authorization"] == f"Bearer {renewed}"


@pytest.mark.parametrize("has_refresh_token", [True, False])
def test_check_reports_cache_expiries_without_tokens(cache, monkeypatch, has_refresh_token):
    token = example_token(NOW + DAY)
    refresh_token = example_token(NOW + 30 * DAY) if has_refresh_token else None
    write_cache(cache, token, refresh_token)
    monkeypatch.setattr(openreview.OpenReviewAdapter, "fetch", lambda *args, **kwargs: iter(()))
    detail = check._openreview()
    access_expiry = datetime.fromtimestamp(NOW + DAY, timezone.utc)
    assert f"access token expires {access_expiry:%Y-%m-%d %H:%M UTC}" in detail
    if has_refresh_token:
        expiry = datetime.fromtimestamp(NOW + 30 * DAY, timezone.utc)
        assert f"refresh token cached, expires {expiry:%Y-%m-%d %H:%M UTC}" in detail
        assert refresh_token not in detail
    else:
        assert "no refresh token cached" in detail
    assert token not in detail


@pytest.mark.parametrize("state", ["missing", "expired"])
@respx.mock
def test_missing_or_expired_session_fails_without_interactive_login(cache, state):
    if state == "expired":
        write_cache(cache, example_token(NOW - 1))
    adapter = openreview.OpenReviewAdapter("iclr-2026", {}, env=ENV)
    with pytest.raises(auth.OpenReviewAuthError, match=rf"{state}.*paperglean openreview-login"):
        list(adapter.fetch(limit=1))
