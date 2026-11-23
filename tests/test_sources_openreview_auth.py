import base64
import json
import stat
from datetime import datetime, timezone

import httpx
import pytest
import respx

from paperglean.cli import main
from paperglean.paths import shared_paths, user_paths
from paperglean.sources import openreview, openreview_auth as auth

NOW = 1_800_000_000
LOGIN = f"{auth.API_URL}/login"
REFRESH = f"{auth.API_URL}/refreshToken"
ENV = {"OPENREVIEW_USERNAME": "offline-account", "OPENREVIEW_PASSWORD": "offline-password"}


def example_token(expiry):
    claims = base64.urlsafe_b64encode(json.dumps({"exp": expiry}).encode()).decode().rstrip("=")
    return f"e30.{claims}.synthetic"


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(auth.time, "time", lambda: NOW)
    return shared_paths().openreview_token


@respx.mock
def test_cli_login_without_mfa_writes_private_token_cache(cache, monkeypatch, capsys):
    token = example_token(NOW + 604800)
    route = respx.post(LOGIN).respond(json={"token": token})

    def no_prompt(_):
        pytest.fail("A plain login should never prompt")

    monkeypatch.setattr(auth.getpass, "getpass", no_prompt)
    user_paths().directory.rmdir()
    monkeypatch.delenv("PAPERGLEAN_USER")
    shared_paths().env_file.write_text("".join(f"{name}={value}\n" for name, value in ENV.items()))
    assert main(["openreview-login"]) == 0
    assert json.loads(route.calls[0].request.content) == {
        "id": ENV["OPENREVIEW_USERNAME"], "password": ENV["OPENREVIEW_PASSWORD"], "expiresIn": 604800,
    }
    assert json.loads(cache.read_text()) == {"token": token}
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600
    result = capsys.readouterr()
    assert "OpenReview login complete" in result.out
    assert token not in result.out + result.err
    assert ENV["OPENREVIEW_PASSWORD"] not in result.out + result.err


@pytest.mark.parametrize("method", ["emailOtp", "totp"])
@respx.mock
def test_login_completes_mfa_challenge(cache, monkeypatch, method):
    pending = {"mfaPendingToken": "synthetic-pending", "method": method}
    body = {"mfaPending": True, "mfaMethods": ["totp", "emailOtp"], "preferredMethod": method}
    respx.post(LOGIN).respond(json={**body, **pending})
    challenge = respx.post(f"{auth.API_URL}/mfa/challenge").respond(json={})
    verify = respx.post(f"{auth.API_URL}/mfa/verify").respond(json={"token": example_token(NOW + 3600)})
    monkeypatch.setattr(auth.sys.stdin, "isatty", lambda: True)

    def read_code(prompt):
        assert "code" in prompt
        assert challenge.called == (method == "emailOtp")
        return "offline-code"

    monkeypatch.setattr(auth.getpass, "getpass", read_code)
    assert auth.login_and_cache(ENV) == datetime.fromtimestamp(NOW + 3600, timezone.utc)
    if method == "emailOtp":
        assert json.loads(challenge.calls[0].request.content) == pending
    assert json.loads(verify.calls[0].request.content) == {**pending, "code": "offline-code"}
    assert "offline-code" not in cache.read_text()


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
def test_refresh_replaces_an_unexpired_token_near_expiry(cache):
    original = example_token(NOW + 3600)
    renewed = example_token(NOW + 86400)
    respx.post(LOGIN).respond(json={"token": original})

    def refresh(request):
        assert request.headers["cookie"] == f"openreview.accessToken={original}"
        return httpx.Response(200, json={"token": renewed})

    respx.post(REFRESH).mock(side_effect=refresh)
    auth.login_and_cache(ENV)
    assert auth.cached_token() == renewed
    assert json.loads(cache.read_text()) == {"token": renewed}
    assert stat.S_IMODE(cache.stat().st_mode) == 0o600


@pytest.mark.parametrize("state", ["missing", "expired"])
@respx.mock
def test_missing_or_expired_session_fails_without_interactive_login(cache, state):
    if state == "expired":
        cache.write_text(json.dumps({"token": example_token(NOW - 1)}))
        cache.chmod(0o600)
    adapter = openreview.OpenReviewAdapter("iclr-2026", {}, env=ENV)
    with pytest.raises(auth.OpenReviewAuthError, match=rf"{state}.*paperglean openreview-login"):
        list(adapter.fetch(limit=1))
