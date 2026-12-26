import pytest

from run_agent import AIAgent as _AIAgent  # noqa: F401
from agent import process_bootstrap
from agent.agent_runtime_helpers import create_openai_client

from agent.nous_proxy_routing import resolve_nous_primary_client_config


URL_ENV = "HERMES_NOUS_PROXY_BASE_URL"
TOKEN_ENV = "HERMES_PROXY_TOKEN"
UPSTREAM = "https://inference-api.nousresearch.com/v1"
PROXY = "http://127.0.0.1:8645/v1"
UPSTREAM_KEY = "nous-upstream-oauth"
PROXY_TOKEN = "test-local-proxy-caller-token"


def _mock_profile_secrets(monkeypatch, values):
    import agent.secret_scope as secret_scope

    def fake_get_secret(name, default=None):
        return values.get(name, default)

    monkeypatch.setattr(secret_scope, "get_secret", fake_get_secret)


def _resolve(values, provider="nous", api_mode="chat_completions"):
    return resolve_nous_primary_client_config(
        provider, api_mode, UPSTREAM, UPSTREAM_KEY
    )


def test_without_proxy_override_preserves_upstream_and_oauth_key(monkeypatch):
    _mock_profile_secrets(monkeypatch, {URL_ENV: None})

    assert _resolve({}) == (UPSTREAM, UPSTREAM_KEY)


def test_proxy_route_uses_separate_caller_token(monkeypatch):
    _mock_profile_secrets(
        monkeypatch, {URL_ENV: PROXY, TOKEN_ENV: PROXY_TOKEN}
    )

    assert _resolve({}) == (PROXY, PROXY_TOKEN)


def test_trailing_slash_is_normalized(monkeypatch):
    _mock_profile_secrets(
        monkeypatch, {URL_ENV: PROXY + "/", TOKEN_ENV: PROXY_TOKEN}
    )

    assert _resolve({}) == (PROXY, PROXY_TOKEN)


def test_other_provider_does_not_read_proxy_secrets(monkeypatch):
    import agent.secret_scope as secret_scope

    def unexpected(*args, **kwargs):
        raise AssertionError("Proxy secrets must not be read for other providers")

    monkeypatch.setattr(secret_scope, "get_secret", unexpected)

    assert resolve_nous_primary_client_config(
        "openrouter", "chat_completions", UPSTREAM, UPSTREAM_KEY
    ) == (UPSTREAM, UPSTREAM_KEY)


def test_native_anthropic_messages_does_not_read_proxy_secrets(monkeypatch):
    import agent.secret_scope as secret_scope

    def unexpected(*args, **kwargs):
        raise AssertionError("Native Anthropic requests must bypass this proxy")

    monkeypatch.setattr(secret_scope, "get_secret", unexpected)

    assert resolve_nous_primary_client_config(
        "nous", "anthropic_messages", UPSTREAM, UPSTREAM_KEY
    ) == (UPSTREAM, UPSTREAM_KEY)


@pytest.mark.parametrize("value", [
    "https://127.0.0.1:8645/v1",
    "http://localhost:8645/v1",
    "http://example.com:8645/v1",
    "http://127.0.0.1:8645/messages",
    "http://127.0.0.1/v1",
    "http://user@127.0.0.1:8645/v1",
    "http://127.0.0.1:8645/v1?key=test",
    "http://127.0.0.1:99999/v1",
])
def test_invalid_proxy_urls_are_rejected(monkeypatch, value):
    _mock_profile_secrets(
        monkeypatch, {URL_ENV: value, TOKEN_ENV: PROXY_TOKEN}
    )

    with pytest.raises(RuntimeError, match=URL_ENV):
        _resolve({})


@pytest.mark.parametrize("value", [
    None, "", " leading", "trailing ",
    "line\nbreak", "non-ascii-é", "control-\x01",
])
def test_missing_or_invalid_proxy_tokens_fail_closed(monkeypatch, value):
    _mock_profile_secrets(monkeypatch, {URL_ENV: PROXY, TOKEN_ENV: value})

    with pytest.raises(RuntimeError, match=TOKEN_ENV):
        _resolve({})


def test_internal_space_in_proxy_token_matches_server_contract(monkeypatch):
    token = "valid internal token"
    _mock_profile_secrets(monkeypatch, {URL_ENV: PROXY, TOKEN_ENV: token})

    assert _resolve({}) == (PROXY, token)


def test_unscoped_url_secret_error_is_not_suppressed(monkeypatch):
    import agent.secret_scope as secret_scope

    def unscoped_get_secret(name, default=None):
        raise secret_scope.UnscopedSecretError(name)

    monkeypatch.setattr(secret_scope, "get_secret", unscoped_get_secret)

    with pytest.raises(secret_scope.UnscopedSecretError):
        _resolve({})


def test_unscoped_token_secret_error_is_not_suppressed(monkeypatch):
    import agent.secret_scope as secret_scope

    def unscoped_get_secret(name, default=None):
        if name == URL_ENV:
            return PROXY
        raise secret_scope.UnscopedSecretError(name)

    monkeypatch.setattr(secret_scope, "get_secret", unscoped_get_secret)

    with pytest.raises(secret_scope.UnscopedSecretError):
        _resolve({})


def test_primary_client_factory_uses_profile_scoped_proxy_token(monkeypatch):
    from unittest.mock import MagicMock

    from agent.secret_scope import set_secret_scope, reset_secret_scope

    captured = {}

    def fake_openai(**kwargs):
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(process_bootstrap, "OpenAI", fake_openai)

    agent = MagicMock()
    agent.provider = "nous"
    agent.api_mode = "chat_completions"
    agent._build_keepalive_http_client.return_value = None
    agent._client_log_context.return_value = "nous-proxy-routing-test"
    agent.api_key = UPSTREAM_KEY

    client_kwargs = {
        "api_key": UPSTREAM_KEY,
        "base_url": UPSTREAM,
    }

    scope_token = set_secret_scope(
        {URL_ENV: PROXY, TOKEN_ENV: PROXY_TOKEN},
        profile_home="/tmp/hermes-nous-proxy-routing-test",
    )
    try:
        create_openai_client(
            agent, client_kwargs, reason="nous-proxy-routing-test", shared=False
        )

        assert captured["base_url"].rstrip("/") == PROXY
        assert captured["api_key"] == PROXY_TOKEN
        assert client_kwargs == {"api_key": UPSTREAM_KEY, "base_url": UPSTREAM}
        assert agent.api_key == UPSTREAM_KEY
    finally:
        reset_secret_scope(scope_token)
