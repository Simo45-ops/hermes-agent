"""Profile-scoped routing for primary Nous Chat Completions clients.

The upstream Nous OAuth credential belongs to the local proxy adapter.
The OpenAI client uses a separate caller token to authenticate to that proxy.
"""

from __future__ import annotations

from urllib.parse import urlsplit


_PROXY_URL_ENV = "HERMES_NOUS_PROXY_BASE_URL"
_PROXY_TOKEN_ENV = "HERMES_PROXY_TOKEN"


def _proxy_token_is_sendable(token: object) -> bool:
    """Match the local proxy server's Authorization-header token requirements."""
    return (
        isinstance(token, str)
        and bool(token)
        and token.isascii()
        and token == token.strip()
        and not any(ord(char) < 0x20 or ord(char) == 0x7F for char in token)
    )


def resolve_nous_primary_client_config(
    provider: str,
    api_mode: str,
    upstream_base_url: str,
    upstream_api_key: object,
) -> tuple[str, object]:
    """Resolve the primary client URL and API key for an optional local proxy.

    Only Nous Chat Completions is eligible. Both settings are read through
    get_secret(), so a multiplexed request cannot borrow another profile's
    endpoint or caller token.

    The Nous OAuth credential is never replaced in the agent's runtime state;
    only the per-client kwargs copy receives the proxy caller token.
    """
    upstream = str(upstream_base_url or "").strip()

    if (
        str(provider or "").strip().lower() != "nous"
        or str(api_mode or "").strip().lower() != "chat_completions"
    ):
        return upstream, upstream_api_key

    from agent.secret_scope import get_secret

    configured_url = get_secret(_PROXY_URL_ENV)
    if configured_url is None or not str(configured_url).strip():
        return upstream, upstream_api_key

    candidate = str(configured_url).strip()

    try:
        parsed = urlsplit(candidate)
        port = parsed.port
    except ValueError as exc:
        raise RuntimeError(
            f"{_PROXY_URL_ENV} must be a valid local HTTP proxy URL."
        ) from exc

    valid_url = (
        parsed.scheme == "http"
        and parsed.hostname == "127.0.0.1"
        and port is not None
        and 1 <= port <= 65535
        and parsed.path.rstrip("/") == "/v1"
        and parsed.username is None
        and parsed.password is None
        and not parsed.query
        and not parsed.fragment
        and "?" not in candidate
        and "#" not in candidate
    )
    if not valid_url:
        raise RuntimeError(
            f"{_PROXY_URL_ENV} must use "
            "http://127.0.0.1:<port>/v1 with no credentials, query, or fragment."
        )

    proxy_token = get_secret(_PROXY_TOKEN_ENV)
    if not _proxy_token_is_sendable(proxy_token):
        raise RuntimeError(
            f"{_PROXY_TOKEN_ENV} must be configured as a non-empty, "
            "ASCII bearer token without whitespace or control characters "
            "when the Nous local proxy route is enabled."
        )

    return f"http://127.0.0.1:{port}/v1", proxy_token
