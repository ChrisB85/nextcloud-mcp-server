"""Centralized HTTP client factory for Nextcloud connections.

All outbound connections to Nextcloud (API calls, OIDC endpoints) should use
these factories to ensure consistent SSL/TLS configuration from environment
variables (NEXTCLOUD_VERIFY_SSL, NEXTCLOUD_CA_BUNDLE).
"""

import asyncio
from collections.abc import Callable, Hashable, Mapping
from types import MappingProxyType
from typing import Any, TypeVar
from weakref import WeakKeyDictionary

import httpx2

from .config import get_nextcloud_http_keepalive, get_nextcloud_ssl_verify

#: Sent on every request to Nextcloud. ``OCS-APIRequest: true`` is how a
#: non-browser client identifies itself: OCS routes refuse requests without it
#: (``meta.statuscode: 997``), it exempts app routes from the CSRF check, and on
#: ``#[CORS]`` app routes it stops ``CORSMiddleware`` from logging the session
#: out and re-authenticating -- the path that 404s Tables v1 on Nextcloud 33
#: (GH #1664). This is the only place the header is spelled; per-request
#: headers merge over it. Read-only for the same reason as
#: ``ocs.OCS_REQUEST_HEADERS``: every client shares this one object.
NEXTCLOUD_DEFAULT_HEADERS: Mapping[str, str] = MappingProxyType(
    {"OCS-APIRequest": "true"}
)


def nextcloud_httpx_client(**kwargs: Any) -> httpx2.AsyncClient:
    """Create an httpx2.AsyncClient with Nextcloud SSL settings and headers applied.

    Reads NEXTCLOUD_VERIFY_SSL and NEXTCLOUD_CA_BUNDLE from the environment
    via ``get_nextcloud_ssl_verify()``. Caller-supplied ``verify`` kwarg
    takes precedence if explicitly provided. ``NEXTCLOUD_DEFAULT_HEADERS``
    are client defaults; caller-supplied ``headers`` are merged over them.

    Nextcloud-specific: build clients for other services (Qdrant, the
    embedding gateway, document processors, ...) with ``httpx2.AsyncClient``
    directly. The configured OIDC provider is the one sanctioned exception,
    because it shares Nextcloud's TLS settings; it ignores the extra header.

    Args:
        **kwargs: Forwarded to ``httpx2.AsyncClient()``.

    Returns:
        Configured ``httpx2.AsyncClient``.
    """
    kwargs.setdefault("verify", get_nextcloud_ssl_verify())
    # httpx2.Headers: case-insensitive override, and accepts every header shape
    # httpx2 does (mapping, Headers, list of tuples).
    headers = httpx2.Headers(NEXTCLOUD_DEFAULT_HEADERS)
    headers.update(kwargs.get("headers") or {})
    kwargs["headers"] = headers
    return httpx2.AsyncClient(**kwargs)


def nextcloud_httpx_transport(**kwargs: Any) -> httpx2.AsyncHTTPTransport:
    """Create an httpx2.AsyncHTTPTransport with Nextcloud SSL settings applied.

    Used by ``NextcloudClient`` which wraps the transport in
    ``AsyncDisableCookieTransport``.

    When ``NEXTCLOUD_HTTP_KEEPALIVE=false`` the transport is built with
    ``Limits(max_keepalive_connections=0)`` so every request opens a fresh
    connection instead of reusing a pooled keep-alive one. This prevents a
    truncated/desynced response from poisoning a pooled connection and
    silently returning empty bytes on later reads (see #965). A
    caller-supplied ``limits`` kwarg takes precedence.

    Both ``get_nextcloud_ssl_verify()`` and ``get_nextcloud_http_keepalive()``
    are read eagerly here. That is correct because a transport is built once per
    client lifetime; a future refactor that builds transports per-request would
    turn these into per-request ``get_settings()`` calls and should cache them.

    Args:
        **kwargs: Forwarded to ``httpx2.AsyncHTTPTransport()``.

    Returns:
        Configured ``httpx2.AsyncHTTPTransport``.
    """
    kwargs.setdefault("verify", get_nextcloud_ssl_verify())
    if not get_nextcloud_http_keepalive():
        kwargs.setdefault("limits", httpx2.Limits(max_keepalive_connections=0))
    return httpx2.AsyncHTTPTransport(**kwargs)


T = TypeVar("T")

#: Connection pools shared by every Nextcloud client built on one event loop.
#: Keyed by loop because pooled connections belong to the loop that opened
#: them; a loop that goes away takes its pools with it.
_POOLS: "WeakKeyDictionary[asyncio.AbstractEventLoop, dict[Hashable, Any]]" = (
    WeakKeyDictionary()
)


def loop_shared(key: Hashable, make: Callable[[], T]) -> T:
    """Return the pool stored under *key* for the running loop, making it once.

    The multi-user modes build a client per request; sharing the pool keeps
    the TLS handshake and SSL context off every call. Only connections are
    shared -- credentials, headers and cookies stay with each client and
    request. Without a running loop (a client built in sync code) there is
    nothing to share with, so the caller gets a fresh one.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return make()
    pools = _POOLS.setdefault(loop, {})
    if key not in pools:
        pools[key] = make()
    return pools[key]


class Unclosable:
    """A shared session that a client's ``close()`` must not close.

    Delegates everything to *session* except ``close``/``aclose``: the pool
    outlives each per-request client, and one client closing it -- caldav
    also does so on its own when it retries a 401 -- would break every other
    user's requests.
    """

    def __init__(self, session: Any) -> None:
        self._session = session

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def close(self) -> None:
        pass

    async def aclose(self) -> None:
        pass
