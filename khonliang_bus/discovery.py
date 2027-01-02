"""Bus discovery + transport selection (fr_khonliang-bus-lib_042279e2).

``discover_bus`` MUST stay identical in resolution order and address forms to
khonliang-bus ``bus/discovery.py::discover_bus`` (re-exported by
``bus/mcp_adapter.py``); see khonliang-bus ``docs/bus-transport-contract.md``.

A bus address is either ``http(s)://host:port`` (TCP) or ``unix://<abspath>``
(Unix domain socket). The helpers below turn an address into an httpx client
plus a request base URL, and open WebSockets over the matching transport.
"""

from __future__ import annotations

import asyncio
import os
import socket
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import httpx
import websockets

from khonliang_bus.context import (
    _TOKEN_FILE_ENV,
    _origin_credentials_suppressed,
    _read_environment_token,
    bus_request_headers,
)

#: Well-known bus socket. None when there's no resolvable home (unset $HOME in
#: some containers) — UDS auto-discovery is then skipped and we fall back to TCP.
try:
    BUS_SOCK_PATH: Path | None = Path.home() / ".khonliang" / "bus.sock"
except (RuntimeError, OSError):  # pragma: no cover - no resolvable home
    BUS_SOCK_PATH = None

UNIX_SCHEME = "unix://"
#: Dummy base for HTTP over UDS: the transport dials the socket, httpx only
#: needs a scheme+host to build request URLs.
UDS_HTTP_BASE = "http://localhost"


def _socket_live(path: Path) -> bool:
    """Whether a bus is actually listening on the socket, not merely that the
    file exists. A stale socket must not win over a healthy TCP listener."""
    if not path.exists():
        return False
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.3)
    try:
        probe.connect(str(path))
        return True
    except OSError:
        return False
    finally:
        probe.close()


def discover_bus(explicit: str | None = None) -> str:
    """Resolve the bus address, first match wins:

    1. ``explicit`` (a ``--bus`` CLI arg),
    2. ``KHONLIANG_BUS_URL`` env var,
    3. ``~/.khonliang/bus.sock`` if a bus is LIVE on it → ``unix://<abspath>``,
    4. ``http://localhost:8787`` fallback.
    """
    if explicit:
        return explicit
    env = os.environ.get("KHONLIANG_BUS_URL")
    if env and env.strip():
        return env.strip()
    if BUS_SOCK_PATH is not None and _socket_live(BUS_SOCK_PATH):
        return f"unix://{BUS_SOCK_PATH}"
    return "http://localhost:8787"


def uds_path(bus_url: str) -> str | None:
    """Socket path for a ``unix://`` address, else None."""
    if bus_url.startswith(UNIX_SCHEME):
        return bus_url[len(UNIX_SCHEME):]
    return None


def http_base(bus_url: str) -> str:
    """Base URL to prefix request paths with (dummy host for UDS)."""
    return UDS_HTTP_BASE if uds_path(bus_url) is not None else bus_url.rstrip("/")


class _BusTokenAuth(httpx.Auth):
    def __init__(self) -> None:
        # Bus clients are created before the agent can dispatch a handler that
        # launches a child process. Capture and scrub the injected token now.
        _read_environment_token()

    @staticmethod
    def _needs_token(request: httpx.Request) -> bool:
        """Strip Authorization when credentials are suppressed; otherwise fill it if absent."""
        if _origin_credentials_suppressed():
            request.headers.pop("Authorization", None)
            return False
        return "Authorization" not in request.headers

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        if self._needs_token(request):
            request.headers.update(bus_request_headers())
        yield request

    async def async_auth_flow(
        self, request: httpx.Request,
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if self._needs_token(request):
            if os.environ.get(_TOKEN_FILE_ENV):
                headers = await asyncio.to_thread(bus_request_headers)
            else:
                headers = bus_request_headers()
            request.headers.update(headers)
        yield request


def async_http_client(bus_url: str, timeout: float | httpx.Timeout) -> httpx.AsyncClient:
    path = uds_path(bus_url)
    transport = httpx.AsyncHTTPTransport(uds=path) if path is not None else None
    return httpx.AsyncClient(transport=transport, timeout=timeout, auth=_BusTokenAuth())


def http_client(
    bus_url: str, timeout: float | httpx.Timeout, *, lifecycle: bool = False,
) -> httpx.Client:
    path = uds_path(bus_url)
    transport = httpx.HTTPTransport(uds=path) if path is not None else None
    if lifecycle:
        # The caller supplies only lifecycle credentials. Do not fall back
        # to the origin token or send the lifecycle token to a proxy.
        return httpx.Client(transport=transport, timeout=timeout, trust_env=False)
    return httpx.Client(transport=transport, timeout=timeout, auth=_BusTokenAuth())


def ws_url(bus_url: str, path: str) -> str:
    """WebSocket URL for ``path``: ws(s) twin of the TCP address, or
    ``ws://localhost<path>`` for UDS (the socket is dialled separately)."""
    parsed = urlparse(http_base(bus_url) + path)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse(parsed._replace(scheme=scheme))


def ws_connect(bus_url: str, path: str):
    """Open a bus WebSocket using the same origin credential as HTTP.

    Returns the awaitable / async-context-manager from ``websockets``.
    """
    uri = ws_url(bus_url, path)
    sock = uds_path(bus_url)
    headers = bus_request_headers()
    options = {"additional_headers": headers} if headers else {}
    if sock is None:
        return websockets.connect(uri, **options)
    return websockets.unix_connect(sock, uri=uri, **options)
