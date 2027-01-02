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
import logging
import os
import socket
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import httpx
import websockets

from khonliang_bus.context import _TOKEN_FILE_ENV, _read_environment_token
from khonliang_bus.edge import (
    EdgeAuthError, EdgeConfig, EdgeRequest, _edge_config, _edge_headers, _validate_bus_url,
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
    _validate_bus_url(bus_url)
    return UDS_HTTP_BASE if uds_path(bus_url) is not None else bus_url.rstrip("/")


class _BusTokenAuth(httpx.Auth):
    def __init__(self, bus_url: str, edge: EdgeConfig | None, lifecycle: bool) -> None:
        self.bus_url = bus_url
        self.base = httpx.URL(http_base(bus_url))
        self.edge = _edge_config(edge)
        self.audience = "lifecycle" if lifecycle else "bus"
        if not lifecycle:
            # Scrub the injected origin token before any children launch.
            _read_environment_token()

    def _apply(self, request: httpx.Request) -> None:
        authorization = request.headers.pop("Authorization", None)
        target = request.url
        if (target.scheme, target.host, target.port) != (
            self.base.scheme, self.base.host, self.base.port
        ) or target.userinfo:
            raise EdgeAuthError("HTTP request does not target the configured bus")
        request.headers.update(_edge_headers(
            self.edge, EdgeRequest(self.bus_url, request.method, target.path, self.audience),
            authorization, url=str(target),
        ))
        request.extensions["khonliang_edge_checked"] = self

    def check_applied(self, request: httpx.Request) -> None:
        if request.extensions.pop("khonliang_edge_checked", None) is not self:
            request.headers.pop("Authorization", None)
            raise EdgeAuthError("bus HTTP authentication must not be bypassed")

    async def async_check_applied(self, request: httpx.Request) -> None:
        self.check_applied(request)

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        self._apply(request)
        try:
            yield request
        finally:
            request.headers.pop("Authorization", None)

    async def async_auth_flow(
        self, request: httpx.Request,
    ) -> AsyncGenerator[httpx.Request, httpx.Response]:
        if self.edge.credential_provider is not None or os.environ.get(_TOKEN_FILE_ENV):
            await asyncio.to_thread(self._apply, request)
        else:
            self._apply(request)
        try:
            yield request
        finally:
            request.headers.pop("Authorization", None)


def _edge_response_error(response: httpx.Response) -> str | None:
    if response.has_redirect_location:
        return "bus HTTP redirects are not allowed"
    if response.status_code in (401, 403):
        return f"bus HTTP authorization rejected (HTTP {response.status_code})"
    return None


def _check_response(response: httpx.Response) -> None:
    if error := _edge_response_error(response):
        response.close()
        raise EdgeAuthError(error, status_code=response.status_code)


async def _async_check_response(response: httpx.Response) -> None:
    if error := _edge_response_error(response):
        await response.aclose()
        raise EdgeAuthError(error, status_code=response.status_code)


def async_http_client(
    bus_url: str, timeout: float | httpx.Timeout,
    *, edge: EdgeConfig | None = None, lifecycle: bool = False,
) -> httpx.AsyncClient:
    """Create an authenticated async client pinned to a single bus endpoint."""
    auth = _BusTokenAuth(bus_url, edge, lifecycle)
    path = uds_path(bus_url)
    transport = httpx.AsyncHTTPTransport(uds=path, trust_env=False) if path is not None else None
    return httpx.AsyncClient(
        base_url=auth.base, transport=transport, timeout=timeout, auth=auth, trust_env=False,
        event_hooks={"request": [auth.async_check_applied], "response": [_async_check_response]},
    )


def http_client(
    bus_url: str, timeout: float | httpx.Timeout,
    *, edge: EdgeConfig | None = None, lifecycle: bool = False,
) -> httpx.Client:
    """Create an authenticated synchronous client pinned to a single bus endpoint."""
    auth = _BusTokenAuth(bus_url, edge, lifecycle)
    path = uds_path(bus_url)
    transport = httpx.HTTPTransport(uds=path, trust_env=False) if path is not None else None
    return httpx.Client(
        base_url=auth.base, transport=transport, timeout=timeout, auth=auth, trust_env=False,
        event_hooks={"request": [auth.check_applied], "response": [_check_response]},
    )


def ws_url(bus_url: str, path: str) -> str:
    """WebSocket URL for ``path``: ws(s) twin of the TCP address, or
    ``ws://localhost<path>`` for UDS (the socket is dialled separately)."""
    parsed = urlparse(http_base(bus_url) + path)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunparse(parsed._replace(scheme=scheme))


# websockets DEBUG logging includes the full handshake and its Authorization.
_ws_logger = logging.Logger("khonliang_bus.websocket", level=logging.CRITICAL + 1)


class _EdgeWebSocket(websockets.connect):
    def process_redirect(self, exc: Exception) -> Exception:
        return exc  # The credential may only travel to the configured endpoint.

    def __await__(self):
        status_code = None
        try:
            return (yield from super().__await__())
        except websockets.InvalidStatus as exc:
            status_code = exc.response.status_code
            message = f"bus WebSocket handshake rejected (HTTP {status_code})"
        except websockets.InvalidHandshake:
            message = "invalid bus WebSocket handshake"
        raise EdgeAuthError(message, status_code=status_code)


def ws_connect(bus_url: str, path: str, *, edge: EdgeConfig | None = None):
    """Open a WebSocket with the same credential policy as HTTP."""
    if not path.startswith("/") or path.startswith("//"):
        raise EdgeAuthError("invalid bus WebSocket path")
    uri = ws_url(bus_url, path)
    sock = uds_path(bus_url)
    headers = _edge_headers(_edge_config(edge), EdgeRequest(
        bus_url, "GET", urlparse(uri).path, "bus",
    ), url=uri)
    options = {"unix": True, "path": sock} if sock is not None else {}
    return _EdgeWebSocket(uri, additional_headers=headers, proxy=None, logger=_ws_logger, **options)
