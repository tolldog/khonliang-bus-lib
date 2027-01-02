"""Bus-assigned request origin and outbound request metadata."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal

logger = logging.getLogger(__name__)

_TOKEN_ENV = "KHONLIANG_BUS_ORIGIN_TOKEN"
_TOKEN_FILE_ENV = "KHONLIANG_BUS_ORIGIN_TOKEN_FILE"

_token_lock = Lock()
_environment_token = ""
_file_token: tuple[tuple[str, int, int, int, int], str] | None = None
_warned_files: set[str] = set()


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Bus metadata and local delivery transport for one dispatched request."""

    trace_id: str | None
    session_id: str | None
    origin: str
    principal: str | None
    transport: Literal["http", "ws"] = "http"


@dataclass(frozen=True, slots=True)
class _RequestBinding:
    context: RequestContext
    websocket_frame: dict | None


_request_binding: ContextVar[_RequestBinding | None] = ContextVar(
    "khonliang_bus_request_binding", default=None,
)


@contextmanager
def _request_scope(msg: dict, *, from_websocket: bool = False) -> Iterator[None]:
    current = _request_binding.get()
    # Only reuse trust for the exact frame handed to the connector callback.
    # The handler itself does not carry that binding into nested dispatches.
    if not from_websocket and current is not None and current.websocket_frame is msg:
        context = current.context
    else:
        context = RequestContext(
            trace_id=msg.get("trace_id"),
            session_id=msg.get("session_id"),
            origin=(msg.get("origin") or "unknown") if from_websocket else "unknown",
            principal=msg.get("principal") if from_websocket else None,
            transport="ws" if from_websocket else "http",
        )
    token = _request_binding.set(_RequestBinding(context, msg if from_websocket else None))
    try:
        yield
    finally:
        _request_binding.reset(token)


def current_request() -> RequestContext | None:
    """Return the active handler's context, if any."""
    binding = _request_binding.get()
    return binding.context if binding is not None else None


def current_origin() -> str:
    """Return the bus-assigned origin, defaulting to untrusted."""
    request = current_request()
    return request.origin if request is not None else "unknown"


def origin_is_trusted(origin: str | None = None) -> bool:
    """Only agent and operator origins can receive private content."""
    return (current_origin() if origin is None else origin) in ("agent", "operator")


def _read_environment_token() -> str:
    global _environment_token
    with _token_lock:
        token = os.environ.pop(_TOKEN_ENV, "").strip()
        if token and not _environment_token:
            _environment_token = token
        return _environment_token


def _reset_tokens_after_fork() -> None:
    global _token_lock, _environment_token, _file_token, _warned_files
    _token_lock = Lock()
    _environment_token = ""
    _file_token = None
    _warned_files = set()
    os.environ.pop(_TOKEN_ENV, None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_tokens_after_fork)


def _warn_unreadable_file(path: str) -> None:
    if path not in _warned_files:
        _warned_files.add(path)
        logger.warning("Unable to read bus origin token file %r", path)


def _read_file_token(path: str, *, warn_unreadable_file: bool) -> str:
    global _file_token
    with _token_lock:
        try:
            stat = os.stat(path)
        except OSError:
            _file_token = None
            if warn_unreadable_file:
                _warn_unreadable_file(path)
            return ""
        # Detect rewrites and atomic replacements, including chmod changes.
        key = (path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino)
        if _file_token is not None and _file_token[0] == key:
            return _file_token[1]
        try:
            token = Path(path).read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            _file_token = None
            if warn_unreadable_file:
                _warn_unreadable_file(path)
            return ""
        _file_token = (key, token)
        return token


def _origin_credentials_suppressed() -> bool:
    """Suppress credentials for direct dispatch, not for work outside a request."""
    request = current_request()
    return request is not None and request.transport != "ws"


def _bus_request_headers(*, warn_unreadable_file: bool) -> dict[str, str]:
    if _origin_credentials_suppressed():
        return {}
    token = _read_environment_token()
    if not token and (path := os.environ.get(_TOKEN_FILE_ENV)):
        token = _read_file_token(path, warn_unreadable_file=warn_unreadable_file)
    return {"Authorization": f"Bearer {token}"} if token else {}


def bus_request_headers() -> dict[str, str]:
    """Return the bus bearer header, except during untrusted direct dispatch."""
    return _bus_request_headers(warn_unreadable_file=True)


def bus_request_fields() -> dict[str, str]:
    """Return the active parent trace as top-level fields for /v1/request."""
    request = current_request()
    return {"parent_trace_id": request.trace_id} if request and request.trace_id else {}
