"""Bus-assigned request origin and outbound request metadata."""

from __future__ import annotations

import logging
import os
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


_request_context: ContextVar[RequestContext | None] = ContextVar(
    "khonliang_bus_request_context", default=None,
)


def current_request() -> RequestContext | None:
    """Return the active handler's context, if any."""
    return _request_context.get()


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


def _read_file_token(path: str) -> str:
    global _file_token
    with _token_lock:
        try:
            stat = os.stat(path)
        except OSError:
            _file_token = None
            _warn_unreadable_file(path)
            return ""
        # Detect rewrites and atomic replacements, including chmod changes.
        key = (path, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino)
        if _file_token is not None and _file_token[0] == key:
            return _file_token[1]
        try:
            token = Path(path).read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            _warn_unreadable_file(path)
            token = ""
        _file_token = (key, token)
        return token


def _origin_credentials_suppressed() -> bool:
    request = current_request()
    return request is not None and request.transport != "ws"


def bus_request_headers() -> dict[str, str]:
    """Return the bus bearer header, except during untrusted direct dispatch."""
    if _origin_credentials_suppressed():
        return {}
    token = _read_environment_token()
    if not token and (path := os.environ.get(_TOKEN_FILE_ENV)):
        token = _read_file_token(path)
    return {"Authorization": f"Bearer {token}"} if token else {}


def bus_request_fields() -> dict[str, str]:
    """Return the active parent trace as top-level fields for /v1/request."""
    request = current_request()
    return {"parent_trace_id": request.trace_id} if request and request.trace_id else {}
