"""Bus-assigned request origin and outbound request metadata."""

from __future__ import annotations

import os
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Metadata supplied by the bus for one dispatched request."""

    trace_id: str | None
    session_id: str | None
    origin: str
    principal: str | None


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


def bus_request_headers() -> dict[str, str]:
    """Return the Authorization header for a request to the bus, if configured."""
    token = os.environ.get("KHONLIANG_BUS_TOKEN", "").strip()
    if not token and (path := os.environ.get("KHONLIANG_BUS_TOKEN_FILE")):
        try:
            token = Path(path).read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            # Unavailable credentials are equivalent to no credentials.
            return {}
    return {"Authorization": f"Bearer {token}"} if token else {}


def bus_request_fields() -> dict[str, str]:
    """Return the active parent trace as top-level fields for /v1/request."""
    request = current_request()
    return {"parent_trace_id": request.trace_id} if request and request.trace_id else {}
