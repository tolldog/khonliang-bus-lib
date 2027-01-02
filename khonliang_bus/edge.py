"""Configuration for credentials on bus HTTP and WebSocket edges."""
from __future__ import annotations

import logging
import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

from khonliang_bus.auth import _TOKEN_RE, lifecycle_headers
from khonliang_bus.context import _TOKEN_FILE_ENV, _bus_request_headers, _origin_credentials_suppressed

logger = logging.getLogger(__name__)
_MAX_CREDENTIAL_BYTES = 4096
_warned_routes: dict[tuple[int, str], object] = {}


class EdgeAuthError(RuntimeError):
    """A credential was unavailable, rejected, or unsafe to send."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class EdgeRequest:
    """Credential selection input; never contains headers or query parameters."""

    bus_url: str
    method: str
    path: str
    audience: Literal["bus", "lifecycle"]


CredentialProvider = Callable[[EdgeRequest], str | None]


@dataclass(frozen=True)
class EdgeConfig:
    credential_provider: CredentialProvider | None = field(default=None, repr=False)
    mode: Literal["off", "warn", "enforce"] = "warn"

    def __post_init__(self) -> None:
        if self.mode not in ("off", "warn", "enforce"):
            raise ValueError("invalid edge mode (expected off, warn or enforce)")


def file_credential_provider(
    path: str | os.PathLike[str], *, audience: Literal["bus", "lifecycle"] = "bus",
) -> CredentialProvider:
    """Read an explicitly selected credential file for one audience, supporting rotation."""
    credential_path = Path(path).expanduser()

    def read_credential(request: EdgeRequest) -> str | None:
        if request.audience != audience:
            return None
        fd = os.open(credential_path, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, "rb", buffering=0) as credential:
            metadata = os.fstat(fd)
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_mode & 0o027:
                raise EdgeAuthError("unsafe bus credential file permissions or type")
            if metadata.st_size > _MAX_CREDENTIAL_BYTES:
                raise EdgeAuthError("bus credential file exceeds 4 KiB")
            return credential.read(_MAX_CREDENTIAL_BYTES).decode("ascii").strip()

    return read_credential


def _edge_config(edge: EdgeConfig | None) -> EdgeConfig:
    return edge if edge is not None else EdgeConfig(mode=os.environ.get("KHONLIANG_EDGE_MODE", "warn"))


def _warn_missing_credential(request: EdgeRequest, url: str) -> None:
    if request.audience == "lifecycle":
        route_class = "lifecycle"
    elif url.startswith(("ws://", "wss://")):
        route_class = "WebSocket"
    elif request.path == "/v1/health":
        route_class = "readiness"
    else:
        route_class = "HTTP"
    key = (os.getpid(), route_class)
    if key not in _warned_routes:
        marker = object()
        if _warned_routes.setdefault(key, marker) is marker:
            logger.warning("Bus edge credential unavailable (%s)", route_class)


def _validate_bus_url(bus_url: str) -> None:
    try:
        address = urlsplit(bus_url)
        if (address.scheme in ("http", "https") and address.hostname
                and address.username is None and address.password is None
                and not address.query and not address.fragment):
            # Accessing the port also detects malformed endpoint configuration.
            address.port
            return
        if (address.scheme == "unix" and not address.netloc and address.path.startswith("/")
                and not address.query and not address.fragment):
            return
    except ValueError:
        pass
    raise EdgeAuthError("invalid bus endpoint; credentials belong in headers only")


def _edge_headers(
    edge: EdgeConfig, request: EdgeRequest, authorization: str | None = None,
    *, url: str,
) -> dict[str, str]:
    suppressed = request.audience == "bus" and _origin_credentials_suppressed()
    provider_failed = False
    if suppressed:
        if authorization is not None:
            raise EdgeAuthError("bus credential is not available to direct dispatch")
    else:
        try:
            if edge.credential_provider is not None:
                token = edge.credential_provider(request)
                authorization = f"Bearer {token}" if isinstance(token, str) and _TOKEN_RE.fullmatch(token) else None
            elif authorization is None:
                legacy = (
                    lifecycle_headers(request.bus_url) if request.audience == "lifecycle"
                    else _bus_request_headers(warn_unreadable_file=edge.mode == "off")
                )
                authorization = legacy.get("Authorization")
        except Exception:
            # A provider or an error opening its credential file may echo sensitive data.
            authorization = None
            provider_failed = True
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not _TOKEN_RE.fullmatch(token):
            raise EdgeAuthError("invalid bus bearer credential")
        if token in unquote(url):
            raise EdgeAuthError("bus bearer credential must not appear in a URL")
        return {"Authorization": authorization}
    if edge.mode == "warn":
        _warn_missing_credential(request, url)
    if (edge.mode == "enforce" or edge.credential_provider is not None or provider_failed
            or (edge.mode == "warn" and request.audience == "bus"
                and not suppressed and os.environ.get(_TOKEN_FILE_ENV))):
        raise EdgeAuthError("bus edge credential unavailable")
    return {}
