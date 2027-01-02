"""Configuration for credentials on bus HTTP and WebSocket edges."""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

from khonliang_bus.auth import _TOKEN_RE, lifecycle_headers
from khonliang_bus.context import _TOKEN_FILE_ENV, _origin_credentials_suppressed, bus_request_headers

logger = logging.getLogger(__name__)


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
    mode: Literal["off", "warn", "enforce"] = "off"

    def __post_init__(self) -> None:
        if self.mode not in ("off", "warn", "enforce"):
            raise ValueError("invalid edge mode (expected off, warn or enforce)")


def file_credential_provider(
    path: str | os.PathLike[str], *, audience: Literal["bus", "lifecycle"] = "bus",
) -> CredentialProvider:
    """Read an explicitly selected credential file for one audience, supporting rotation."""
    credential_path = Path(path).expanduser()

    def read_credential(request: EdgeRequest) -> str | None:
        if request.audience == audience:
            return credential_path.read_text(encoding="ascii").strip()
        return None

    return read_credential


def _edge_config(edge: EdgeConfig | None) -> EdgeConfig:
    return edge if edge is not None else EdgeConfig(mode=os.environ.get("KHONLIANG_EDGE_MODE", "off"))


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
                legacy = lifecycle_headers(request.bus_url) if request.audience == "lifecycle" else bus_request_headers()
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
    if (edge.mode == "enforce" or edge.credential_provider is not None or provider_failed
            or (request.audience == "bus" and not suppressed and os.environ.get(_TOKEN_FILE_ENV))):
        raise EdgeAuthError("bus edge credential unavailable")
    if edge.mode == "warn":
        logger.warning("Bus edge credential unavailable (%s audience)", request.audience)
    return {}
