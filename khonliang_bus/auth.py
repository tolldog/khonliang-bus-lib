"""Bus token for the agent lifecycle routes (client side).

The bus requires ``Authorization: Bearer <token>`` on ``POST /v1/install``,
``DELETE /v1/install/{id}`` and ``POST /v1/install/{id}/{start,stop,restart}``
(bug_khonliang-bus_bd5d7d30). Resolution order and token syntax MUST stay
identical to khonliang-bus ``bus/auth.py``:

1. an explicit path (``--token-file``),
2. ``KHONLIANG_BUS_TOKEN_FILE`` env var,
3. ``KHONLIANG_BUS_TOKEN`` env var (token value),
4. ``~/.khonliang/bus.token`` (next to ``bus.sock``).

As in the bus's MCP adapter, the default file belongs to the local bus, so it
is sent only to a local bus (``unix://`` or a loopback host); an explicitly
chosen file is sent to whatever bus the caller targets. No readable token
means no lifecycle header. Non-lifecycle routes use separate origin credentials.
"""

from __future__ import annotations

import ipaddress
import os
import re
from pathlib import Path
from urllib.parse import urlparse

TOKEN_FILE_ENV = "KHONLIANG_BUS_TOKEN_FILE"
TOKEN_ENV = "KHONLIANG_BUS_TOKEN"

# Visible ASCII, no whitespace: always a valid HTTP header value, so a bad
# token file can never surface in a header-validation error message.
_TOKEN_RE = re.compile(r"[\x21-\x7e]+")


def is_token_file_configured(explicit: str | None = None) -> bool:
    """Whether a token file was chosen explicitly (argument or env)."""
    return bool(explicit or os.environ.get(TOKEN_FILE_ENV, "").strip())


def resolve_token_path(explicit: str | None = None) -> Path | None:
    """The token file path per the order in the module docstring.

    None when nothing is configured and there is no resolvable home. An
    explicit ``~user`` path that cannot be expanded raises ``OSError``.
    """
    raw = explicit or os.environ.get(TOKEN_FILE_ENV, "").strip()
    if raw:
        try:
            return Path(raw).expanduser()
        except RuntimeError as e:
            raise OSError(f"bus token file {raw}: {e}") from None
    try:
        return Path.home() / ".khonliang" / "bus.token"
    except (RuntimeError, OSError):  # no resolvable home
        return None


def read_client_token(explicit: str | None = None) -> str | None:
    """The bus token, or None when the default file is absent or empty.

    An explicitly configured path (argument or env) that cannot be read or
    is empty raises ``OSError``: that is a misconfiguration, not an
    unprivileged client. A token that is not one printable-ASCII word raises
    ``ValueError``. Neither error message contains the file's contents.
    """
    configured = is_token_file_configured(explicit)
    if not configured and TOKEN_ENV in os.environ:
        token = os.environ[TOKEN_ENV].strip()
        if not _TOKEN_RE.fullmatch(token):
            raise ValueError(f"{TOKEN_ENV} must hold one printable-ASCII token")
        return token
    path = resolve_token_path(explicit)
    if path is None:
        return None
    try:
        # Decoded leniently so a non-ASCII byte fails the token check below
        # instead of surfacing in a UnicodeDecodeError message.
        token = path.read_bytes().decode("ascii", errors="replace").strip()
    except OSError:
        if configured:
            raise
        return None
    if not token:
        if configured:
            raise OSError(f"bus token file {path} is empty")
        return None
    if not _TOKEN_RE.fullmatch(token):
        raise ValueError(f"bus token file {path} must hold one printable-ASCII token")
    return token


def is_local_bus(bus_url: str) -> bool:
    """Whether ``bus_url`` is this host's bus (UDS or a loopback TCP host)."""
    if bus_url.startswith("unix://"):
        return True
    host = urlparse(bus_url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def lifecycle_headers(bus_url: str, token_file: str | None = None) -> dict[str, str]:
    """``Authorization`` header for the lifecycle routes, or ``{}`` without a token.

    Raises ``OSError`` / ``ValueError`` as :func:`read_client_token` does.
    """
    if not (is_token_file_configured(token_file) or TOKEN_ENV in os.environ or is_local_bus(bus_url)):
        return {}
    token = read_client_token(token_file)
    return {"Authorization": f"Bearer {token}"} if token else {}
