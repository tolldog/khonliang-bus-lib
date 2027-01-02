"""Shared artifact-storage caps and bounded-view shape.

Single source of truth for the limits the bus (``bus/artifacts.py``) and
the store agent (``store/local_store.py``) both enforce. An artifact
written through one path must read back through the other under the same
caps, so both import from here instead of declaring their own copies.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_CHARS = 4000
HARD_MAX_CHARS = 20_000
MAX_ARTIFACT_BYTES = 10 * 1024 * 1024  # 10 MiB per artifact
MAX_LIST_LIMIT = 100
MAX_GREP_MATCHES = 100
MAX_GREP_CONTEXT_LINES = 50
MAX_HEAD_TAIL_LINES = 1000


@dataclass(frozen=True)
class BoundedText:
    """A bounded text view over an artifact."""

    text: str
    truncated: bool
    start_line: int | None = None
    end_line: int | None = None
