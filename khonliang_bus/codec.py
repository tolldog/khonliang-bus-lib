"""Opt-in TOON payload codec for agent-facing responses.

TOON (Token-Oriented Object Notation) is a lossless, line-oriented
encoding of the JSON data model. Uniform arrays of objects collapse to a
header that declares the fields and row count once, followed by one
delimiter-separated row per object, so row-heavy payloads (findings
lists, search hits) cost far fewer tokens than JSON arrays of objects.

Spec pin: :data:`TOON_SPEC_VERSION` (4.4). Encoding and decoding are
delegated to ``toon-format``, the official Python implementation, which
passes every official 4.4 fixture. It is an optional dependency::

    pip install "khonliang-bus-lib[toon]"

Nothing here changes a default: JSON stays the default format and no
handler output is converted unless a caller passes ``format="toon"``.

Envelope contract (``encode_payload`` / ``decode_payload``)::

    {"format": "json", "data": <the value, unchanged>}
    {"format": "toon", "data": "<TOON document text>"}

The ``format`` discriminator keeps payloads self-describing; a TOON
document's array headers are its inline schema, so readers need no
out-of-band schema. ``decode_payload(encode_payload(x, format=f)) == x``
for every JSON-model value ``x`` within the backend's numeric domain
(floats and ints Python can render as decimal text; ints past
``sys.get_int_max_str_digits()`` raise ``ValueError``), with TOON's
documented normalization: non-finite floats become ``null`` and ``-0.0``
becomes ``0``.
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

TOON_SPEC_VERSION = "4.4"
"""TOON specification version the encoder conforms to."""

TOON_SPEC_URL = "https://github.com/toon-format/spec/blob/v4.4.0/SPEC.md"

FORMAT_JSON = "json"
FORMAT_TOON = "toon"
FORMATS = (FORMAT_JSON, FORMAT_TOON)


class ToonUnavailableError(RuntimeError):
    """The ``toon-format`` package is missing or implements another spec."""


def _toon() -> ModuleType:
    try:
        import toon_format
    except ImportError as exc:
        raise ToonUnavailableError(
            "TOON encoding needs the optional 'toon-format' package: "
            "pip install 'khonliang-bus-lib[toon]'"
        ) from exc
    spec = getattr(toon_format, "__toon_spec__", None)
    if spec != TOON_SPEC_VERSION:
        raise ToonUnavailableError(
            f"toon-format implements TOON spec {spec!r}; "
            f"khonliang-bus-lib is pinned to {TOON_SPEC_VERSION!r}"
        )
    return toon_format


def encode_toon(value: Any, *, delimiter: str = ",") -> str:
    """Encode a JSON-model value as a TOON 4.4 document.

    ``delimiter`` is ``","`` (default), ``"\\t"`` or ``"|"``.
    """
    return _toon().encode(value, delimiter=delimiter)


def decode_toon(text: str) -> Any:
    """Decode a TOON 4.4 document (strict mode: counts and indentation
    are validated; malformed input raises ``ValueError``)."""
    return _toon().decode(text)


def encode_payload(value: Any, *, format: str = FORMAT_JSON) -> dict[str, Any]:
    """Wrap ``value`` in a ``{"format", "data"}`` envelope.

    ``format="json"`` (default) carries ``value`` unchanged; ``"toon"``
    carries its TOON document text.
    """
    if format == FORMAT_JSON:
        return {"format": FORMAT_JSON, "data": value}
    if format == FORMAT_TOON:
        return {"format": FORMAT_TOON, "data": encode_toon(value)}
    raise ValueError(f"format must be one of {'|'.join(FORMATS)} (got {format!r})")


def decode_payload(envelope: dict[str, Any]) -> Any:
    """Inverse of :func:`encode_payload`.

    A malformed envelope (unknown ``format``, missing ``data``, non-string
    TOON ``data``) or malformed TOON text raises ``ValueError``.
    """
    format = envelope.get("format")
    if format not in FORMATS:
        raise ValueError(f"format must be one of {'|'.join(FORMATS)} (got {format!r})")
    if "data" not in envelope:
        raise ValueError("envelope has no 'data'")
    data = envelope["data"]
    if format == FORMAT_JSON:
        return data
    if not isinstance(data, str):
        raise ValueError(f"toon data must be str (got {type(data).__name__})")
    return decode_toon(data)
