"""Versioned, storage-independent document index codecs."""

from __future__ import annotations

import re
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from typing import Literal, TypedDict


def normalize_text(text: str | bytes) -> bytes:
    """Return strict UTF-8 bytes with CRLF and lone CR replaced by LF."""
    if isinstance(text, bytes):
        text.decode("utf-8")  # validate without changing Unicode composition
        data = text
    else:
        data = text.encode("utf-8")
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def section_hash(body: str | bytes) -> str:
    return sha256(normalize_text(body)).hexdigest()


@dataclass(frozen=True, slots=True)
class HeadingSegment:
    label: str
    level: int
    ordinal: int  # one-based among same-label siblings


HeadingPath = tuple[HeadingSegment, ...]
TreeChild = tuple[HeadingPath, str]
_U32 = struct.Struct(">I")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _digest(value: str) -> bytes:
    if not _SHA256.fullmatch(value):
        raise ValueError("expected a lowercase SHA-256 hex digest")
    return bytes.fromhex(value)


def _u32(value: int) -> bytes:
    if type(value) is not int or not 0 <= value <= 0xFFFFFFFF:
        raise ValueError("expected an unsigned 32-bit integer")
    return _U32.pack(value)


def encode_tree_v1(body_hash: str | None, children: Sequence[TreeChild] = ()) -> bytes:
    """Encode body identity and ordered, node-relative child keys as tree-v1."""
    record = bytearray(b"tree-v1\x00")
    record.extend(b"\x00" if body_hash is None else b"\x01" + _digest(body_hash))
    record.extend(_u32(len(children)))
    seen: set[HeadingPath] = set()
    for path, digest in children:
        if not path or path in seen:
            raise ValueError("child paths must be nonempty and distinct")
        seen.add(path)
        record.extend(_u32(len(path)))
        for segment in path:
            if not 1 <= segment.level <= 6 or segment.ordinal < 1:
                raise ValueError("heading level must be 1–6 and ordinal must be positive")
            label = segment.label.encode("utf-8")
            record.extend(_u32(segment.level))
            record.extend(_u32(segment.ordinal))
            record.extend(_u32(len(label)))
            record.extend(label)
        record.extend(b"\x02" + _digest(digest))
    return bytes(record)


def tree_hash(body_hash: str | None, children: Sequence[TreeChild] = ()) -> str:
    return sha256(encode_tree_v1(body_hash, children)).hexdigest()


@dataclass(frozen=True, slots=True)
class MarkdownSection:
    path: HeadingPath
    body: bytes
    start_byte: int
    end_byte: int
    section_hash: str
    tree_hash: str


_ATX = re.compile(rb" {0,3}(#{1,6})(?=[ \t]|$)(.*)")
_ATX_CLOSING = re.compile(rb"[ \t]+#+[ \t]*$")
_FENCE = re.compile(rb" {0,3}(`{3,}|~{3,})(.*)")
_SETEXT = re.compile(rb" {0,3}(=+|-+)[ \t]*")
_THEMATIC = re.compile(rb" {0,3}(?:(?:\*[ \t]*){3,}|(?:-[ \t]*){3,}|(?:_[ \t]*){3,})")
_BLOCK = re.compile(rb"(?: {4}| {0,3}(?:\t|>|(?:[*+-]|[0-9]{1,9}[.)])(?:[ \t]|$)))")
_LINE = re.compile(rb"[^\n]*(?:\n|$)")
_FRONTMATTER_END = re.compile(rb"(?m)^(?:---|\.\.\.)[ \t]*(?:\n|$)")


def _headings(data: bytes) -> Iterator[tuple[int, str, int, int]]:
    """Yield (level, label, heading start, heading end) in byte order."""
    start = 0
    if data.startswith(b"---\n"):
        close = _FRONTMATTER_END.search(data, 4)
        if close:
            start = close.end()  # keep frontmatter in the preamble's bytes
    paragraph: list[bytes] = []
    paragraph_start = 0
    fence: bytes | None = None
    for match in _LINE.finditer(data, start):
        if match.start() == match.end():
            break
        line = match[0].removesuffix(b"\n")
        run = _FENCE.fullmatch(line)
        if fence is not None:
            if run and run[1].startswith(fence) and not run[2].strip(b" \t"):
                fence = None
            continue
        if run and (run[1].startswith(b"~") or b"`" not in run[2]):
            fence = run[1]
            paragraph.clear()
            continue
        atx = _ATX.fullmatch(line)
        if atx:
            label = _ATX_CLOSING.sub(b"", atx[2]).strip(b" \t")
            yield len(atx[1]), label.decode("utf-8"), match.start(), match.end()
            paragraph.clear()
            continue
        setext = _SETEXT.fullmatch(line)
        if setext and paragraph:
            label = b"\n".join(paragraph).decode("utf-8")
            yield 1 if setext[1].startswith(b"=") else 2, label, paragraph_start, match.end()
            paragraph.clear()
        elif not line.strip(b" \t") or _THEMATIC.fullmatch(line) or _BLOCK.match(line):
            paragraph.clear()
        else:
            if not paragraph:
                paragraph_start = match.start()
            paragraph.append(line.strip(b" \t"))


@dataclass(slots=True)
class _Section:
    path: HeadingPath
    start: int
    end: int = 0
    children: list[int] = field(default_factory=list)
    ordinals: dict[str, int] = field(default_factory=dict)


def extract_markdown_sections(text: str | bytes) -> tuple[MarkdownSection, ...]:
    """Return preamble root first, then heading occurrences in document order.

    Bodies include every canonical byte after the heading and before the next
    heading, with no trimming. Fences suppress recognition, not content.
    """
    data = normalize_text(text)
    sections = [_Section((), 0)]
    stack = [0]
    for level, label, start, end in _headings(data):
        sections[-1].end = start
        while len(stack) > 1 and sections[stack[-1]].path[-1].level >= level:
            stack.pop()
        parent = sections[stack[-1]]
        ordinal = parent.ordinals.get(label, 0) + 1
        parent.ordinals[label] = ordinal
        index = len(sections)
        parent.children.append(index)
        stack.append(index)
        sections.append(_Section((*parent.path, HeadingSegment(label, level, ordinal)), end))
    sections[-1].end = len(data)

    result: dict[int, MarkdownSection] = {}
    for index in range(len(sections) - 1, -1, -1):
        section = sections[index]
        body = data[section.start:section.end]
        digest = sha256(body).hexdigest()
        children = [((result[child].path[-1],), result[child].tree_hash) for child in section.children]
        result[index] = MarkdownSection(
            section.path, body, section.start, section.end, digest, tree_hash(digest, children),
        )
    return tuple(result[index] for index in range(len(sections)))


ByteSpan = tuple[int, int]


class QuoteAnchorWire(TypedDict):
    version: Literal[1]
    exact: str
    prefix: str
    suffix: str
    offset_hint: list[int] | None


@dataclass(frozen=True, slots=True)
class QuoteAnchor:
    exact: str
    prefix: str = ""
    suffix: str = ""
    offset_hint: ByteSpan | None = None

    def __post_init__(self) -> None:
        if not self.exact:
            raise ValueError("empty exact quote")
        for value in (self.exact, self.prefix, self.suffix):
            if not isinstance(value, str) or "\r" in value:
                raise ValueError("quote text must be canonical UTF-8 text")
            value.encode("utf-8")
        if self.offset_hint is not None:
            start, end = self.offset_hint
            if (type(start) is not int or type(end) is not int or start < 0
                    or end - start != len(self.exact.encode("utf-8"))):
                raise ValueError("invalid half-open byte offset hint")

    def to_wire(self) -> QuoteAnchorWire:
        return {
            "version": 1, "exact": self.exact, "prefix": self.prefix,
            "suffix": self.suffix,
            "offset_hint": list(self.offset_hint) if self.offset_hint is not None else None,
        }

    @classmethod
    def from_wire(cls, data: Mapping[str, object]) -> QuoteAnchor:
        version = data.get("version")
        if type(version) is not int or version != 1:
            raise ValueError("unsupported quote anchor version")
        exact, prefix, suffix = data.get("exact"), data.get("prefix"), data.get("suffix")
        if not (isinstance(exact, str) and isinstance(prefix, str) and isinstance(suffix, str)):
            raise ValueError("quote anchor requires exact, prefix and suffix strings")
        offset = data.get("offset_hint")
        if offset is None:
            return cls(exact, prefix, suffix)
        if (not isinstance(offset, list) or len(offset) != 2
                or type(offset[0]) is not int or type(offset[1]) is not int):
            raise ValueError("offset_hint must be a two-element integer array or null")
        return cls(exact, prefix, suffix, (offset[0], offset[1]))


@dataclass(frozen=True, slots=True)
class QuoteMatch:
    status: Literal["matched", "missing", "ambiguous"]
    span: ByteSpan | None = None


def _matches(data: bytes, start: int, exact: bytes, prefix: bytes, suffix: bytes) -> bool:
    return (
        start >= len(prefix)
        and data.startswith(exact, start)
        and data.startswith(prefix, start - len(prefix))
        and data.startswith(suffix, start + len(exact))
    )


def verify_quote_anchor(body: str | bytes, anchor: QuoteAnchor) -> bool:
    """Verify exact text and adjacent context at the hint, without searching."""
    return anchor.offset_hint is not None and _matches(
        normalize_text(body), anchor.offset_hint[0], anchor.exact.encode("utf-8"),
        anchor.prefix.encode("utf-8"), anchor.suffix.encode("utf-8"),
    )


def match_quote_anchor(body: str | bytes, anchor: QuoteAnchor) -> QuoteMatch:
    """Try the hint, then accept only a unique exact/context match in this body."""
    data = normalize_text(body)
    exact, prefix, suffix = (s.encode("utf-8") for s in (anchor.exact, anchor.prefix, anchor.suffix))
    if anchor.offset_hint is not None and _matches(data, anchor.offset_hint[0], exact, prefix, suffix):
        return QuoteMatch("matched", anchor.offset_hint)
    found: ByteSpan | None = None
    start = data.find(exact)
    while start >= 0:
        if _matches(data, start, exact, prefix, suffix):
            if found is not None:
                return QuoteMatch("ambiguous")
            found = (start, start + len(exact))
        start = data.find(exact, start + 1)
    return QuoteMatch("matched", found) if found is not None else QuoteMatch("missing")


def make_quote_anchor(
    body: str | bytes, start: int, end: int, *, context_chars: int = 32,
) -> QuoteAnchor:
    """Mint an anchor for canonical byte bounds or raise ValueError on ambiguity."""
    data = normalize_text(body)
    if not 0 <= start < end <= len(data) or context_chars < 0:
        raise ValueError("invalid quote bounds or context length")
    exact = data[start:end].decode("utf-8")
    prefix = data[:start].decode("utf-8")[-context_chars:] if context_chars else ""
    suffix = data[end:].decode("utf-8")[:context_chars] if context_chars else ""
    unhinted = QuoteAnchor(exact, prefix, suffix)
    if match_quote_anchor(data, unhinted).status == "ambiguous":
        raise ValueError("quote is ambiguous with the requested context")
    return QuoteAnchor(exact, prefix, suffix, (start, end))
