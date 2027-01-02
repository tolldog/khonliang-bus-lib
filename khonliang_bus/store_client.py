"""Typed async access to Store's registered artifact skills."""

from __future__ import annotations

import hmac
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, Protocol, TypedDict, cast, overload
from uuid import uuid4

import httpx

from khonliang_bus.docindex import HeadingPath, HeadingSegment, QuoteAnchor, QuoteAnchorWire
from khonliang_bus.edge import EdgeAuthError


class StoreError(Exception):
    """Store skill or transport failure."""

    code: str


class StoreUnavailable(StoreError):
    code = "unavailable"


class StoreNotFound(StoreError):
    code = "not_found"


class StoreConflict(StoreError):
    code = "conflict"


class StoreCapacity(StoreError):
    code = "capacity"


class StoreInvalid(StoreError):
    code = "invalid"


class StoreHeld(StoreError):
    code = "held"


class StoreAmbiguous(StoreError):
    code = "ambiguous"


class StoreStaleAnchor(StoreError):
    code = "stale_anchor"


class StoreBudget(StoreError):
    code = "budget"


_ERRORS = {cls.code: cls for cls in (
    StoreUnavailable, StoreNotFound, StoreConflict, StoreCapacity, StoreInvalid, StoreHeld,
    StoreAmbiguous, StoreStaleAnchor, StoreBudget,
)}


class StoreRequester(Protocol):
    """The subset of BaseAgent's async request primitive needed by Store."""

    async def request(
        self, *, agent_id: str, operation: str, args: dict[str, Any],
        timeout: float, response_mode: str,
    ) -> object: ...


class ArtifactId(TypedDict):
    id: str


class ArtifactMetadata(ArtifactId):
    kind: str
    title: str
    producer: str
    session_id: str
    trace_id: str
    content_type: str
    size_bytes: int
    sha256: str
    metadata: dict[str, Any]
    source_artifacts: list[str]
    created_at: str
    ttl: str | None


class DocumentSpec(TypedDict):
    project: str
    owner: str
    title: str
    media_type: Literal["text/markdown", "text/plain"]
    source_locator: NotRequired[str]
    legacy_id: NotRequired[str]
    legacy_id_kind: NotRequired[str]


class DocumentArtifact(ArtifactMetadata):
    document_id: str
    version_id: str


class ArtifactList(TypedDict):
    artifacts: list[ArtifactMetadata]


class ArtifactView(TypedDict):
    artifact: ArtifactMetadata
    text: str
    truncated: bool
    start_line: NotRequired[int]
    end_line: NotRequired[int]


class ArtifactGrep(ArtifactView):
    matches: int
    returned_matches: int


@dataclass(frozen=True, slots=True)
class DocumentHandle:
    document_id: str
    version_id: str
    ordinal: int
    heading_path: HeadingPath
    body_hash: str


@dataclass(frozen=True, slots=True)
class OutlineEntry(DocumentHandle):
    parent_ordinal: int | None
    level: int
    heading: str
    subtree_hash: str
    body_bytes: int
    subtree_bytes: int


@dataclass(frozen=True, slots=True)
class DocumentOutline:
    document_id: str
    version_id: str
    tree_hash: str
    sections: tuple[OutlineEntry, ...]
    cursor: str | None


@dataclass(frozen=True, slots=True)
class SectionText:
    handle: DocumentHandle
    body: str
    start_byte: int
    end_byte: int
    cursor: str | None


@dataclass(frozen=True, slots=True)
class VerifiedQuote:
    handle: DocumentHandle
    exact: str
    start_byte: int
    end_byte: int
    context_before: str | None = None
    context_after: str | None = None
    source_locator: str | None = None


@dataclass(frozen=True, slots=True)
class IndexedSearchHit:
    handle: DocumentHandle
    snippet: str | None = None
    title: str | None = None


@dataclass(frozen=True, slots=True)
class IndexedGrep:
    hits: tuple[IndexedSearchHit, ...]
    truncated: bool


class ArtifactImportRow(ArtifactId):
    kind: str
    title: str
    producer: str
    session_id: str
    content: NotRequired[str]
    content_b64: NotRequired[str]
    sha256: str
    size: int
    metadata: dict[str, Any]
    source_artifacts: list[str]
    ttl: str | None
    created_at: str
    trace_id: NotRequired[str]
    content_type: NotRequired[str]


class ArtifactImportStatus(ArtifactId):
    status: Literal["imported", "identical", "conflict"]
    error: NotRequired[dict[str, str]]
    identical_metadata_differs: NotRequired[bool]


class ArtifactImportResult(TypedDict):
    rows: list[ArtifactImportStatus]


class ArtifactCommit(ArtifactId):
    sha256: str
    size: int


class ArtifactHoldSpec(TypedDict):
    holder: str
    reason: str


class ArtifactHold(ArtifactHoldSpec):
    created_at: float


class ArtifactHolds(ArtifactId):
    holds: list[ArtifactHold]


class _Distillation(TypedDict):
    distilled_artifact: ArtifactMetadata
    digest: str


class ArtifactDistillation(_Distillation):
    source_artifact: str


class ArtifactDistillationMany(_Distillation):
    source_artifacts: list[str]


MaintenanceAction = Literal["report", "sweep"]


class MaintenanceCandidate(ArtifactId):
    kind: str
    action: Literal["delete_artifact", "expire_reservation", "prune_idempotency_key"]
    reason: str
    expires_at: float
    size_bytes: int


class MaintenanceReport(TypedDict):
    action: MaintenanceAction
    enforce: bool
    dry_run: bool
    candidates: list[MaintenanceCandidate]
    would_reclaim_bytes: int
    deleted: int
    reclaimed_bytes: int
    invalid_ttls: list[str]
    invalid_created_at: list[str]
    invalid_source_artifacts: list[str]
    by_kind: NotRequired[dict[str, Any]]
    age_histogram: NotRequired[dict[str, Any]]
    holds_coverage: NotRequired[dict[str, Any]]
    dedup_opportunities: NotRequired[list[dict[str, Any]]]
    cold_cache_candidates: NotRequired[list[dict[str, Any]]]
    recommended_actions: NotRequired[list[dict[str, Any]]]


def _raise_error(error: object, *, bus_error: bool) -> None:
    if isinstance(error, dict):
        code, message = error.get("code"), error.get("message")
        cls = _ERRORS.get(code, StoreUnavailable) if isinstance(code, str) else StoreUnavailable
        raise cls(message if isinstance(message, str) else "malformed Store error")
    if not isinstance(error, str):
        raise StoreUnavailable("malformed Store error")
    # Existing Store skills also speak legacy string errors. Bus routing
    # errors have their own outer envelope and must never look like a miss.
    if bus_error or error.startswith(("bus ", "local store error", "create succeeded")):
        raise StoreUnavailable(error)
    if error == "artifact not found":
        raise StoreNotFound(error)
    if error.startswith("duplicate artifact id"):
        raise StoreConflict(error)
    raise StoreInvalid(error)


def _present(**optional: Any) -> dict[str, Any]:
    return {key: value for key, value in optional.items() if value is not None}


def _handle_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "document_id": row["document_id"],
        "version_id": row["version_id"],
        "ordinal": row["ordinal"],
        "heading_path": tuple(
            HeadingSegment(segment["label"], segment["level"], segment["ordinal"])
            for segment in row["heading_path"]
        ),
        "body_hash": row["body_hash"],
    }


class StoreClient:
    """Use BaseAgent.request (or a compatible async requester) for Store skills.

    Pass a BaseAgent configured with ``edge=`` to select Store's bus credential
    and preserve parent trace. A custom requester must use the same authenticated
    bus route and must not retry a rejected request with another credential.

    One request per call: a lost response can conceal a successful write.
    Do not add retrying write paths without a Store-enforced idempotency key.
    Create and reserve send per-call idempotency keys to guard Bus-level
    replays. Pass your own key if you need to reconcile an ambiguous write
    with the same arguments later. Only Store allocates new artifact IDs.
    """

    def __init__(self, requester: StoreRequester, *, timeout: float = 30.0) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise StoreInvalid("timeout must be finite and positive")
        self._requester = requester
        self._timeout = timeout

    async def _call(self, operation: str, args: dict[str, Any], *keys: str) -> dict[str, Any]:
        try:
            wire = await self._requester.request(
                agent_id="store-primary", operation=operation, args=args,
                timeout=self._timeout, response_mode="raw",
            )
        except EdgeAuthError:
            raise StoreUnavailable(f"{operation}: Store bus authorization failed") from None
        except (httpx.HTTPError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise StoreUnavailable(f"{operation}: no confirmed Store response ({type(exc).__name__})") from exc
        if not isinstance(wire, dict):
            raise StoreUnavailable(f"{operation}: malformed Bus response")
        if "error" in wire:
            _raise_error(wire["error"], bus_error=True)
        result = wire.get("result", wire)
        if not isinstance(result, dict):
            raise StoreUnavailable(f"{operation}: malformed Store result")
        if "error" in result:
            _raise_error(result["error"], bus_error=False)
        if any(key not in result for key in keys) or any(
            not isinstance(result[key], str) or not result[key]
            for key in ("id", "document_id", "version_id") if key in keys
        ):
            raise StoreUnavailable(f"{operation}: incomplete Store result")
        return result

    @overload
    async def artifact_create(
        self, *, kind: str, title: str, content: str, producer: str = "",
        session_id: str = "", trace_id: str = "", content_type: str = "text/plain",
        metadata: dict[str, Any] | None = None, source_artifacts: Sequence[str] = (),
        id: str | None = None, ttl: str | None = None, idempotency_key: str | None = None,
        hold: ArtifactHoldSpec | None = None, document: DocumentSpec,
    ) -> DocumentArtifact: ...

    @overload
    async def artifact_create(
        self, *, kind: str, title: str, content: str, producer: str = "",
        session_id: str = "", trace_id: str = "", content_type: str = "text/plain",
        metadata: dict[str, Any] | None = None, source_artifacts: Sequence[str] = (),
        id: str | None = None, ttl: str | None = None, idempotency_key: str | None = None,
        hold: ArtifactHoldSpec | None = None, document: None = None,
    ) -> ArtifactMetadata: ...

    async def artifact_create(
        self, *, kind: str, title: str, content: str, producer: str = "",
        session_id: str = "", trace_id: str = "", content_type: str = "text/plain",
        metadata: dict[str, Any] | None = None, source_artifacts: Sequence[str] = (),
        id: str | None = None, ttl: str | None = None, idempotency_key: str | None = None,
        hold: ArtifactHoldSpec | None = None, document: DocumentSpec | None = None,
    ) -> ArtifactMetadata | DocumentArtifact:
        keys = ("id", "sha256", "size_bytes")
        if document is not None:
            keys += ("document_id", "version_id")
        return cast(ArtifactMetadata | DocumentArtifact, await self._call("artifact_create", {
            "kind": kind, "title": title, "content": content, "producer": producer,
            "session_id": session_id, "trace_id": trace_id, "content_type": content_type,
            "idempotency_key": uuid4().hex if idempotency_key is None else idempotency_key,
            "source_artifacts": list(source_artifacts),
            **_present(id=id, metadata=metadata, ttl=ttl, hold=hold, document=document),
        }, *keys))

    async def artifact_get(self, id: str, *, offset: int = 0, max_chars: int = 4000) -> ArtifactView:
        return cast(ArtifactView, await self._call("artifact_get", {
            "id": id, "offset": offset, "max_chars": max_chars,
        }, "artifact", "text", "truncated"))

    async def artifact_head(self, id: str, *, lines: int = 80, max_chars: int = 4000) -> ArtifactView:
        return cast(ArtifactView, await self._call("artifact_head", {
            "id": id, "lines": lines, "max_chars": max_chars,
        }, "artifact", "text", "truncated"))

    async def artifact_tail(self, id: str, *, lines: int = 80, max_chars: int = 4000) -> ArtifactView:
        return cast(ArtifactView, await self._call("artifact_tail", {
            "id": id, "lines": lines, "max_chars": max_chars,
        }, "artifact", "text", "truncated"))

    @overload
    async def artifact_excerpt(
        self, id: str, *, start_line: int, end_line: int, max_chars: int = 4000,
        mode: Literal["raw"] = "raw",
    ) -> ArtifactView: ...

    @overload
    async def artifact_excerpt(
        self, *, mode: Literal["outline"], budget_chars: int, document_id: str | None = None,
        version_id: str | None = None, project: str | None = None, cursor: str | None = None,
    ) -> DocumentOutline: ...

    @overload
    async def artifact_excerpt(
        self, *, mode: Literal["section"], budget_chars: int, document_id: str | None = None,
        version_id: str | None = None, project: str | None = None, path: HeadingPath | None = None,
        body_hash: str | None = None, cursor: str | None = None,
    ) -> SectionText: ...

    @overload
    async def artifact_excerpt(
        self, *, mode: Literal["cite"], budget_chars: int, version_id: str,
        anchor: QuoteAnchor | QuoteAnchorWire, project: str | None = None,
        path: HeadingPath | None = None, body_hash: str | None = None,
    ) -> VerifiedQuote: ...

    async def artifact_excerpt(
        self, id: str | None = None, *, start_line: int | None = None, end_line: int | None = None,
        max_chars: int = 4000, mode: Literal["raw", "outline", "section", "cite"] = "raw",
        budget_chars: int | None = None, document_id: str | None = None,
        version_id: str | None = None, project: str | None = None, path: HeadingPath | None = None,
        body_hash: str | None = None, cursor: str | None = None,
        anchor: QuoteAnchor | QuoteAnchorWire | None = None,
    ) -> ArtifactView | DocumentOutline | SectionText | VerifiedQuote:
        if mode == "raw":
            if id is None or start_line is None or end_line is None:
                raise StoreInvalid("raw excerpt requires id, start_line and end_line")
            return cast(ArtifactView, await self._call("artifact_excerpt", {
                "id": id, "start_line": start_line, "end_line": end_line, "max_chars": max_chars,
            }, "artifact", "text", "truncated"))

        if mode not in ("outline", "section", "cite") or budget_chars is None:
            raise StoreInvalid("indexed excerpt requires outline, section or cite mode and budget_chars")
        if mode == "cite" and (not version_id or anchor is None):
            raise StoreInvalid("cite requires a pinned version_id and anchor")
        args = {
            "mode": mode, "budget_chars": budget_chars,
            **_present(
                document_id=document_id, version_id=version_id, project=project,
                path=None if path is None else [
                    {"label": part.label, "level": part.level, "ordinal": part.ordinal}
                    for part in path
                ],
                body_hash=body_hash, cursor=cursor,
                anchor=anchor.to_wire() if isinstance(anchor, QuoteAnchor) else anchor,
            ),
        }
        try:
            if mode == "outline":
                result = await self._call(
                    "artifact_excerpt", args, "document_id", "version_id", "tree_hash", "sections", "cursor",
                )
                return DocumentOutline(
                    result["document_id"], result["version_id"], result["tree_hash"],
                    tuple(
                        OutlineEntry(
                            **_handle_fields(row), parent_ordinal=row["parent_ordinal"],
                            level=row["level"], heading=row["heading"], subtree_hash=row["subtree_hash"],
                            body_bytes=row["body_bytes"], subtree_bytes=row["subtree_bytes"],
                        )
                        for row in result["sections"]
                    ),
                    result["cursor"],
                )
            if mode == "section":
                result = await self._call(
                    "artifact_excerpt", args, "handle", "body", "start_byte", "end_byte", "cursor",
                )
                return SectionText(
                    DocumentHandle(**_handle_fields(result["handle"])),
                    result["body"], result["start_byte"], result["end_byte"], result["cursor"],
                )
            result = await self._call("artifact_excerpt", args, "handle", "exact", "start_byte", "end_byte")
            return VerifiedQuote(
                DocumentHandle(**_handle_fields(result["handle"])),
                result["exact"], result["start_byte"], result["end_byte"],
                result.get("context_before"), result.get("context_after"), result.get("source_locator"),
            )
        except (KeyError, TypeError) as exc:
            raise StoreUnavailable(f"artifact_excerpt: malformed {mode} result") from exc

    @overload
    async def artifact_grep(
        self, id: str, *, pattern: str, context_lines: int = 10, max_matches: int = 10,
        max_chars: int = 4000, mode: Literal["raw"] = "raw",
    ) -> ArtifactGrep: ...

    @overload
    async def artifact_grep(
        self, *, mode: Literal["indexed"], query: str, budget_chars: int, project: str | None = None,
        document_id: str | None = None, limit: int = 10,
    ) -> IndexedGrep: ...

    async def artifact_grep(
        self, id: str | None = None, *, pattern: str | None = None, context_lines: int = 10,
        max_matches: int = 10, max_chars: int = 4000, mode: Literal["raw", "indexed"] = "raw",
        query: str | None = None, budget_chars: int | None = None, project: str | None = None,
        document_id: str | None = None, limit: int = 10,
    ) -> ArtifactGrep | IndexedGrep:
        if mode == "raw":
            if id is None or pattern is None:
                raise StoreInvalid("raw grep requires id and pattern")
            return cast(ArtifactGrep, await self._call("artifact_grep", {
                "id": id, "pattern": pattern, "context_lines": context_lines,
                "max_matches": max_matches, "max_chars": max_chars,
            }, "artifact", "text", "truncated", "matches", "returned_matches"))
        if mode != "indexed" or query is None or budget_chars is None:
            raise StoreInvalid("indexed grep requires query and budget_chars")
        result = await self._call("artifact_grep", {
            "mode": mode, "query": query, "budget_chars": budget_chars, "limit": limit,
            **_present(project=project, document_id=document_id),
        }, "hits", "truncated")
        try:
            return IndexedGrep(
                tuple(
                    IndexedSearchHit(
                        DocumentHandle(**_handle_fields(hit["handle"])), hit.get("snippet"), hit.get("title"),
                    )
                    for hit in result["hits"]
                ),
                result["truncated"],
            )
        except (KeyError, TypeError) as exc:
            raise StoreUnavailable("artifact_grep: malformed indexed result") from exc

    async def artifact_metadata(self, id: str) -> ArtifactMetadata:
        return cast(ArtifactMetadata, await self._call("artifact_metadata", {"id": id},
                                                       "id", "sha256", "size_bytes"))

    async def artifact_list(
        self, *, session_id: str = "", kind: str = "", producer: str = "", limit: int = 20,
        metadata: dict[str, str | int | float | bool | None] | str | None = None,
        since: str | float | None = None,
    ) -> ArtifactList:
        return cast(ArtifactList, await self._call("artifact_list", {
            "session_id": session_id, "kind": kind, "producer": producer, "limit": limit,
            **_present(metadata=metadata, since=since),
        }, "artifacts"))

    async def artifact_import(
        self, *, rows: Sequence[ArtifactImportRow], operator_secret: bytes, dry_run: bool = True,
    ) -> ArtifactImportResult:
        """Sign a byte-complete operator batch; never put the secret on the Bus."""
        if not operator_secret:
            raise StoreInvalid("operator_secret is required")
        args: dict[str, Any] = {
            "rows": list(rows), "dry_run": dry_run, "operator_timestamp": int(time.time()),
            "operator_nonce": uuid4().hex,
        }
        try:
            canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise StoreInvalid("artifact_import rows must be JSON-serializable") from exc
        args["operator_signature"] = hmac.digest(operator_secret, canonical.encode("utf-8"), "sha256").hex()
        return cast(ArtifactImportResult, await self._call("artifact_import", args, "rows"))

    async def artifact_reserve(
        self, *, kind: str, producer: str, session_id: str, ttl: int | None = None,
        idempotency_key: str | None = None,
    ) -> ArtifactId:
        return cast(ArtifactId, await self._call("artifact_reserve", {
            "kind": kind, "producer": producer, "session_id": session_id, **_present(ttl=ttl),
            "idempotency_key": uuid4().hex if idempotency_key is None else idempotency_key,
        }, "id"))

    async def artifact_commit(
        self, id: str, *, content: str, title: str | None = None,
        metadata: dict[str, Any] | None = None, hold: ArtifactHoldSpec | None = None,
    ) -> ArtifactCommit:
        return cast(ArtifactCommit, await self._call("artifact_commit", {
            "id": id, "content": content, **_present(title=title, metadata=metadata, hold=hold),
        }, "id", "sha256", "size"))

    async def artifact_hold(self, id: str, *, holder: str, reason: str) -> ArtifactHolds:
        return cast(ArtifactHolds, await self._call(
            "artifact_hold", {"id": id, "holder": holder, "reason": reason}, "id", "holds",
        ))

    async def artifact_release(self, id: str, *, holder: str) -> ArtifactHolds:
        return cast(ArtifactHolds, await self._call(
            "artifact_release", {"id": id, "holder": holder}, "id", "holds",
        ))

    async def artifact_holds(self, id: str) -> ArtifactHolds:
        return cast(ArtifactHolds, await self._call("artifact_holds", {"id": id}, "id", "holds"))

    async def artifact_distill(
        self, id: str, *, mode: str = "brief", purpose: str = "", max_chars: int = 4000,
        cache_ttl_seconds: int | None = None, cache: bool = True,
    ) -> ArtifactDistillation:
        return cast(ArtifactDistillation, await self._call("artifact_distill", {
            "id": id, "mode": mode, "purpose": purpose, "max_chars": max_chars,
            "cache": cache, **_present(cache_ttl_seconds=cache_ttl_seconds),
        }, "source_artifact", "distilled_artifact", "digest"))

    async def artifact_distill_many(
        self, ids: Sequence[str], *, mode: str = "brief", purpose: str = "",
        max_chars: int = 8000, cache_ttl_seconds: int | None = None,
    ) -> ArtifactDistillationMany:
        return cast(ArtifactDistillationMany, await self._call("artifact_distill_many", {
            "ids": list(ids), "mode": mode, "purpose": purpose, "max_chars": max_chars,
            **_present(cache_ttl_seconds=cache_ttl_seconds),
        }, "source_artifacts", "distilled_artifact", "digest"))

    async def store_maintenance(
        self, *, action: MaintenanceAction = "report", dry_run: bool = True,
    ) -> MaintenanceReport:
        return cast(MaintenanceReport, await self._call("store_maintenance", {
            "action": action, "dry_run": dry_run,
        }, "action", "enforce", "dry_run", "candidates"))
