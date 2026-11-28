import hashlib
import hmac
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from khonliang_bus import (
    ArtifactHoldSpec,
    BaseAgent,
    StoreCapacity,
    StoreClient,
    StoreConflict,
    StoreHeld,
    StoreInvalid,
    StoreNotFound,
    StoreUnavailable,
)


ID = "art_existing"
META = {
    "id": ID, "sha256": hashlib.sha256(b"text").hexdigest(), "size_bytes": 4,
    "title": "Title", "kind": "note", "producer": "test", "session_id": "session",
    "trace_id": "trace", "content_type": "text/plain", "metadata": {},
    "source_artifacts": [], "created_at": "2026-11-27T00:00:00Z", "ttl": None,
}
VIEW = {"artifact": META, "text": "text", "truncated": False}
HOLDS = {"id": ID, "holds": [{"holder": "review", "reason": "citation", "created_at": 123.0}]}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "skill,pos,kw,expected_args,result",
    [
        ("artifact_get", (ID,), {"offset": 3}, {"id": ID, "offset": 3, "max_chars": 4000}, VIEW),
        ("artifact_head", (ID,), {}, {"id": ID, "lines": 80, "max_chars": 4000}, VIEW),
        ("artifact_tail", (ID,), {"lines": 2}, {"id": ID, "lines": 2, "max_chars": 4000}, VIEW),
        ("artifact_excerpt", (ID,), {"start_line": 2, "end_line": 3},
         {"id": ID, "start_line": 2, "end_line": 3, "max_chars": 4000}, VIEW),
        ("artifact_grep", (ID,), {"pattern": "text", "max_matches": 0},
         {"id": ID, "pattern": "text", "max_matches": 0, "context_lines": 10, "max_chars": 4000},
         {**VIEW, "matches": 1, "returned_matches": 0}),
        ("artifact_metadata", (ID,), {}, {"id": ID}, META),
        ("artifact_list", (), {"metadata": {"saved": False}, "since": 0},
         {"session_id": "", "kind": "", "producer": "", "limit": 20,
          "metadata": {"saved": False}, "since": 0}, {"artifacts": [META]}),
        ("artifact_commit", (ID,), {"content": "", "metadata": {}},
         {"id": ID, "content": "", "metadata": {}}, {"id": ID, "sha256": "digest", "size": 0}),
        ("artifact_hold", (ID,), {"holder": "review", "reason": "citation"},
         {"id": ID, "holder": "review", "reason": "citation"}, HOLDS),
        ("artifact_release", (ID,), {"holder": "review"},
         {"id": ID, "holder": "review"}, {"id": ID, "holds": []}),
        ("artifact_holds", (ID,), {}, {"id": ID}, HOLDS),
        ("artifact_distill", (ID,), {"cache": False},
         {"id": ID, "mode": "brief", "purpose": "", "max_chars": 4000, "cache": False},
         {"source_artifact": ID, "distilled_artifact": META, "digest": "text"}),
        ("artifact_distill_many", ((ID,),), {"cache_ttl_seconds": 123},
         {"ids": [ID], "mode": "brief", "purpose": "", "max_chars": 8000, "cache_ttl_seconds": 123},
         {"source_artifacts": [ID], "distilled_artifact": META, "digest": "text"}),
        ("store_maintenance", (), {}, {"action": "report", "dry_run": True},
         {"action": "report", "dry_run": True, "enforce": False, "candidates": []}),
    ],
)
async def test_skill_requests_preserve_wire_shapes(skill, pos, kw, expected_args, result):
    request = AsyncMock(return_value={"trace_id": "trace", "result": result})
    client = StoreClient(SimpleNamespace(request=request), timeout=12.5)
    assert await getattr(client, skill)(*pos, **kw) == result
    request.assert_awaited_once_with(
        agent_id="store-primary", operation=skill, args=expected_args, timeout=12.5,
        response_mode="raw",
    )


@pytest.mark.asyncio
async def test_create_and_reserve_use_keys_not_client_minted_ids():
    request = AsyncMock(side_effect=[META, {"id": "art_store_minted"}, META])
    client = StoreClient(SimpleNamespace(request=request))
    create = {"kind": "note", "title": "Title", "content": "text"}
    assert await client.artifact_create(**create) == META
    assert await client.artifact_reserve(kind="note", producer="test", session_id="session", ttl=5) == {
        "id": "art_store_minted",
    }
    assert await client.artifact_create(**create, id=ID, idempotency_key="resume-key") == META
    create_args, reserve_args, legacy_args = (call.kwargs["args"] for call in request.await_args_list)
    assert "id" not in create_args and "id" not in reserve_args
    assert re.fullmatch("[0-9a-f]{32}", create_args["idempotency_key"])
    assert re.fullmatch("[0-9a-f]{32}", reserve_args["idempotency_key"])
    assert create_args["idempotency_key"] != reserve_args["idempotency_key"]
    assert reserve_args["ttl"] == 5
    assert legacy_args["id"] == ID and legacy_args["idempotency_key"] == "resume-key"
    assert "hold" not in create_args


@pytest.mark.asyncio
@pytest.mark.parametrize("skill", ["artifact_create", "artifact_commit"])
async def test_write_submits_hold_atomically(skill):
    hold: ArtifactHoldSpec = {"holder": "review:123", "reason": "citation"}
    result = META if skill == "artifact_create" else {"id": ID, "sha256": META["sha256"], "size": 4}
    request = AsyncMock(return_value={"result": result})
    client = StoreClient(SimpleNamespace(request=request))

    if skill == "artifact_create":
        assert await client.artifact_create(kind="note", title="Title", content="text", hold=hold) == result
    else:
        assert await client.artifact_commit(ID, content="text", hold=hold) == result

    assert request.await_count == 1
    assert request.await_args.kwargs["operation"] == skill
    assert request.await_args.kwargs["args"]["hold"] == hold


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,exc_type",
    [("not_found", StoreNotFound), ("conflict", StoreConflict), ("capacity", StoreCapacity),
     ("invalid", StoreInvalid), ("held", StoreHeld), ("unavailable", StoreUnavailable),
     ("unknown", StoreUnavailable)],
)
@pytest.mark.parametrize("nested", [True, False])
async def test_typed_store_errors(code, exc_type, nested):
    result = {"error": {"code": code, "message": "skill error"}}
    wire = {"result": result} if nested else result
    client = StoreClient(SimpleNamespace(request=AsyncMock(return_value=wire)))
    with pytest.raises(exc_type, match="^skill error$"):
        await client.artifact_metadata(ID)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wire,exc_type",
    [({"result": {"error": "artifact not found"}}, StoreNotFound),
     ({"result": {"error": "duplicate artifact id: example"}}, StoreConflict),
     ({"result": {"error": "lines must be an integer"}}, StoreInvalid),
     ({"result": {"error": "bus unreachable"}}, StoreUnavailable),
     ({"error": "no healthy agent found for store-primary"}, StoreUnavailable),
     ({"result": {"error": {"code": []}}}, StoreUnavailable),
     ({"detail": "gateway timeout"}, StoreUnavailable),
     ({"result": None}, StoreUnavailable), ([], StoreUnavailable)],
)
async def test_legacy_errors_and_bad_envelopes(wire, exc_type):
    client = StoreClient(SimpleNamespace(request=AsyncMock(return_value=wire)))
    with pytest.raises(exc_type):
        await client.artifact_metadata(ID)


@pytest.mark.asyncio
@pytest.mark.parametrize("id", [None, ID])
async def test_ambiguous_write_is_not_retried_through_baseagent_transport(id):
    seen = []

    def handle(request):
        seen.append((request, json.loads(request.content)))
        raise httpx.ReadTimeout("response lost", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        agent = SimpleNamespace(bus_url="http://bus.invalid", _http=http)
        agent.request = BaseAgent.request.__get__(agent)
        with pytest.raises(StoreUnavailable, match="no confirmed Store response") as error:
            await StoreClient(agent, timeout=7).artifact_create(kind="k", title="t", content="data", id=id)
    assert isinstance(error.value.__cause__, httpx.ReadTimeout)
    assert len(seen) == 1
    request, body = seen[0]
    assert request.url.path == "/v1/request"
    assert request.extensions["timeout"]["read"] == 12
    assert body["timeout"] == 7 and body["response_mode"] == "raw"
    assert body["operation"] == "artifact_create" and body["agent_id"] == "store-primary"
    assert body["args"].get("id") == id


@pytest.mark.asyncio
async def test_operator_import_signs_exact_batch_without_leaking_secret():
    response = {"rows": [{"id": ID, "status": "identical", "identical_metadata_differs": True}]}
    request = AsyncMock(return_value={"result": response})
    client = StoreClient(SimpleNamespace(request=request))
    row = {
        "id": ID, "kind": "note", "title": "合計", "producer": "test", "session_id": "session",
        "content_b64": "w6kNCg==", "sha256": hashlib.sha256(b"\xc3\xa9\r\n").hexdigest(),
        "size": 4, "metadata": {"n": 3}, "source_artifacts": [], "ttl": None,
        "created_at": "2026-11-27T00:00:00Z",
    }
    for dry_run in (True, False):
        assert await client.artifact_import(rows=[row], operator_secret=b"secret", dry_run=dry_run) == response
    first, second = (call.kwargs["args"] for call in request.await_args_list)
    assert first["operator_nonce"] != second["operator_nonce"]
    for args, dry_run in ((first, True), (second, False)):
        payload = {
            "rows": [row], "dry_run": dry_run, "operator_timestamp": args["operator_timestamp"],
            "operator_nonce": args["operator_nonce"],
        }
        assert type(payload["operator_timestamp"]) is int
        assert re.fullmatch("[0-9a-f]{32}", payload["operator_nonce"])
        wire = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        signature = hmac.new(b"secret", wire.encode(), hashlib.sha256).hexdigest()
        assert args == {**payload, "operator_signature": signature}
    with pytest.raises(StoreInvalid, match="operator_secret"):
        await client.artifact_import(rows=[row], operator_secret=b"")
    assert request.await_count == 2


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_timeouts(timeout):
    with pytest.raises(StoreInvalid, match="timeout"):
        StoreClient(SimpleNamespace(request=AsyncMock()), timeout=timeout)
