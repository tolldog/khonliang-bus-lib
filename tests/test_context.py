import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
import websockets

from khonliang_bus import (
    BaseAgent,
    RequestContext,
    StoreClient,
    bus_request_fields,
    bus_request_headers,
    current_origin,
    current_request,
    handler,
    origin_is_trusted,
)
from khonliang_bus.connector import BusConnector
from khonliang_bus.context import _request_scope
from khonliang_bus.edge import EdgeAuthError


async def _dispatch_websocket(agent, msg):
    with _request_scope(msg, from_websocket=True):
        return await agent._dispatch_request(msg)


@pytest.mark.parametrize("origin, trusted", [
    ("agent", True), ("operator", True), ("mcp", False),
    ("gateway", False), ("unknown", False), ("unexpected", False),
])
def test_origin_trust(origin, trusted):
    assert origin_is_trusted(origin) is trusted


async def test_concurrent_handlers_keep_their_own_context_including_in_threads():
    first_entered = asyncio.Event()
    second_finished = asyncio.Event()

    class Agent(BaseAgent):
        @handler("inspect")
        async def inspect(self, args):
            before = current_request()
            if args["first"]:
                first_entered.set()
                await asyncio.wait_for(second_finished.wait(), 2)
            in_thread = await asyncio.to_thread(current_request)
            return before, in_thread, current_origin(), origin_is_trusted()

    agent = Agent("inspector", "http://bus.invalid")

    async def dispatch(context, first):
        result = await _dispatch_websocket(agent, {
            "operation": "inspect", "args": {"first": first},
            "trace_id": context.trace_id, "session_id": context.session_id,
            "origin": context.origin, "principal": context.principal,
        })
        assert current_request() is None
        if not first:
            second_finished.set()
        return result

    trusted = RequestContext("first", "session-one", "agent", "producer", transport="ws")
    untrusted = RequestContext("second", "session-two", "mcp", "mcp", transport="ws")
    async with agent._http:
        first = asyncio.create_task(dispatch(trusted, True))
        try:
            await asyncio.wait_for(first_entered.wait(), 2)
            assert current_request() is None
            assert await dispatch(untrusted, False) == (untrusted, untrusted, "mcp", False)
        finally:
            second_finished.set()
            assert await first == (trusted, trusted, "agent", True)


async def test_nested_legacy_dispatch_fails_closed_and_restores_context_on_error():
    class Agent(BaseAgent):
        @handler("outer")
        async def outer(self, args):
            with pytest.raises(RuntimeError, match="handler failed"):
                await self._dispatch_request({
                    "operation": "inner", "origin": "agent", "principal": "claimed-agent",
                })
            return current_request()

        @handler("inner")
        async def inner(self, args):
            assert current_request() == RequestContext(None, None, "unknown", None)
            assert not origin_is_trusted()
            assert bus_request_fields() == {}
            raise RuntimeError("handler failed")

    agent = Agent("inspector", "http://bus.invalid")
    async with agent._http:
        result = await _dispatch_websocket(agent, {
            "operation": "outer", "trace_id": "outer-trace", "origin": "operator",
        })
    assert result == RequestContext("outer-trace", None, "operator", None, transport="ws")
    assert current_request() is None
    assert current_origin() == "unknown"
    assert not origin_is_trusted()


@pytest.mark.parametrize("custom_connector", [False, True])
async def test_only_websocket_delivery_can_set_request_origin(monkeypatch, custom_connector):
    class Agent(BaseAgent):
        @handler("inspect")
        async def inspect(self, args):
            request = current_request()
            return {
                "trace_id": request.trace_id,
                "session_id": request.session_id,
                "origin": request.origin,
                "principal": request.principal,
                "trusted": origin_is_trusted(),
            }

    frame = {
        "type": "request", "correlation_id": "inspect-1", "operation": "inspect",
        "trace_id": "trace-1", "session_id": "session-1", "origin": "agent",
        "principal": "on-host-agent",
    }
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_signal_handler", lambda *args: None)
    reply = loop.create_future()

    async def bus(ws):
        await ws.recv()
        await ws.send('{"type": "registered"}')
        await ws.send(json.dumps(frame))
        reply.set_result(json.loads(await ws.recv()))
        await ws.wait_closed()

    async with websockets.serve(bus, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        agent = Agent("inspector", f"http://127.0.0.1:{port}")
        # A callback can supply the same JSON as the bus; the transport is
        # the only thing that distinguishes the two invocations.
        assert await agent._dispatch_request(frame) == {
            "trace_id": "trace-1", "session_id": "session-1",
            "origin": "unknown", "principal": None, "trusted": False,
        }
        if custom_connector:
            connector = BusConnector(agent.bus_url, agent.agent_id, on_request=agent._dispatch_request)
            agent._connector = connector
            await connector.connect_and_register(agent.agent_type, agent.version, os.getpid(), [])
            run = asyncio.create_task(connector.run())
        else:
            run = asyncio.create_task(agent.start())
        try:
            result = await asyncio.wait_for(reply, 3)
        finally:
            await agent.shutdown()
            await asyncio.wait_for(run, 3)

    assert result == {
        "type": "response", "correlation_id": "inspect-1",
        "result": {
            "trace_id": "trace-1", "session_id": "session-1",
            "origin": "agent", "principal": "on-host-agent", "trusted": True,
        },
    }


def test_injected_token_is_removed_from_subprocess_environment(monkeypatch):
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-injected")
    assert bus_request_headers() == {"Authorization": "Bearer test-injected"}
    assert "KHONLIANG_BUS_ORIGIN_TOKEN" not in os.environ
    assert bus_request_headers() == {"Authorization": "Bearer test-injected"}


def test_file_token_is_cached_and_reloaded_at_new_mtime(tmp_path, monkeypatch):
    token_file = tmp_path / "test-token"
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN_FILE", str(token_file))
    token_file.write_text("test-original\n", encoding="ascii")
    reads = 0
    read_text = Path.read_text

    def counted_read(path, *args, **kwargs):
        nonlocal reads
        if path == token_file:
            reads += 1
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counted_read)
    for _ in range(2):
        assert bus_request_headers() == {"Authorization": "Bearer test-original"}
    assert reads == 1
    assert os.environ["KHONLIANG_BUS_ORIGIN_TOKEN_FILE"] == str(token_file)

    old_stat = token_file.stat()
    token_file.write_text("test-rotated\n", encoding="ascii")
    os.utime(token_file, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 2_000_000_000))
    assert bus_request_headers() == {"Authorization": "Bearer test-rotated"}
    assert reads == 2


def test_unreadable_token_file_warns_once_and_recovers(tmp_path, monkeypatch, caplog):
    token_file = tmp_path / "not-yet-readable"
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN_FILE", str(token_file))
    for _ in range(2):
        assert bus_request_headers() == {}
    assert [r.getMessage() for r in caplog.records if r.name == "khonliang_bus.context"] == [
        f"Unable to read bus origin token file {str(token_file)!r}",
    ]
    token_file.write_text("test-recovered\n", encoding="ascii")
    assert bus_request_headers() == {"Authorization": "Bearer test-recovered"}


@pytest.mark.parametrize("credential", ["env", "file", None])
@pytest.mark.parametrize("transport", ["http", "ws"])
async def test_outbound_requests_propagate_token_and_parent(monkeypatch, tmp_path, credential, transport):
    token_file = tmp_path / "test-token"
    token_file.write_text("test-file\n", encoding="ascii")
    lifecycle_file = tmp_path / "lifecycle-token"
    lifecycle_file.write_text("test-lifecycle\n", encoding="ascii")
    monkeypatch.setenv("KHONLIANG_BUS_TOKEN_FILE", str(lifecycle_file))
    if credential:
        monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN_FILE", str(token_file))
    if credential == "env":
        monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-env")
    expected_auth = None if credential is None else f"Bearer test-{credential}"
    seen = []

    def respond(request):
        assert request.url.path == "/v1/request"
        body = json.loads(request.content)
        seen.append((body, request.headers.get("Authorization")))
        if body["operation"] == "help":
            return httpx.Response(200, json={
                "result": {"skills": [{"name": "lookup", "found": True, "schema": {}}]},
            })
        return httpx.Response(200, json={"result": {"artifacts": []}})

    async_client = httpx.AsyncClient

    class Agent(BaseAgent):
        @handler("forward")
        async def forward(self, args):
            await self.request(agent_type="downstream", operation="ping")
            await self.request_typed("downstream", "lookup")
            await StoreClient(self).artifact_list()
            async def explicit_call():
                await self._http.post(
                    f"{self.bus_http_base}/v1/request",
                    headers={"Authorization": "Bearer test-explicit"},
                    json={"operation": "explicit", **bus_request_fields()},
                )

            if transport == "http":
                with pytest.raises(EdgeAuthError, match="not available to direct dispatch"):
                    await explicit_call()
            else:
                await explicit_call()
            async with async_client(transport=httpx.MockTransport(respond)) as raw_http:
                await raw_http.post(
                    f"{self.bus_http_base}/v1/request",
                    headers=bus_request_headers(),
                    json={"operation": "raw", **bus_request_fields()},
                )

    def mock_client(*, transport=None, **kwargs):
        return async_client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", mock_client)
    agent = Agent("forwarder", "http://bus.invalid")
    assert "KHONLIANG_BUS_ORIGIN_TOKEN" not in os.environ
    frame = {"operation": "forward", "trace_id": "parent", "origin": "mcp"}
    async with agent._http:
        if transport == "ws":
            await _dispatch_websocket(agent, frame)
        else:
            await agent._dispatch_request(frame)
        await agent.request(agent_type="downstream", operation="outside")

    expected_operations = ["ping", "help", "lookup", "artifact_list"]
    if transport == "ws":
        expected_operations.append("explicit")
    assert [body["operation"] for body, _ in seen] == expected_operations + ["raw", "outside"]
    for body, auth in seen[:-1]:
        assert body["parent_trace_id"] == "parent"
        assert "origin" not in body
        if transport == "http":
            assert auth is None
        elif body["operation"] == "explicit":
            assert auth == "Bearer test-explicit"
        else:
            assert auth == expected_auth
    assert "parent_trace_id" not in seen[-1][0]
    assert seen[-1][1] == expected_auth
