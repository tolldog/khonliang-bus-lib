import asyncio
import json

import httpx
import pytest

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
        result = await agent._dispatch_request({
            "operation": "inspect", "args": {"first": first},
            "trace_id": context.trace_id, "session_id": context.session_id,
            "origin": context.origin, "principal": context.principal,
        })
        assert current_request() is None
        if not first:
            second_finished.set()
        return result

    trusted = RequestContext("first", "session-one", "agent", "producer")
    untrusted = RequestContext("second", "session-two", "mcp", "mcp")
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
                    "operation": "inner", "args": {"origin": "agent"},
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
        result = await agent._dispatch_request({
            "operation": "outer", "trace_id": "outer-trace", "origin": "operator",
        })
    assert result == RequestContext("outer-trace", None, "operator", None)
    assert current_request() is None
    assert current_origin() == "unknown"
    assert not origin_is_trusted()


@pytest.mark.parametrize("credential", ["env", "file", None])
async def test_outbound_requests_propagate_token_and_parent(monkeypatch, tmp_path, credential):
    monkeypatch.delenv("KHONLIANG_BUS_TOKEN", raising=False)
    token_file = tmp_path / "test-token"
    monkeypatch.setenv("KHONLIANG_BUS_TOKEN_FILE", str(token_file))
    if credential:
        token_file.write_text("test-file\n", encoding="ascii")
    if credential == "env":
        monkeypatch.setenv("KHONLIANG_BUS_TOKEN", "test-env")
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

    class Agent(BaseAgent):
        @handler("forward")
        async def forward(self, args):
            await self.request(agent_type="downstream", operation="ping")
            await self.request_typed("downstream", "lookup")
            await StoreClient(self).artifact_list()
            await self._http.post(
                f"{self.bus_http_base}/v1/request",
                headers=bus_request_headers(),
                json={"operation": "raw", **bus_request_fields()},
            )

    agent = Agent("forwarder", "http://bus.invalid")
    await agent._http.aclose()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        agent._http = http
        await agent._dispatch_request({
            "operation": "forward", "trace_id": "parent", "origin": "mcp",
        })
        await agent.request(agent_type="downstream", operation="outside")

    assert [body["operation"] for body, _ in seen] == [
        "ping", "help", "lookup", "artifact_list", "raw", "outside",
    ]
    for body, auth in seen[:-1]:
        assert body["parent_trace_id"] == "parent"
        assert "origin" not in body
        assert auth == expected_auth
    assert "parent_trace_id" not in seen[-1][0]
    assert seen[-1][1] == expected_auth
