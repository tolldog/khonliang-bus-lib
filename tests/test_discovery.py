"""UDS discovery + transport (fr_khonliang-bus-lib_042279e2).

Resolution-order tests mirror khonliang-bus ``tests/test_uds_discovery.py`` so
bus-lib's ``discover_bus`` cannot drift from the bus reference.
"""

from __future__ import annotations

import asyncio
import json
import socket

import pytest
from websockets.asyncio.server import serve, unix_serve

from khonliang_bus import BaseAgent
from khonliang_bus.client import BusClient
from khonliang_bus.connector import BusConnector
from khonliang_bus.discovery import discover_bus, ws_url

SOCK_ATTR = "khonliang_bus.discovery.BUS_SOCK_PATH"


# -- discover_bus resolution order ------------------------------------------


def test_discover_bus_explicit_wins(monkeypatch):
    monkeypatch.setenv("KHONLIANG_BUS_URL", "http://env:2")
    assert discover_bus("http://explicit:1") == "http://explicit:1"


def test_discover_bus_env(monkeypatch):
    monkeypatch.setenv("KHONLIANG_BUS_URL", "http://env:2")
    assert discover_bus() == "http://env:2"


def test_discover_bus_live_socket(monkeypatch, tmp_path):
    monkeypatch.delenv("KHONLIANG_BUS_URL", raising=False)
    sock = tmp_path / "bus.sock"
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock))
    srv.listen(1)
    monkeypatch.setattr(SOCK_ATTR, sock)
    try:
        assert discover_bus() == f"unix://{sock}"
    finally:
        srv.close()


def test_discover_bus_ignores_dead_socket(monkeypatch, tmp_path):
    monkeypatch.delenv("KHONLIANG_BUS_URL", raising=False)
    sock = tmp_path / "bus.sock"
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(str(sock))
    s.close()  # file remains, nothing listening
    monkeypatch.setattr(SOCK_ATTR, sock)
    assert discover_bus() == "http://localhost:8787"


def test_discover_bus_fallback(monkeypatch, tmp_path):
    monkeypatch.delenv("KHONLIANG_BUS_URL", raising=False)
    monkeypatch.setattr(SOCK_ATTR, tmp_path / "absent.sock")
    assert discover_bus() == "http://localhost:8787"


def test_ws_url_uds_uses_dummy_host():
    assert ws_url("unix:///x/bus.sock", "/v1/agent") == "ws://localhost/v1/agent"


# -- from_cli --------------------------------------------------------------


def test_from_cli_bus_optional(monkeypatch):
    monkeypatch.setenv("KHONLIANG_BUS_URL", "unix:///x/bus.sock")
    agent = BaseAgent.from_cli(["--id", "a1"])
    assert agent.bus_url == "unix:///x/bus.sock"
    assert agent.bus_http_base == "http://localhost"


def test_from_cli_tcp_unchanged(monkeypatch):
    monkeypatch.setenv("KHONLIANG_BUS_URL", "http://env:2")
    agent = BaseAgent.from_cli(["--id", "a1", "--bus", "http://localhost:8787/"])
    assert agent.bus_url == "http://localhost:8787"
    assert agent.bus_http_base == "http://localhost:8787"


# -- E2E: real UDS, auto-discovered ------------------------------------------


async def test_agent_connects_over_uds_without_bus_arg(monkeypatch, tmp_path):
    """No --bus: agent discovers the live socket, registers over WS and
    completes an HTTP round-trip, both through the UDS."""
    monkeypatch.delenv("KHONLIANG_BUS_URL", raising=False)
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-agent")
    sock = tmp_path / "bus.sock"
    monkeypatch.setattr(SOCK_ATTR, sock)
    registered: list[dict] = []

    async def ws_handler(conn):
        assert conn.request.path == "/v1/agent"
        assert conn.request.headers["Authorization"] == "Bearer test-agent"
        registered.append(json.loads(await conn.recv()))
        await conn.send(json.dumps({"type": "registered"}))
        await conn.wait_closed()

    def process_request(conn, request):
        if request.path == "/v1/status":
            return conn.respond(200, json.dumps({"installed_agents": []}))
        return None  # proceed with the WS handshake

    async with unix_serve(ws_handler, str(sock), process_request=process_request):
        agent = BaseAgent.from_cli(["--id", "uds-agent"])
        assert agent.bus_url == f"unix://{sock}"
        try:
            r = await agent._http.get(f"{agent.bus_http_base}/v1/status")
            assert r.status_code == 200
            assert "installed_agents" in r.json()

            conn = BusConnector(bus_url=agent.bus_url, agent_id=agent.agent_id)
            await conn.connect_and_register(agent_type="base", version="0", pid=1, skills=[])
            assert conn.connected
            assert registered and registered[0]["id"] == "uds-agent"
            await conn.disconnect()
        finally:
            await agent._http.aclose()


@pytest.mark.parametrize("source", ["env", "file"])
async def test_connector_authenticates_tcp_initial_connection_and_reconnect(monkeypatch, tmp_path, source):
    if source == "env":
        monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-agent")
    else:
        path = tmp_path / "origin-test-token"
        path.write_text("test-agent\n")
        monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN_FILE", str(path))

    seen = asyncio.Queue()
    disconnect_first = asyncio.Event()

    first_connection = True

    async def handler(conn):
        nonlocal first_connection
        first, first_connection = first_connection, False
        assert conn.request.path == "/v1/agent"
        payload = json.loads(await conn.recv())
        await conn.send(json.dumps({"type": "registered"}))
        seen.put_nowait((conn.request.headers.get("Authorization"), payload["id"]))
        if first:
            await disconnect_first.wait()
            await conn.close()
        else:
            await conn.wait_closed()

    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connector = BusConnector(f"http://127.0.0.1:{port}", "test-agent", reconnect_delay=0.01)
        receive_loop = None
        try:
            await asyncio.wait_for(
                connector.connect_and_register(agent_type="test", version="1", pid=1, skills=[]),
                timeout=2,
            )
            receive_loop = asyncio.create_task(connector.run())
            assert await asyncio.wait_for(seen.get(), timeout=2) == ("Bearer test-agent", "test-agent")
            disconnect_first.set()
            assert await asyncio.wait_for(seen.get(), timeout=2) == ("Bearer test-agent", "test-agent")
        finally:
            disconnect_first.set()
            await connector.disconnect()
            if receive_loop is not None:
                await asyncio.wait_for(receive_loop, timeout=2)


async def test_bus_http_base_dials_socket(tmp_path, monkeypatch):
    """unix:// bus: the agent's HTTP requests dial the socket and authenticate."""
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-agent")
    sock = tmp_path / "bus.sock"
    seen = []

    def process_request(conn, request):
        seen.append((request.path, request.headers.get("Authorization")))
        return conn.respond(200, "ok")

    async def noop(conn):  # pragma: no cover - never reached
        pass

    async with unix_serve(noop, str(sock), process_request=process_request):
        agent = BaseAgent("a1", f"unix://{sock}")
        try:
            assert agent.bus_http_base == "http://localhost"
            r = await agent._http.get(f"{agent.bus_http_base}/v1/ping")
        finally:
            await agent._http.aclose()
    assert r.status_code == 200
    assert seen == [("/v1/ping", "Bearer test-agent")]


async def test_bus_client_http_over_uds(tmp_path, monkeypatch):
    """BusClient's sync HTTP path dials the socket and authenticates too."""
    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", "test-client")
    sock = tmp_path / "bus.sock"
    seen = []

    def process_request(conn, request):
        seen.append(request.headers.get("Authorization"))
        return conn.respond(200, "[]")

    async def noop(conn):  # pragma: no cover - never reached
        pass

    async with unix_serve(noop, str(sock), process_request=process_request):
        client = BusClient(f"unix://{sock}", "sub", register=False)
        try:
            services = await asyncio.to_thread(client.services)
        finally:
            client._http.close()
    assert services == []
    assert seen == ["Bearer test-client"]
