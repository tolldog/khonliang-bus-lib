import asyncio
import json
import logging
import traceback
from contextlib import aclosing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from websockets.asyncio.server import serve

from khonliang_bus import edge as edge_module
from khonliang_bus.agent import BaseAgent
from khonliang_bus.client import BusClient
from khonliang_bus.connector import BusConnector
from khonliang_bus.discovery import async_http_client, http_client, ws_connect
from khonliang_bus.edge import EdgeAuthError, EdgeConfig, EdgeRequest, file_credential_provider
from khonliang_bus.store_client import StoreClient, StoreUnavailable

BUS_TOKEN = "synthetic-origin-credential"
LIFECYCLE_TOKEN = "synthetic-lifecycle-credential"


def bus_url(server):
    return f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


@contextmanager
def serve_http(respond):
    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status, headers, body = respond(self.path, self.headers.get("Authorization"))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body.encode())

        do_GET = do_POST = do_DELETE = handle_request

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.asyncio
async def test_whole_route_credentials():
    seen = []
    selections = []

    def credential(request):
        selections.append((request.method, request.path, request.audience))
        return LIFECYCLE_TOKEN if request.audience == "lifecycle" else BUS_TOKEN

    def handle_http(path, header):
        seen.append((path, header))
        required = LIFECYCLE_TOKEN if path.startswith("/v1/install") else BUS_TOKEN
        if header != f"Bearer {required}":
            return 403, {}, "wrong audience"
        if path == "/v1/services":
            return 200, {}, "[]"
        if path == "/v1/request":
            return 200, {}, '{"result":{"id":"artifact-1","sha256":"digest","size_bytes":1}}'
        return 200, {}, "{}"

    def check_ws(conn, request):
        header = request.headers.get("Authorization")
        seen.append((request.path, header))
        if header != f"Bearer {BUS_TOKEN}":
            return conn.respond(403, "wrong audience")
        return None

    async def handle_ws(conn):
        await conn.recv()
        payload = {"type": "registered"} if conn.request.path == "/v1/agent" else {"id": "event-1"}
        await conn.send(json.dumps(payload))

    edge = EdgeConfig(credential, mode="enforce")
    with serve_http(handle_http) as url:
        async with async_http_client(url, 2, edge=edge) as http:
            assert (await http.get("/v1/health")).status_code == 200
        async with async_http_client(url, 2, edge=edge, lifecycle=True) as http:
            assert (await http.post("/v1/install/agent/start")).status_code == 200

        def sync_calls():
            with BusClient(url, "sub", edge=edge) as client:
                client.heartbeat()
                assert client.services() == []
                client.publish("test", {})
                client.ack("msg")
                client.nack("msg", "test")

        await asyncio.to_thread(sync_calls)
        agent = BaseAgent("agent", url, edge=edge)
        try:
            await agent.register_http("http://127.0.0.1:1234/callback")
            await agent.nack("msg", "test")
            await agent.get_session_context("s")
            await agent.update_session_context("s", public={"test": True})
            assert (await agent.request(operation="test"))["result"]["id"] == "artifact-1"
            result = await StoreClient(agent).artifact_create(kind="test", title="Test", content="Synthetic")
            assert result["id"] == "artifact-1"
            await asyncio.to_thread(agent._do_install)
            await asyncio.to_thread(agent._do_uninstall)
        finally:
            await agent._http.aclose()
    async with serve(handle_ws, "127.0.0.1", 0, process_request=check_ws) as server:
        url = bus_url(server)
        connector = BusConnector(url, "agent", edge=edge)
        try:
            await connector.connect_and_register("test", "1", 1, [])
        finally:
            await connector.disconnect()
        subscriber = BusClient(url, "sub", register=False, edge=edge)
        try:
            async with aclosing(subscriber.subscribe("test", reconnect=False)) as messages:
                assert (await anext(messages)).id == "event-1"
        finally:
            subscriber._http.close()

    assert selections == [
        ("GET", "/v1/health", "bus"), ("POST", "/v1/install/agent/start", "lifecycle"),
        ("POST", "/v1/register", "bus"), ("POST", "/v1/heartbeat", "bus"),
        ("GET", "/v1/services", "bus"), ("POST", "/v1/publish", "bus"),
        ("POST", "/v1/ack", "bus"), ("POST", "/v1/nack", "bus"),
        ("POST", "/v1/deregister", "bus"), ("POST", "/v1/register", "bus"),
        ("POST", "/v1/nack", "bus"), ("GET", "/v1/session/s/context", "bus"),
        ("POST", "/v1/session/s/context", "bus"), ("POST", "/v1/request", "bus"),
        ("POST", "/v1/request", "bus"), ("POST", "/v1/install", "lifecycle"),
        ("DELETE", "/v1/install/agent", "lifecycle"), ("GET", "/v1/agent", "bus"),
        ("GET", "/v1/subscribe", "bus"),
    ]
    assert len(seen) == len(selections)


@pytest.mark.asyncio
async def test_wrong_audience_is_not_retried_or_exposed(caplog):
    seen = []

    def respond_http(path, header):
        seen.append((path, header))
        return 403, {}, f"rejected {header}"

    def respond_ws(conn, request):
        header = request.headers.get("Authorization")
        seen.append((request.path, header))
        return conn.respond(403, f"rejected {header}")

    caplog.set_level(logging.DEBUG, logger="websockets.client")
    edge = EdgeConfig(lambda _: LIFECYCLE_TOKEN)
    with serve_http(respond_http) as url:
        async with async_http_client(url, 2, edge=edge) as http:
            with pytest.raises(EdgeAuthError) as error:
                await http.get("/v1/health")
            assert error.value.status_code == 403
            assert LIFECYCLE_TOKEN not in "".join(traceback.format_exception(error.value))
        agent = BaseAgent("agent", url, edge=edge)
        try:
            with pytest.raises(StoreUnavailable, match="authorization failed") as error:
                await StoreClient(agent).artifact_create(kind="test", title="Test", content="Synthetic")
            assert LIFECYCLE_TOKEN not in "".join(traceback.format_exception(error.value))
        finally:
            await agent._http.aclose()
    async with serve(None, "127.0.0.1", 0, process_request=respond_ws) as server:
        with pytest.raises(EdgeAuthError) as error:
            async with ws_connect(bus_url(server), "/v1/subscribe", edge=edge):
                pytest.fail("Unauthorized connection was accepted")
        assert error.value.status_code == 403
        assert LIFECYCLE_TOKEN not in "".join(traceback.format_exception(error.value))
    assert seen == [(path, f"Bearer {LIFECYCLE_TOKEN}") for path in ("/v1/health", "/v1/request", "/v1/subscribe")]
    assert LIFECYCLE_TOKEN not in caplog.text


@pytest.mark.asyncio
async def test_credentials_and_redirects_cannot_escape(caplog, monkeypatch):
    seen = []

    def redirect(conn, request):
        seen.append(request.path)
        response = conn.respond(307, "redirect")
        response.headers["Location"] = "/anonymous-fallback"
        return response

    def broken_provider(request):
        raise RuntimeError(BUS_TOKEN)

    monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN", BUS_TOKEN)
    async with serve(None, "127.0.0.1", 0, process_request=redirect) as server:
        url = bus_url(server)
        edge = EdgeConfig(broken_provider, mode="warn")
        async with async_http_client(url, 2, edge=edge) as http:
            with pytest.raises(EdgeAuthError) as error:
                await http.get("/v1/health")
            assert BUS_TOKEN not in "".join(traceback.format_exception(error.value))
        with pytest.raises(EdgeAuthError, match="credential unavailable"):
            await ws_connect(url, "/v1/subscribe", edge=edge)

        edge = EdgeConfig(lambda _: BUS_TOKEN, mode="enforce")
        async with async_http_client(url, 2, edge=edge) as http:
            with pytest.raises(EdgeAuthError, match="must not appear in a URL"):
                await http.get("/v1/health", params={"credential": BUS_TOKEN})
            with pytest.raises(EdgeAuthError, match="does not target"):
                await http.get("http://example.invalid/v1/health")
            with pytest.raises(EdgeAuthError, match="authentication must not be bypassed"):
                await http.get("/v1/health", auth=None)
            with pytest.raises(EdgeAuthError, match="redirects are not allowed"):
                await http.get("/v1/health", follow_redirects=True)
        with pytest.raises(EdgeAuthError, match="HTTP 307"):
            await ws_connect(url, "/v1/subscribe", edge=edge)
    assert seen == ["/v1/health", "/v1/subscribe"]
    assert BUS_TOKEN not in caplog.text


@pytest.mark.parametrize("mode", [None, "off", "warn", "enforce"])
@pytest.mark.parametrize("broken_file", [False, True])
def test_implicit_credential_rollout_modes(monkeypatch, caplog, tmp_path, mode, broken_file):
    monkeypatch.delenv("KHONLIANG_BUS_ORIGIN_TOKEN", raising=False)
    monkeypatch.delenv("KHONLIANG_BUS_ORIGIN_TOKEN_FILE", raising=False)
    monkeypatch.setattr(edge_module, "_warned_routes", {})
    if mode is None:
        monkeypatch.delenv("KHONLIANG_EDGE_MODE", raising=False)
    else:
        monkeypatch.setenv("KHONLIANG_EDGE_MODE", mode)
    if broken_file:
        monkeypatch.setenv("KHONLIANG_BUS_ORIGIN_TOKEN_FILE", str(tmp_path / "missing"))
    warn = mode in (None, "warn")
    reject = mode == "enforce" or (warn and broken_file)
    seen = []

    def respond(path, header):
        seen.append((path, header))
        return 200, {}, "{}"

    with serve_http(respond) as url, http_client(url, 2) as client:
        for path in ("/v1/health", "/v1/health", "/v1/services", "/v1/services"):
            if reject:
                with pytest.raises(EdgeAuthError, match="credential unavailable"):
                    client.get(path)
            else:
                assert client.get(path).status_code == 200
    assert seen == ([] if reject else [("/v1/health", None)] * 2 + [("/v1/services", None)] * 2)
    assert caplog.text.count("credential unavailable") == (2 if warn else 0)
    assert caplog.text.count("Unable to read bus origin token file") == (1 if mode == "off" and broken_file else 0)


def test_file_credentials_rotate_and_cannot_cross_audiences(tmp_path):
    path = tmp_path / "test-credential"
    provider = file_credential_provider(path)
    edge = EdgeConfig(provider)
    request = EdgeRequest("http://127.0.0.1", "GET", "/v1/health", "bus")
    path.write_text(BUS_TOKEN + "\n")
    path.chmod(0o640)
    assert provider(request) == BUS_TOKEN
    successor = tmp_path / "successor"
    successor.write_text("synthetic-origin-successor\n")
    successor.chmod(0o600)
    successor.replace(path)
    assert provider(request) == "synthetic-origin-successor"
    with http_client(request.bus_url, 2, lifecycle=True, edge=edge) as client:
        with pytest.raises(EdgeAuthError, match="credential unavailable"):
            client.post("/v1/install")


@pytest.mark.parametrize("mode", [0o644, 0o642, 0o641, 0o660])
def test_file_provider_refuses_insecure_mode(tmp_path, mode):
    path = tmp_path / "test-credential"
    path.write_text(BUS_TOKEN)
    path.chmod(mode)
    request = EdgeRequest("http://127.0.0.1", "GET", "/v1/health", "bus")
    with pytest.raises(EdgeAuthError, match="unsafe bus credential file"):
        file_credential_provider(path)(request)


def test_file_provider_refuses_oversize_credentials(tmp_path):
    path = tmp_path / "test-credential"
    path.write_bytes(b"x" * 4097)
    path.chmod(0o600)
    request = EdgeRequest("http://127.0.0.1", "GET", "/v1/health", "bus")
    with pytest.raises(EdgeAuthError, match="exceeds 4 KiB"):
        file_credential_provider(path)(request)
