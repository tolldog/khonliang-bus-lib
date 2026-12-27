"""Tests for the WebSocket connector."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest
import websockets

from khonliang_bus.connector import BusConnector


def test_ws_url_http():
    c = BusConnector("http://localhost:8787", "test")
    assert c._ws_url("/v1/agent") == "ws://localhost:8787/v1/agent"


def test_ws_url_https():
    c = BusConnector("https://bus.example.com", "test")
    assert c._ws_url("/v1/agent") == "wss://bus.example.com/v1/agent"


def test_ws_url_strips_trailing_slash():
    c = BusConnector("http://localhost:8787/", "test")
    assert c._ws_url("/v1/agent") == "ws://localhost:8787/v1/agent"


def test_ws_url_with_port():
    c = BusConnector("https://bus.example.com:9443", "test")
    assert c._ws_url("/v1/agent") == "wss://bus.example.com:9443/v1/agent"


def test_initial_state():
    c = BusConnector("http://localhost:8787", "test-agent")
    assert c.agent_id == "test-agent"
    assert c.connected is False
    assert c.registered is False


@pytest.mark.asyncio
async def test_connect_fails_with_clear_error():
    c = BusConnector("http://localhost:1", "test-agent")
    with pytest.raises(RuntimeError, match="failed to connect"):
        await c.connect_and_register(
            agent_type="test",
            version="0.1.0",
            pid=1234,
            skills=[],
        )


@pytest.mark.asyncio
async def test_connect_error_includes_agent_id():
    c = BusConnector("http://localhost:1", "my-agent-42")
    with pytest.raises(RuntimeError, match="my-agent-42"):
        await c.connect_and_register("test", "0.1.0", 1, [])


@pytest.mark.asyncio
async def test_connect_error_includes_bus_url():
    c = BusConnector("http://localhost:1", "test")
    with pytest.raises(RuntimeError, match="localhost:1"):
        await c.connect_and_register("test", "0.1.0", 1, [])


@pytest.mark.asyncio
async def test_connect_and_register_omits_launch_fields_when_not_provided():
    """Backward compat: callers that don't pass launch_spec/launch_info keep the
    prior register-payload shape — older buses won't see unexpected keys.

    fr_khonliang-bus-lib_2cfc0de6 / fr_khonliang-bus-lib_cccaa6a9 — the
    contract extension is additive.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    with pytest.raises(RuntimeError):  # bus unreachable; payload still built
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1234, skills=[],
        )
    payload = c._registration_payload
    assert "launch_spec" not in payload
    assert "launch_info" not in payload
    # Existing fields stay intact.
    assert payload["type"] == "register"
    assert payload["id"] == "test-agent"
    assert payload["pid"] == 1234


@pytest.mark.asyncio
async def test_connect_and_register_includes_launch_spec_when_provided():
    """Fixture shape mirrors what ``capture_launch_spec()`` actually emits:
    field name is ``args`` (not ``argv``), interpreter is stripped.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    spec = {
        "executable": "/opt/x/.venv/bin/python",
        "args": ["-m", "x.agent", "--config", "/etc/x/config.yaml"],
        "cwd": "/opt/x",
        "config": "/etc/x/config.yaml",
    }
    with pytest.raises(RuntimeError):
        await c.connect_and_register(
            agent_type="test",
            version="0.1.0",
            pid=1234,
            skills=[],
            launch_spec=spec,
        )
    assert c._registration_payload["launch_spec"] == spec
    assert "launch_info" not in c._registration_payload


@pytest.mark.asyncio
async def test_connect_and_register_includes_launch_info_when_provided():
    """Fixture matches the real shape from ``capture_launch_info()``: no
    ``pid`` (top-level payload field) and no spec-side keys.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    info = {
        "started_at": 1234567.0,
        "commit_sha": "deadbeef" * 5,
        "branch": "main",
        "dirty": False,
    }
    with pytest.raises(RuntimeError):
        await c.connect_and_register(
            agent_type="test",
            version="0.1.0",
            pid=1234,
            skills=[],
            launch_info=info,
        )
    assert c._registration_payload["launch_info"] == info
    assert "launch_spec" not in c._registration_payload
    # Top-level pid is the authoritative source; launch_info doesn't carry one.
    assert c._registration_payload["pid"] == 1234


@pytest.mark.asyncio
async def test_connect_and_register_includes_both_launch_fields():
    """The common case: agent sends both at registration. Shapes mirror
    the real ``capture_launch_*`` outputs — ``args`` not ``argv``, no
    ``pid`` in ``launch_info``.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    spec = {"executable": "/x", "args": ["-m", "x"], "cwd": "/", "config": None}
    info = {"started_at": 0.0, "commit_sha": None, "branch": None, "dirty": None}
    with pytest.raises(RuntimeError):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
            launch_spec=spec, launch_info=info,
        )
    assert c._registration_payload["launch_spec"] == spec
    assert c._registration_payload["launch_info"] == info
    assert c._registration_payload["pid"] == 1


@pytest.mark.asyncio
async def test_connect_and_register_omits_welcome_when_not_provided():
    """fr_khonliang-bus_f96722dd: welcome is additive. Calls that don't
    pass it keep the prior payload shape so older buses see no
    unexpected keys.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    with pytest.raises(RuntimeError):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
        )
    assert "welcome" not in c._registration_payload


@pytest.mark.asyncio
async def test_connect_and_register_includes_welcome_when_provided():
    """Welcome dict is forwarded verbatim — the connector is a passthrough.

    The shape is whatever ``handle_welcome`` returns; the bus is
    responsible for persistence + serving. This test only verifies the
    wire layer (fr_khonliang-bus_f96722dd contract extension on
    bus-lib).
    """
    c = BusConnector("http://localhost:1", "test-agent")
    welcome = {
        "agent_id": "test-agent",
        "agent_type": "test",
        "version": "0.1.0",
        "skill_count": 3,
        "role": "test fixture",
        "mission": "exercise the welcome path",
    }
    with pytest.raises(RuntimeError):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
            welcome=welcome,
        )
    assert c._registration_payload["welcome"] == welcome


@pytest.mark.asyncio
async def test_connect_and_register_carries_all_three_extension_fields():
    """The forward-shape: launch_spec + launch_info + welcome all
    coexist in one register handshake. All three are independent
    additive extensions; they don't interact.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    spec = {"executable": "/x", "args": ["-m", "x"], "cwd": "/", "config": None}
    info = {"started_at": 0.0, "commit_sha": None, "branch": None, "dirty": None}
    welcome = {"agent_id": "test-agent", "role": "r"}
    with pytest.raises(RuntimeError):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
            launch_spec=spec, launch_info=info, welcome=welcome,
        )
    payload = c._registration_payload
    assert payload["launch_spec"] == spec
    assert payload["launch_info"] == info
    assert payload["welcome"] == welcome


# ---------------------------------------------------------------------------
# Strict JSON encoding contract (Copilot PR #25 R6 #2, #3): serialization
# failures must honor each method's documented exception surface, not
# leak the underlying ValueError/TypeError.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_connect_and_register_raises_runtime_error_on_nan_payload():
    """``connect_and_register`` docstring promises ``RuntimeError`` on
    registration failure. A payload containing NaN (rejected by
    ``allow_nan=False``) must surface as RuntimeError, not the raw
    ``ValueError`` ``json.dumps`` raises.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    bad_welcome = {"agent_id": "t", "score": float("nan")}
    with pytest.raises(RuntimeError, match="not JSON-encodable"):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
            welcome=bad_welcome,
        )


@pytest.mark.asyncio
async def test_connect_and_register_raises_runtime_error_on_non_serializable_payload():
    """Non-JSON-serializable values (e.g. ``object()``, ``set``,
    functions) trigger ``TypeError`` inside ``json.dumps``. Same
    contract — surface as RuntimeError.
    """
    c = BusConnector("http://localhost:1", "test-agent")
    bad_welcome = {"agent_id": "t", "broken": object()}
    with pytest.raises(RuntimeError, match="not JSON-encodable"):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
            welcome=bad_welcome,
        )


@pytest.mark.asyncio
async def test_connect_and_register_raises_runtime_error_on_overflow_error(monkeypatch):
    """Copilot PR #25 R7: ``json.dumps`` raises a wide range of exceptions
    (``OverflowError``, ``RecursionError``, custom-encoder errors), not just
    ``(TypeError, ValueError)``. The pre-flight serialization guard must
    wrap ALL of them as ``RuntimeError`` to honor the documented exception
    contract.

    Verified by monkeypatching the connector's bound ``json.dumps`` to
    raise ``OverflowError`` — independent of any payload shape.
    """
    import khonliang_bus.connector as connector_mod

    monkeypatch.setattr(
        connector_mod.json,
        "dumps",
        lambda *a, **kw: (_ for _ in ()).throw(OverflowError("synthetic")),
    )

    c = BusConnector("http://localhost:1", "test-agent")
    with pytest.raises(RuntimeError, match="not JSON-encodable"):
        await c.connect_and_register(
            agent_type="test", version="0.1.0", pid=1, skills=[],
        )


@pytest.mark.asyncio
async def test_send_drops_message_on_overflow_error(caplog, monkeypatch):
    """The matching broad-catch test for ``send()``: ``OverflowError``
    (and other non-(TypeError,ValueError) exceptions) must be caught
    and logged-as-dropped, never propagate to the caller.
    """
    import logging
    from unittest.mock import AsyncMock, MagicMock
    from websockets.protocol import State

    import khonliang_bus.connector as connector_mod

    monkeypatch.setattr(
        connector_mod.json,
        "dumps",
        lambda *a, **kw: (_ for _ in ()).throw(OverflowError("synthetic")),
    )

    c = BusConnector("http://localhost:1", "test-agent")
    fake_ws = MagicMock()
    fake_ws.send = AsyncMock()
    fake_ws.state = State.OPEN
    c._ws = fake_ws

    with caplog.at_level(logging.WARNING):
        await c.send({"type": "publish"})  # must not raise

    fake_ws.send.assert_not_awaited()
    assert any(
        "not JSON-encodable" in r.message and "publish" in r.message
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_send_drops_unserializable_message_without_raising(caplog):
    """``send()`` docstring contract: warns-and-drops on problems out of
    the caller's control. A NaN/Inf or non-serializable value falls into
    that category — log warning + drop, don't propagate ValueError.
    """
    import logging
    from unittest.mock import AsyncMock, MagicMock
    from websockets.protocol import State

    c = BusConnector("http://localhost:1", "test-agent")
    # Stub _ws so _is_open() returns True without a real socket.
    fake_ws = MagicMock()
    fake_ws.send = AsyncMock()
    fake_ws.state = State.OPEN  # _is_open does ``ws.state == State.OPEN``
    c._ws = fake_ws

    with caplog.at_level(logging.WARNING):
        # NaN trips allow_nan=False. The whole call must not raise.
        await c.send({"type": "response", "value": float("nan")})

    # Nothing went on the wire.
    fake_ws.send.assert_not_awaited()
    # Warning logged with type info.
    assert any(
        "not JSON-encodable" in r.message and "response" in r.message
        for r in caplog.records
    )


def test_is_open_v14_state():
    """_is_open uses .state for websockets v14+ (no .open attribute)."""
    from unittest.mock import MagicMock
    from websockets.protocol import State

    c = BusConnector("http://localhost:8787", "test")
    mock_ws = MagicMock()
    mock_ws.state = State.OPEN
    del mock_ws.open  # v14+ doesn't have .open
    c._ws = mock_ws
    assert c._is_open() is True

    mock_ws.state = State.CLOSED
    assert c._is_open() is False


def test_is_open_legacy_fallback():
    """_is_open falls back to .open for legacy websockets."""
    from unittest.mock import MagicMock

    c = BusConnector("http://localhost:8787", "test")
    mock_ws = MagicMock(spec=[])  # empty spec — no .state
    mock_ws.open = True
    c._ws = mock_ws
    assert c._is_open() is True


def test_is_open_none():
    c = BusConnector("http://localhost:8787", "test")
    assert c._is_open() is False


@pytest.mark.asyncio
async def test_send_warns_when_not_connected():
    """send() logs a warning and drops (does not raise) when no WebSocket is active."""
    c = BusConnector("http://localhost:8787", "test")
    # _ws is None — should log warning but NOT raise
    await c.send({"type": "heartbeat"})


@asynccontextmanager
async def running_connector(on_request=None, *, models=None, register_ack=None, **options):
    peers = asyncio.Queue()

    async def register_peer(ws):
        payload = json.loads(await ws.recv())
        assert payload["type"] == "register"
        ack = register_ack() if register_ack is not None else {"type": "registered"}
        await ws.send(json.dumps(ack))
        peers.put_nowait((ws, payload))
        await ws.wait_closed()

    async with websockets.serve(register_peer, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        connector = BusConnector(
            f"http://127.0.0.1:{port}", "test-agent", on_request, **options
        )
        async with asyncio.timeout(5):
            response = await connector.connect_and_register("test", "0.1.0", 1, [], models=models)
        run = asyncio.create_task(connector.run())
        try:
            async with asyncio.timeout(5):
                yield connector, run, peers, response
        finally:
            if not run.done():
                async with asyncio.timeout(5):
                    await connector.disconnect()
                    await run


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [None, {}, {"reviewer": "32B"}])
async def test_registration_models_and_learnings_ack(models):
    """fr_khonliang-bus-lib_de7bc465: only opted-in roles request learnings."""
    ack = {"type": "registered", "id": "test-agent"}
    if models:
        ack["learnings"] = {
            "reviewer": {
                "model": "32B",
                "rules": [{"learning": "Check edge cases", "confidence": 0.8, "sample_count": 2}],
            }
        }
    received = []

    async with running_connector(
        models=models, register_ack=lambda: ack, on_registered=received.append
    ) as (_, _, peers, response):
        peer, payload = await peers.get()
        await peer.send('{"type": "ping"}')
        assert json.loads(await peer.recv()) == {"type": "pong"}
        if models:
            assert payload["models"] == models
        else:
            assert "models" not in payload
        assert response == ack
        assert received == [ack]


@pytest.mark.asyncio
async def test_registered_callback_failure_does_not_break_registration_or_reconnect(caplog):
    models = {"reviewer": "32B"}
    initial_ack = {
        "type": "registered",
        "id": "test-agent",
        "learnings": {
            "reviewer": {
                "model": "32B",
                "rules": [{"learning": "Check edge cases", "confidence": 0.8, "sample_count": 2}],
            }
        },
    }
    reconnect_ack = {"type": "registered", "id": "test-agent"}
    acks = iter((initial_ack, reconnect_ack))
    received = []

    def on_registered(response):
        received.append(response)
        raise RuntimeError("registered callback crashed")

    async with running_connector(
        models=models,
        register_ack=lambda: next(acks),
        on_registered=on_registered,
        reconnect_delay=0,
    ) as (connector, _, peers, response):
        peer, _ = await peers.get()
        await peer.send('{"type": "ping"}')
        assert json.loads(await peer.recv()) == {"type": "pong"}
        assert response == initial_ack
        assert received == [initial_ack]

        await peer.close(code=1011)
        new_peer, payload = await peers.get()
        assert payload["models"] == models
        await new_peer.send('{"type": "ping"}')
        assert json.loads(await new_peer.recv()) == {"type": "pong"}
        assert connector.registered
        assert received == [initial_ack, reconnect_ack]
        assert sum(
            record.exc_info is not None
            and str(record.exc_info[1]) == "registered callback crashed"
            for record in caplog.records
        ) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("raises", [False, True])
async def test_learning_update_callback_keeps_connection_usable(raises, caplog):
    update = {
        "type": "learning_update",
        "role": "reviewer",
        "model": "32B",
        "learning": "Check edge cases",
        "confidence": 0.8,
    }
    received = []

    def on_learning_update(msg):
        received.append(msg)
        if raises:
            raise RuntimeError("learning update callback crashed")

    async with running_connector(on_learning_update=on_learning_update) as (_, _, peers, _):
        peer, _ = await peers.get()
        await peer.send(json.dumps(update))
        await peer.send('{"type": "ping"}')
        assert json.loads(await peer.recv()) == {"type": "pong"}
        assert received == [update]
        if raises:
            assert any(
                record.exc_info and str(record.exc_info[1]) == "learning update callback crashed"
                for record in caplog.records
            )


async def send_request(peer, correlation_id):
    await peer.send(json.dumps({
        "type": "request",
        "correlation_id": correlation_id,
        "operation": "test",
        "args": {},
    }))


@pytest.mark.asyncio
async def test_fast_request_finishes_before_slow_request():
    slow_started = asyncio.Event()
    release_slow = asyncio.Event()

    async def on_request(msg):
        if msg["correlation_id"] == "slow":
            slow_started.set()
            await release_slow.wait()
            return {"answer": 42}
        return {"error": "not found"}  # Still a legitimate response payload.

    async with running_connector(on_request) as (_, _, peers, _):
        peer, _ = await peers.get()
        await send_request(peer, "slow")
        await slow_started.wait()
        await send_request(peer, "fast")
        assert json.loads(await peer.recv()) == {
            "type": "response",
            "correlation_id": "fast",
            "result": {"error": "not found"},
        }
        release_slow.set()
        assert json.loads(await peer.recv()) == {
            "type": "response",
            "correlation_id": "slow",
            "result": {"answer": 42},
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["disconnect", "cancel_run", "connection_loss"])
async def test_ping_bypasses_full_request_limit_and_stopping_cancels_requests(stop):
    slow_started = asyncio.Event()
    slow_stopped = asyncio.Event()
    queued_started = asyncio.Event()

    async def on_request(msg):
        request_id = msg["correlation_id"]
        if request_id == "slow":
            slow_started.set()
            try:
                await asyncio.Future()
            finally:
                await asyncio.sleep(0)  # Cleanup must be awaited after cancellation.
                slow_stopped.set()
        if request_id == "queued":
            queued_started.set()
        return {"id": request_id}

    async with running_connector(
        on_request, max_concurrent_requests=1, reconnect_delay=0
    ) as (connector, run, peers, _):
        peer, _ = await peers.get()
        await send_request(peer, "slow")
        await slow_started.wait()
        await send_request(peer, "queued")
        await peer.send('{"type": "ping"}')
        assert json.loads(await peer.recv()) == {"type": "pong"}
        assert not queued_started.is_set()

        if stop == "connection_loss":
            await peer.close(code=1011)
            new_peer, _ = await peers.get()
            assert slow_stopped.is_set()
            await send_request(new_peer, "new")
            assert json.loads(await new_peer.recv()) == {
                "type": "response",
                "correlation_id": "new",
                "result": {"id": "new"},
            }
        elif stop == "cancel_run":
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run
        else:
            await connector.disconnect()
        assert slow_stopped.is_set()
        assert not queued_started.is_set()


@pytest.mark.asyncio
async def test_handler_exception_is_logged_and_sends_correlated_error(caplog):
    async def on_request(msg):
        raise RuntimeError("handler crashed")

    async with running_connector(on_request) as (_, _, peers, _):
        peer, _ = await peers.get()
        await send_request(peer, "xyz")
        assert json.loads(await peer.recv()) == {
            "type": "error",
            "correlation_id": "xyz",
            "error": "handler crashed",
            "retryable": True,
        }
        assert any(
            record.exc_info and isinstance(record.exc_info[1], RuntimeError)
            for record in caplog.records
        )
