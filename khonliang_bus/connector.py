"""WebSocket connector for bus agents.

Handles the persistent WebSocket connection between an agent and the
bus. Multiplexes registration, heartbeat, request handling, publish,
and gap reporting over a single connection.

This replaces the HTTP callback model from v0.1. Agents are pure
WebSocket clients — no port binding, no FastAPI, no uvicorn.

Used internally by BaseAgent. Agent authors don't interact with
this module directly.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Callable

import websockets

from khonliang_bus.context import _request_scope
from khonliang_bus.discovery import ws_connect, ws_url
from khonliang_bus.edge import EdgeAuthError, EdgeConfig, _edge_config

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENT_REQUESTS = 8


class BusConnector:
    """Persistent WebSocket connection to the bus.

    Handles the multiplexed protocol:

    Agent → Bus:
      register, heartbeat, response, error, publish, gap, save_learning, deregister

    Bus → Agent:
      registered, request, ping, pong, learning_update

    ``max_concurrent_requests`` limits simultaneous handlers. Requests
    waiting for a slot do not block the receive loop or protocol pings.
    ``on_request`` runs in the request context of its WebSocket frame.
    ``on_registered`` and ``on_learning_update`` are synchronous callbacks
    invoked inline with the corresponding bus messages.
    """

    def __init__(
        self,
        bus_url: str,
        agent_id: str,
        on_request: Callable[[dict], Any] | None = None,
        heartbeat_interval: float = 30.0,
        reconnect_delay: float = 2.0,
        max_reconnect_delay: float = 60.0,
        *,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
        on_registered: Callable[[dict], Any] | None = None,
        on_learning_update: Callable[[dict], Any] | None = None,
        edge: EdgeConfig | None = None,
    ):
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be at least 1")
        self.bus_url = bus_url.rstrip("/")
        self._edge = _edge_config(edge)
        self.agent_id = agent_id
        self._on_request = on_request
        self._on_registered = on_registered
        self._on_learning_update = on_learning_update
        self._request_slots = asyncio.Semaphore(max_concurrent_requests)
        self._request_tasks: set[asyncio.Task[None]] = set()
        self._heartbeat_interval = heartbeat_interval
        self._reconnect_delay = reconnect_delay
        self._max_reconnect_delay = max_reconnect_delay
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._heartbeat_task: asyncio.Task | None = None
        self._registered = False
        self._registration_payload: dict | None = None
        self._running = False

    def _is_open(self) -> bool:
        """Check if the WebSocket is connected and open.

        websockets v14+ uses ``.state`` instead of ``.open``.
        """
        if self._ws is None:
            return False
        # websockets v14+: ClientConnection has .state (State enum)
        if hasattr(self._ws, "state"):
            from websockets.protocol import State
            return self._ws.state == State.OPEN
        # websockets legacy: WebSocketClientProtocol has .open
        return getattr(self._ws, "open", False)

    @property
    def connected(self) -> bool:
        return self._is_open()

    @property
    def registered(self) -> bool:
        return self._registered

    async def connect_and_register(
        self,
        agent_type: str,
        version: str,
        pid: int,
        skills: list[dict],
        collaborations: list[dict] | None = None,
        launch_spec: dict | None = None,
        launch_info: dict | None = None,
        welcome: dict | None = None,
        models: dict[str, str] | None = None,
    ) -> dict:
        """Connect to the bus and return the registration acknowledgment.

        ``launch_spec`` declares how to re-spawn an agent of this id
        (``executable``, ``args``, ``cwd``, ``config`` — ``args`` is the
        trailing argument list, NOT prefixed with the interpreter; a
        consumer respawns via ``[executable] + args``). ``launch_info``
        describes the process currently serving this id (``started_at``
        as wall-clock epoch + best-effort git fields; ``pid`` lives at
        the top of this payload, not in ``launch_info``). ``welcome``
        is the same dict shape ``handle_welcome`` returns — bus persists
        it in a survives-deregister catalog so cold-start LLMs can
        consult it via ``GET /v1/agents/<id>/welcome`` (or the
        ``bus_welcome`` super-skill) even after the agent process
        exits. See ``fr_khonliang-bus_f96722dd``.
        Older buses ignore unknown fields; older agents that don't pass
        these keep the prior register-payload shape working. See
        :mod:`khonliang_bus.launch` and ``fr_khonliang-bus-lib_2cfc0de6``
        / ``fr_khonliang-bus-lib_cccaa6a9``.

        A non-empty ``models`` map requests learnings scoped to those roles
        and models (``fr_khonliang-bus-lib_de7bc465``).

        Raises RuntimeError if the bus is unreachable or registration fails.
        """
        self._registration_payload = {
            "type": "register",
            "id": self.agent_id,
            "agent_type": agent_type,
            "version": version,
            "pid": pid,
            "skills": skills,
            "collaborations": collaborations or [],
        }
        if launch_spec is not None:
            self._registration_payload["launch_spec"] = launch_spec
        if launch_info is not None:
            self._registration_payload["launch_info"] = launch_info
        if welcome is not None:
            self._registration_payload["welcome"] = welcome
        if models:
            self._registration_payload["models"] = models

        # Validate serializability BEFORE opening the websocket — a bad
        # payload (NaN/Inf or non-serializable values) should fail fast
        # without holding a socket. ``allow_nan=False`` makes ``json.dumps``
        # reject NaN/Inf (which default lenient mode emits as the non-RFC
        # tokens the bus would later fail to parse). Wrapped so the
        # serialization failure surfaces as ``RuntimeError``, matching the
        # method's documented contract (closes Copilot PR #25 R5 #3 / R6 #2).
        try:
            encoded = json.dumps(self._registration_payload, allow_nan=False)
        except Exception as e:
            # Broad catch (excluding ``BaseException`` so ``CancelledError``
            # still propagates per the agent.py rationale) — ``json.dumps``
            # raises a mix of TypeError / ValueError / OverflowError /
            # RecursionError / custom-encoder errors depending on the
            # offending value. The method's docstring promises any
            # registration failure surfaces as ``RuntimeError``; wrap
            # everything to honor that. Closes Copilot PR #25 R7 #1.
            raise RuntimeError(
                f"Agent {self.agent_id} registration payload is not "
                f"JSON-encodable (likely NaN/Inf or a custom object): {e}"
            ) from e

        ws_url = self._ws_url("/v1/agent")
        try:
            self._ws = await ws_connect(self.bus_url, "/v1/agent", edge=self._edge)
        except EdgeAuthError:
            raise
        except Exception as e:
            raise RuntimeError(
                f"Agent {self.agent_id} failed to connect to bus at "
                f"{ws_url}: {e}. The bus must be running before agents can start."
            ) from e

        await self._ws.send(encoded)
        resp = json.loads(await self._ws.recv())
        if resp.get("type") != "registered":
            await self._ws.close()
            raise RuntimeError(
                f"Agent {self.agent_id} registration rejected by bus"
            )

        self._registered = True
        logger.info("Agent %s registered with bus via WebSocket", self.agent_id)
        self._notify_registered(resp)
        return resp

    def _notify_registered(self, response: dict) -> None:
        if self._on_registered is not None:
            try:
                self._on_registered(response)
            except Exception:
                logger.exception("Agent %s on_registered callback failed", self.agent_id)

    async def run(self) -> None:
        """Main loop: receive messages from bus, dispatch requests.

        Runs until the connection is closed or :meth:`disconnect` is called.
        Auto-reconnects on connection loss with exponential backoff.
        """
        self._running = True
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        try:
            await self._receive_loop()
        finally:
            if self._running:
                await self.disconnect()

    async def _receive_loop(self) -> None:
        initial_delay = self._reconnect_delay
        delay = initial_delay

        while self._running:
            # If a previous reconnect failed, _ws is None; skip straight to reconnect.
            if self._ws is not None:
                try:
                    async for raw in self._ws:
                        if not self._running:
                            return
                        msg = json.loads(raw)
                        await self._handle_bus_message(msg)
                        delay = initial_delay  # reset on successful message

                except websockets.ConnectionClosed:
                    pass

                except Exception as e:
                    if not self._running:
                        break
                    logger.error("Agent %s unexpected error: %s", self.agent_id, e)
                    await asyncio.sleep(delay)
                    continue

                # Requests belong to this connection. Finish cancellation
                # before reconnecting so old handlers can't send to a new bus session.
                self._registered = False
                await self._cancel_requests()
                if not self._running:
                    break

            logger.warning(
                "Agent %s reconnecting to bus in %.1fs",
                self.agent_id, delay,
            )
            self._ws = None  # Clear before sleeping so heartbeat won't use the closed socket
            await asyncio.sleep(delay)
            if not self._running:
                break
            delay = min(delay * 2, self._max_reconnect_delay)

            # Reconnect and re-register using a local variable so _ws is only
            # replaced after a fully successful handshake.
            new_ws = None
            resp = None
            try:
                new_ws = await ws_connect(self.bus_url, "/v1/agent", edge=self._edge)
                if self._registration_payload:
                    # ``allow_nan=False`` — same strict-encoding rationale as
                    # the initial register call. On the reconnect path we
                    # log + propagate via the surrounding
                    # ``except Exception`` rather than via ``RuntimeError``,
                    # since ``run()`` already absorbs reconnect failures
                    # and retries with backoff. Closes Copilot PR #25 R5 #3 / R6 #2.
                    try:
                        encoded = json.dumps(
                            self._registration_payload, allow_nan=False,
                        )
                    except Exception as e:
                        # Same broad-catch rationale as the initial register
                        # site — ``json.dumps`` failures span several
                        # exception classes. Closes Copilot PR #25 R7 #1.
                        logger.error(
                            "Agent %s: registration payload not "
                            "JSON-encodable on reconnect (%s); will "
                            "retry after backoff",
                            self.agent_id, e,
                        )
                        raise
                    await new_ws.send(encoded)
                    resp = json.loads(await new_ws.recv())
                    if resp.get("type") != "registered":
                        raise RuntimeError(
                            f"Agent {self.agent_id} re-registration rejected by bus"
                        )
                if not self._running:
                    break
                self._registered = True
                delay = initial_delay  # reset after successful reconnect
                logger.info("Agent %s reconnected and re-registered", self.agent_id)
                self._ws = new_ws  # Only assign after full successful handshake
                if resp is not None:
                    self._notify_registered(resp)
            except Exception as e:
                logger.warning("Reconnect failed: %s", e)
            finally:
                if new_ws is not None and new_ws is not self._ws:
                    await new_ws.close()

    async def _handle_bus_message(self, msg: dict) -> None:
        """Queue requests and handle control messages inline."""
        msg_type = msg.get("type", "")

        if msg_type == "request" and self._on_request:
            task = asyncio.create_task(self._handle_request(msg, self._on_request))
            self._request_tasks.add(task)
            task.add_done_callback(self._request_done)
        elif msg_type == "ping":
            await self.send({"type": "pong"})
        elif msg_type == "learning_update" and self._on_learning_update is not None:
            try:
                self._on_learning_update(msg)
            except Exception:
                logger.exception("Agent %s on_learning_update callback failed", self.agent_id)

    async def _handle_request(self, msg: dict, on_request: Callable[[dict], Any]) -> None:
        correlation_id = msg.get("correlation_id", "")
        async with self._request_slots:
            try:
                # Returned dicts (even those with an "error" key) are payloads.
                with _request_scope(msg, from_websocket=True):
                    result = await on_request(msg)
                await self.send({
                    "type": "response",
                    "correlation_id": correlation_id,
                    "result": result,
                })
            except Exception as e:
                logger.exception("Agent %s request %s failed", self.agent_id, correlation_id)
                await self.send({
                    "type": "error",
                    "correlation_id": correlation_id,
                    "error": str(e),
                    "retryable": True,
                })

    def _request_done(self, task: asyncio.Task[None]) -> None:
        self._request_tasks.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("Agent %s failed to send request error", self.agent_id, exc_info=error)

    async def _cancel_requests(self) -> None:
        current = asyncio.current_task()
        tasks = [task for task in self._request_tasks if task is not current]
        for task in tasks:
            if not task.cancelling():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def send(self, msg: dict) -> None:
        """Send a message to the bus.

        Two warn-and-drop conditions; neither raises:

        - WebSocket is not open (the original behavior).
        - ``msg`` contains values that ``json.dumps(..., allow_nan=False)``
          can't encode — NaN / Infinity, ``object()``, ``set``, custom
          objects without an encoder, or anything that triggers
          ``OverflowError`` / ``RecursionError`` / a custom-encoder error.
          Strict encoding here prevents non-RFC JSON from poisoning the
          bus's parser; a dropped message is preferable to a wire-level
          protocol error.

        Callers that need delivery guarantees should check
        :attr:`connected` themselves (or use the higher-level
        :meth:`~khonliang_bus.agent.BaseAgent.publish` which raises on
        disconnect). There is currently no surface that raises on
        serialization failure — the log line is the only signal that an
        outbound message was dropped for that reason.
        """
        if self._ws and self._is_open():
            # ``allow_nan=False`` — strict-encoding for all outbound wire
            # messages (responses, publishes, gaps, feedback). Catches
            # NaN/Inf bugs in skill responses at send rather than poisoning
            # the bus's JSON parser. Serialization failures (NaN/Inf, custom
            # objects) are logged + dropped — matching the docstring's
            # "warns-and-drops" contract for problems out of the caller's
            # control. Closes Copilot PR #25 R5 #3 / R6 #3.
            try:
                encoded = json.dumps(msg, allow_nan=False)
            except Exception as e:
                # Same broad-catch rationale as the register sites. ``send()``
                # is the warn-and-drop path; any unsendable payload is logged
                # with the offending type and discarded. Closes Copilot PR
                # #25 R7 #1.
                logger.warning(
                    "Agent %s: outbound message dropped (not "
                    "JSON-encodable, %s): type=%s",
                    self.agent_id, e, msg.get("type"),
                )
                return
            await self._ws.send(encoded)
        else:
            logger.warning(
                "Agent %s: message dropped (not connected): type=%s",
                self.agent_id, msg.get("type"),
            )

    async def publish(self, topic: str, payload: Any) -> None:
        """Publish an event through the bus."""
        await self.send({
            "type": "publish",
            "topic": topic,
            "payload": payload,
        })

    async def report_gap(self, operation: str, reason: str, context: dict | None = None) -> None:
        """Report a capability gap to the bus."""
        await self.send({
            "type": "gap",
            "operation": operation,
            "reason": reason,
            "context": context or {},
        })

    async def disconnect(self) -> None:
        """Cancel requests, deregister, and close."""
        self._running = False
        await self._cancel_requests()
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        if self._ws and self._is_open():
            try:
                await self.send({"type": "deregister"})
                await self._ws.close()
            except Exception:
                pass
        self._registered = False
        logger.info("Agent %s disconnected from bus", self.agent_id)

    async def _heartbeat_loop(self) -> None:
        while self._running:
            try:
                await asyncio.sleep(self._heartbeat_interval)
                if self._ws and self._is_open():
                    await self.send({"type": "heartbeat"})
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.warning("Heartbeat send failed: %s", e)

    def _ws_url(self, path: str) -> str:
        """Convert the bus address to a ws(s) URL (for messages/logging)."""
        return ws_url(self.bus_url, path)
