"""In-process fakes for the watcher tests: the Tohka agent WebSocket and a chat-completions endpoint.

Neither is the real service. Both run on loopback so the adapter, the daemon subprocess and the
reflex call are exercised over real sockets.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def stub_gateway_intent_probe(monkeypatch) -> None:
    """Silence the test suite's "would this spawn a gateway?" probe for a test that starts a
    plain child process. The probe names CLI launchers by reading the payload manifest of the
    checkout's parent directory; on a host where that directory is the live hermes home, the
    home-I/O guard refuses that read before the probe can answer (and these children, a
    stand-in daemon loop, are never a gateway)."""
    import gateway.status

    monkeypatch.setattr(gateway.status, "cli_launcher_names", lambda: frozenset())


class FakeTohkaBackend:
    """``/ws/agent`` as the backend serves it to a watcher: ``hello`` on connect, then whatever
    the test injects, and every action a client sends back is recorded in ``received``.

    Runs its event loop either in the test's own loop (``start``) or in a thread of its own
    (``start_thread``), so a subprocess daemon can be driven from a synchronous test.
    """

    POLL_S = 0.05

    def __init__(self, *, token: str = "") -> None:
        self.token = token
        self.injections: asyncio.Queue = asyncio.Queue()
        self.received: list[dict[str, Any]] = []
        self.connections = 0
        self.refusals = 0
        self.port = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._ready = threading.Event()
        self._stopping: asyncio.Event = asyncio.Event()
        self._server = None
        self._thread: threading.Thread | None = None

    async def _handler(self, websocket: Any) -> None:
        supplied = websocket.request.headers.get("Authorization", "")
        if self.token and supplied != f"Bearer {self.token}":
            self.refusals += 1
            await websocket.close(code=4401, reason="Unauthorized")
            return
        self.connections += 1
        await websocket.send(json.dumps({"type": "hello", "ok": True, "protocol": "tohka-agent-ws-v1"}))
        try:
            while True:
                try:
                    item = self.injections.get_nowait()
                except asyncio.QueueEmpty:
                    item = None
                if item is not None:
                    await websocket.send(json.dumps({"type": "injection", "injection": item, "queue_size": 0}))
                try:
                    raw = await asyncio.wait_for(websocket.recv(), timeout=self.POLL_S)
                except TimeoutError:
                    continue
                message = json.loads(raw)
                if message.get("type") != "ping":
                    self.received.append(message)
        except Exception:
            pass

    async def _serve(self) -> None:
        from websockets.asyncio.server import serve
        async with serve(self._handler, "127.0.0.1", 0) as server:
            self.port = next(iter(server.sockets)).getsockname()[1]
            self._ready.set()
            await self._stopping.wait()

    async def start(self) -> FakeTohkaBackend:
        self._loop = asyncio.get_running_loop()
        self._server = asyncio.get_running_loop().create_task(self._serve())
        while not self._ready.is_set():  # a threading event: readable from either kind of loop
            await asyncio.sleep(0.01)
        return self

    def start_thread(self) -> FakeTohkaBackend:
        def run() -> None:
            self._loop = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(self._loop)
                self._loop.run_until_complete(self._serve())
            finally:
                self._loop.close()

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        assert self._ready.wait(timeout=10), "the fake backend did not start"
        return self

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def inject(self, source: str, text: str = "", **meta: Any) -> None:
        """Hand one injection to the connected watcher (consumed like a real one)."""
        item = {"id": f"inj-{len(self.received)}-{self.injections.qsize()}", "source": source,
                "content": text, "priority": {"pet": 90, "user": 100, "idle": 20}.get(source, 80), "meta": meta}
        loop = self._loop
        assert loop is not None, "the fake backend is not started"
        loop.call_soon_threadsafe(self.injections.put_nowait, item)

    def actions(self, kind: str) -> list[dict[str, Any]]:
        return [m for m in self.received if m.get("type") == "action" and m.get("action") == kind]

    async def stop(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running() and loop is not asyncio.get_running_loop():
            loop.call_soon_threadsafe(self._stopping.set)
            if self._thread is not None:
                self._thread.join(timeout=10)
            return
        self._stopping.set()
        if self._server is not None:
            await self._server


class _ChatHandler(BaseHTTPRequestHandler):
    server_version = "FakeChat/1"

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        owner = self.server.owner
        owner.requests.append({"path": self.path, "body": body, "authorization": self.headers.get("Authorization")})
        if owner.answers:
            status, answer = owner.answers.pop(0)
        else:
            answer = {"choices": [{"message": {"content": json.dumps({"act": "escalate", "intent": "wants the weather",
                                                                      "context": "calm", "cue": ""})}}]}
            status = 200
        payload = json.dumps(answer).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: Any) -> None:
        pass


class FakeChatEndpoint:
    """A chat-completions endpoint: records each request, answers with the queued responses."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.answers: list[tuple[int, dict[str, Any]]] = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _ChatHandler)
        self._server.owner = self
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
