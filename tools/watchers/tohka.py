"""The Tohka-sama channel: the backend's agent WebSocket (``/ws/agent``).

One long-lived connection (``auto_thinking=1``, without ``one_shot``): the backend turns the
avatar's thinking pose on the moment it hands over an event, and every event the connection
consumes lands in the adapter's own queue, so nothing is lost between two events. The reader
reconnects by itself; while it is down the backend keeps its queue, which is delivered on
reconnect.

Speaking goes back over the same socket (``speak_chunk``: one line, synthesized and played in
order by the backend). A gesture and the gaze that goes with a desktop-pet touch are MCP tools,
called best effort: they change nothing about the answer when the MCP endpoint refuses.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import urllib.error
import urllib.request
from typing import Any

BACKOFF_S = (1, 2, 5, 10, 30)
AUTH_RETRY_S = 60.0
READ_TIMEOUT_S = 30.0
MCP_TIMEOUT_S = 3.0
MCP_RETRY_AFTER_S = 300.0


def build_ws_url(server_url: str) -> str:
    """``/ws/agent`` of *server_url*, with the thinking pose switched on per consumed event."""
    base = str(server_url or "").strip().rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[8:]
    elif base.startswith("http://"):
        base = "ws://" + base[7:]
    return f"{base}/ws/agent?auto_thinking=1"


def server_url_from_mcp(mcp_url: str) -> str:
    """The backend's origin: its MCP URL without ``/mcp``."""
    return re.sub(r"/mcp/?$", "", str(mcp_url or "").strip())


class PetLadder:
    """How many touches came since the last voice turn, so the same touch escalates instead of
    repeating one reaction (soft, teasing, mock sigh, then deadpan and short). In memory only:
    a restarted daemon starts the ladder over."""

    WINDOW_S = 120.0
    _STEPS = (
        # expr, end_expr, style, tone, gestures
        ("にこ", "にこ", "Happy", "soft", ("tilt_head", "lean_in", "nod")),
        ("ω", "にこ", "Happy", "playful", ("bounce", "tilt_head", "lean_in")),
        ("閉じ目", "にこ", "Neutral", "patient", ("shake_head", "tilt_head", "nod")),
        ("蔑む", "通常", "Neutral", "deadpan", ("lean_in", "shake_head", "tilt_head")),
    )

    def __init__(self, clock: Any = time.monotonic) -> None:
        self._clock = clock
        self.since_voice = 0
        self.taps = 0
        self.last_pet_at = 0.0
        self.last_gesture = ""

    def voice(self) -> None:
        self.since_voice = 0
        self.taps = 0

    def cue(self, action: str, zone: str = "body") -> dict[str, Any]:
        now = self._clock()
        if now - self.last_pet_at > self.WINDOW_S:
            self.taps = 0
        self.last_pet_at = now
        self.since_voice += 1
        if action == "pat":
            expr, end_expr, style, tone, gestures = "照れ", "閉じ目", "Happy", "shy", ("lean_in", "tilt_head", "nod")
        elif action == "double_tap":
            expr, end_expr, style, tone, gestures = "キラキラ", "にこ", "Happy", "eager", ("bounce", "lean_in", "nod")
        else:
            self.taps += 1
            expr, end_expr, style, tone, gestures = self._STEPS[min(self.taps, len(self._STEPS)) - 1]
        gesture = next((g for g in gestures if g != self.last_gesture), gestures[0])
        self.last_gesture = gesture
        return {"action": action or "tap", "zone": zone, "expr": expr, "end_expr": end_expr, "style": style,
                "gesture": gesture, "tone": tone,
                "phrase_budget": "low" if self.since_voice >= 3 else "normal"}


class TohkaAdapter:
    """``next_event`` / ``present`` / ``close`` as ``tools.watchers`` documents them."""

    kind = "tohka"

    def __init__(self, server_url: str, token: str = "", *, connect: Any = None,
                 sleep: Any = asyncio.sleep, mcp_call: Any = None) -> None:
        if not server_url:
            raise ValueError("the tohka watcher needs the backend's server URL")
        self.server_url = str(server_url)
        self._token = str(token or "")
        self._connect = connect
        self._sleep = sleep
        self._mcp_call = mcp_call or mcp_call_tool
        self._queue: asyncio.Queue = asyncio.Queue()
        self._ws = None
        self._task: asyncio.Task | None = None
        self._closed = False
        self._ladder = PetLadder()
        self._mcp_down_until = 0.0
        self.connected = False
        self.reconnects = 0

    # ── connection ─────────────────────────────────────────────────────────────
    def _headers(self) -> dict[str, str] | None:
        return {"Authorization": f"Bearer {self._token}"} if self._token else None

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._read_loop())

    async def _connect_once(self) -> Any:
        if self._connect is not None:
            return await self._connect()
        import websockets
        return await websockets.connect(build_ws_url(self.server_url), additional_headers=self._headers(),
                                        open_timeout=10.0, ping_interval=20.0, ping_timeout=20.0,
                                        close_timeout=3.0)

    async def _read_loop(self) -> None:
        retry = 0
        while not self._closed:
            try:
                ws_context = await self._connect_once()
                async with ws_context as ws:
                    self._ws = ws
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=READ_TIMEOUT_S)
                        except TimeoutError:
                            await ws.send(json.dumps({"type": "ping"}))
                            continue
                        if not isinstance(raw, str):
                            continue
                        try:
                            message = json.loads(raw)
                        except ValueError:
                            continue
                        kind = message.get("type") if isinstance(message, dict) else None
                        if kind == "hello":
                            self.connected = True
                            retry = 0
                        elif kind == "injection":
                            item = message.get("injection")
                            if isinstance(item, dict):
                                self._queue.put_nowait(item)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                if self._closed:
                    break
                received = getattr(exc, "rcvd", None)
                code = getattr(received, "code", None) if received is not None else getattr(exc, "code", None)
                self._ws = None
                self.reconnects += 1
                if code == 4401:
                    self._queue.put_nowait({"source": "error", "content": "unauthorized_4401", "meta": {}})
                delay = AUTH_RETRY_S if code == 4401 else BACKOFF_S[min(retry, len(BACKOFF_S) - 1)]
                retry += 1
                await self._sleep(delay)
        self._ws = None
        self.connected = False

    async def close(self) -> None:
        self._closed = True
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    # ── events ─────────────────────────────────────────────────────────────────
    async def next_event(self) -> dict[str, Any]:
        """The next injection as ``{"source", "text", "priority", "meta"}``."""
        item = await self._queue.get()
        source = str(item.get("source") or "system")
        meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        if source == "user":
            self._ladder.voice()
        event: dict[str, Any] = {"source": source, "text": str(item.get("content") or ""),
                                 "priority": item.get("priority"), "meta": dict(meta)}
        if source == "pet":
            event["meta"].update(self._ladder.cue(str(meta.get("action") or "tap"),
                                                  str(meta.get("zone") or "body")))
        return event

    # ── speaking ────────────────────────────────────────────────────────────────
    async def _send(self, payload: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            await ws.send(json.dumps(payload, ensure_ascii=False))  # str -> one text frame
        except Exception:
            return False
        return True

    async def hold(self, active: bool) -> bool:
        return await self._send({"type": "action", "action": "thinking", "active": bool(active)})

    async def _mcp(self, name: str, arguments: dict[str, Any]) -> None:
        """A best-effort MCP tool. After a failure the adapter stops asking for five minutes, so an
        unreachable MCP endpoint costs one short timeout instead of three per event."""
        if time.monotonic() < self._mcp_down_until:
            return
        ok = await asyncio.to_thread(self._mcp_call, self.server_url, self._token, name, arguments)
        if not ok:
            self._mcp_down_until = time.monotonic() + MCP_RETRY_AFTER_S

    async def present(self, reply: dict[str, Any], *, pet: bool = False) -> bool:
        """Show one reflex-layer answer. True when the line was handed to the backend."""
        await self.hold(False)  # the backend raised the thinking pose when it handed the event over
        if pet:
            await self._mcp("tohka_set_gaze", {"target": "screen"})
        if reply.get("gesture"):
            await self._mcp("tohka_trigger_gesture", {"name": reply["gesture"]})
        spoken = await self._send({"type": "action", "action": "speak_chunk", "text": reply.get("ja") or "",
                                   "text_zh": reply.get("zh") or "", "expr": reply.get("expr") or "通常",
                                   "end_expr": reply.get("end_expr") or "", "style": reply.get("style") or "Neutral"})
        if pet:
            await self._mcp("tohka_set_gaze", {"target": "camera"})
        return spoken


def _parse_answer(raw: str) -> Any:
    """A JSON body, or the JSON carried in the server-sent events a streamable MCP server sends."""
    try:
        return json.loads(raw)
    except ValueError:
        for line in raw.splitlines():
            if line.startswith("data:"):
                try:
                    return json.loads(line[5:].strip())
                except ValueError:
                    continue
    raise ValueError("no JSON in the MCP answer")


def _post(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> tuple[Any, dict[str, str]]:
    """POST JSON to the backend; ``(answer, lower-cased response headers)``. No proxy environment:
    the backend is on the local network."""
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        raw = response.read(200_000).decode("utf-8", "replace")
        meta = {str(k).lower(): str(v) for k, v in (response.headers.items() if hasattr(response.headers, "items") else [])}
    return _parse_answer(raw), meta


def _succeeded(answer: Any) -> bool:
    result = answer.get("result") if isinstance(answer, dict) else None
    return isinstance(result, dict) and not result.get("isError")


def mcp_call_tool(server_url: str, token: str, name: str, arguments: dict[str, Any],
                  timeout: float = MCP_TIMEOUT_S) -> bool:
    """Call one MCP tool on the backend: False on any refusal or failure, never an exception, and
    its failure names neither the credential nor the answer body.

    Tried without a session first. A stateful server answers 400 to that; the call is then made
    once more on a session opened for it (``initialize`` -> ``Mcp-Session-Id``).
    """
    url = str(server_url).rstrip("/") + "/mcp"
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               **({"Authorization": f"Bearer {token}"} if token else {})}
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    failed = (urllib.error.URLError, OSError, ValueError, AttributeError)
    try:
        answer, _ = _post(url, call, headers, timeout)
        return _succeeded(answer)
    except urllib.error.HTTPError as exc:
        if exc.code != 400:
            return False
    except failed:
        return False
    try:
        _, meta = _post(url, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "hermes-watcher", "version": "1"}}}, headers, timeout)
    except failed:
        return False
    session = meta.get("mcp-session-id", "")
    if not session:
        return False
    headers["Mcp-Session-Id"] = session
    try:
        _post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, headers, timeout)
    except failed:
        pass  # acknowledged with an empty body, which is not JSON
    try:
        answer, _ = _post(url, call, headers, timeout)
    except failed:
        return False
    return _succeeded(answer)


Adapter = TohkaAdapter
