"""The watcher daemon and the Tohka adapter (``tools/watchers/daemon.py``, ``tohka.py``)."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.tools.watcher_fakes import FakeTohkaBackend, stub_gateway_intent_probe
from tools.watchers import spool
from tools.watchers.daemon import WatcherDaemon, sync_every_from_env
from tools.watchers.tohka import PetLadder, TohkaAdapter, build_ws_url, mcp_call_tool, server_url_from_mcp

REPO_ROOT = Path(__file__).resolve().parents[2]
_SECRET = "t0p-secret-token-0000"


async def _until(predicate, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        await asyncio.sleep(0.05)


class _FakeAdapter:
    """The adapter contract, with everything the daemon does to it recorded."""

    kind = "fake"

    def __init__(self, events: list[dict]) -> None:
        self._events = asyncio.Queue()
        for event in events:
            self._events.put_nowait(event)
        self.presented: list[tuple[dict, bool]] = []
        self.holds: list[bool] = []
        self.closed = False
        self.failing = False

    async def next_event(self) -> dict:
        if self.failing:
            raise RuntimeError("socket reset")
        item = await self._events.get()
        if isinstance(item, Exception):
            raise item
        return item

    async def present(self, reply: dict, *, pet: bool = False) -> bool:
        self.presented.append((reply, pet))
        return True

    async def hold(self, active: bool) -> bool:
        self.holds.append(active)
        return True

    async def close(self) -> None:
        self.closed = True


def _wait_for(path: Path, predicate, timeout: float = 60.0):
    """Poll *predicate(path)* until it returns a truthy value; a daemon traceback fails early."""
    deadline = time.monotonic() + timeout
    tail = ""
    while time.monotonic() < deadline:
        try:
            value = predicate(path)
        except (OSError, ValueError):
            value = None
        if value:
            return value
        log = path.with_name("daemon.log")
        if log.exists():
            with open(log, "rb") as f:
                tail = f.read()[-600:].decode("utf-8", "replace")
            assert "Traceback" not in tail, f"the daemon crashed:\n{tail}"
        time.sleep(0.1)
    raise AssertionError(f"{path.name} did not satisfy the condition in {timeout:g}s; log tail:\n{tail}")


# ── adapter ────────────────────────────────────────────────────────────────────

def test_agent_socket_url():
    assert build_ws_url("https://stage.example:8443/") == "wss://stage.example:8443/ws/agent?auto_thinking=1"
    assert build_ws_url("http://127.0.0.1:8000") == "ws://127.0.0.1:8000/ws/agent?auto_thinking=1"
    assert server_url_from_mcp("http://127.0.0.1:8000/mcp") == "http://127.0.0.1:8000"
    assert server_url_from_mcp("http://127.0.0.1:8000/mcp/") == "http://127.0.0.1:8000"


def test_pet_ladder_escalates_then_resets_on_a_voice_turn():
    clock = [1000.0]
    ladder = PetLadder(clock=lambda: clock[0])
    seen = []
    for _ in range(4):
        clock[0] += 1
        seen.append(ladder.cue("tap", "head"))
    assert [c["expr"] for c in seen] == ["にこ", "ω", "閉じ目", "蔑む"]
    assert seen[0]["gesture"] != seen[1]["gesture"], "the same gesture does not repeat back to back"
    assert seen[2]["phrase_budget"] == "low", "three touches since the last voice turn: short clauses"
    assert ladder.cue("pat", "head")["expr"] == "照れ" and ladder.cue("double_tap")["expr"] == "キラキラ"
    ladder.voice()
    assert ladder.cue("tap")["expr"] == "にこ" and ladder.cue("tap")["tone"] == "playful"
    clock[0] += PetLadder.WINDOW_S + 1
    assert ladder.cue("tap")["expr"] == "にこ", "a touch long after the last one starts over"


@pytest.mark.asyncio
async def test_adapter_receives_events_and_speaks_back_over_a_real_socket():
    backend = await FakeTohkaBackend().start()
    adapter = TohkaAdapter(backend.url, token="", mcp_call=lambda *a, **k: True)
    try:
        adapter.start()
        await _until(lambda: backend.connections == 1 and adapter.connected)
        backend.inject("pet", action="tap", zone="head")
        event = await asyncio.wait_for(adapter.next_event(), 5)
        assert (event["source"], event["text"]) == ("pet", "")
        assert (event["meta"]["tone"], event["meta"]["gesture"], event["meta"]["phrase_budget"]) == ("soft", "tilt_head", "normal")
        backend.inject("idle", "[IDLE_PROMPT] 已静默 60s")
        event = await asyncio.wait_for(adapter.next_event(), 5)
        assert event["source"] == "idle" and event["priority"] == 20
        backend.inject("user", "今天天气怎么样？", llm_context="<user_turn/>")
        event = await asyncio.wait_for(adapter.next_event(), 5)
        assert (event["source"], event["text"], event["priority"]) == ("user", "今天天气怎么样？", 100)
        assert event["meta"].get("soft_interrupt") is not True and "llm_context" in event["meta"]

        assert await adapter.present({"ja": "ん？[expr:にこ]", "zh": "嗯？", "expr": "にこ", "gesture": "tilt_head",
                                      "style": "Happy", "end_expr": "にこ"}, pet=True) is True
        await _until(lambda: len(backend.actions("speak_chunk")) == 1)
        kinds = [m["action"] for m in backend.received]
        assert kinds.index("thinking") < kinds.index("speak_chunk"), "the thinking pose drops before the line"
        spoken = backend.actions("speak_chunk")[0]
        assert (spoken["text"], spoken["text_zh"], spoken["expr"], spoken["style"]) == ("ん？[expr:にこ]", "嗯？", "にこ", "Happy")
        assert await adapter.hold(True) is True
        await _until(lambda: sum(1 for m in backend.received if m.get("active") is True) == 1)
    finally:
        await adapter.close()
        await backend.stop()


@pytest.mark.asyncio
async def test_adapter_reports_a_refused_token_and_backs_off():
    delays = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    backend = await FakeTohkaBackend(token=_SECRET).start()
    adapter = TohkaAdapter(backend.url, token="wrong-token", sleep=fake_sleep)
    try:
        adapter.start()
        assert (await asyncio.wait_for(adapter.next_event(), 10))["text"] == "unauthorized_4401"
        await _until(lambda: adapter.reconnects >= 1 and delays)
        assert delays[0] == 60.0, "a refused token is not retried in a tight loop"
        assert adapter._token == "wrong-token" and _SECRET not in json.dumps(backend.received)
    finally:
        await adapter.close()
        await backend.stop()


def test_mcp_tool_call_opens_a_session_when_the_server_requires_one():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            seen.append((body["method"], self.headers.get("Mcp-Session-Id"), self.headers.get("Authorization")))
            if body["method"] == "initialize":
                self.send_response(200)
                self.send_header("Mcp-Session-Id", "sess-1")
            elif not self.headers.get("Mcp-Session-Id"):
                self.send_response(400)  # a stateful server: no session, no call
                self.end_headers()
                return
            elif body["method"] == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            else:
                self.send_response(200)
            payload = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"content": []}}).encode()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        assert mcp_call_tool(base, _SECRET, "tohka_trigger_gesture", {"name": "nod"}, timeout=5) is True
        assert [s[0] for s in seen] == ["tools/call", "initialize", "notifications/initialized", "tools/call"]
        assert seen[-1][1] == "sess-1" and all(s[2] == f"Bearer {_SECRET}" for s in seen)
    finally:
        server.shutdown()
        server.server_close()
    assert mcp_call_tool("http://127.0.0.1:9", _SECRET, "tohka_set_gaze", {"target": "screen"}, timeout=2) is False


# ── daemon loop ────────────────────────────────────────────────────────────────

def _daemon(tmp_path, events, decide, adapter=None) -> tuple[WatcherDaemon, _FakeAdapter]:
    adapter = adapter or _FakeAdapter(events)
    return WatcherDaemon(kind="tohka", directory=tmp_path, adapter=adapter, decide=decide), adapter


@pytest.mark.asyncio
async def test_reflex_events_are_answered_on_the_channel_and_never_spooled(tmp_path):
    def decide(event, recent):
        return {"route": "reflex", "reply": {"ja": "なんだ？", "zh": "怎么了？"}}

    daemon, adapter = _daemon(tmp_path, [{"source": "pet", "text": ""}, {"source": "user", "text": "你好"}], decide)
    assert await daemon.handle({"source": "pet", "text": "", "meta": {}}) == "reflex"
    assert await daemon.handle({"source": "user", "text": "你好"}) == "reflex"
    assert [reply["ja"] for reply, _ in adapter.presented] == ["なんだ？", "なんだ？"]
    assert [pet for _, pet in adapter.presented] == [True, False]
    assert not (tmp_path / "events.jsonl").exists(), "nothing wakes the main session"
    assert daemon.counters == {"reflex": 2, "escalate": 0, "failed": 0, "ignored": 0, "sync": 0}
    assert [(r["source"], r["text"], r["zh"]) for r in daemon._recent] == [
        ("user", "你好", "reflex"), ("tohka", "なんだ？", "怎么了？")], (
        "the daemon remembers only what just happened: what was said and how it was handled, what was answered")


@pytest.mark.asyncio
async def test_brain_events_become_one_spool_line(tmp_path):
    def decide(event, recent):
        return {"route": "escalate", "intent": "asks for tomorrow's weather", "context": "just greeted",
                "cue": "gaze camera"}

    daemon, adapter = _daemon(tmp_path, [], decide)
    assert await daemon.handle({"source": "user", "text": "明天天气？"}) == "escalate"
    records, _ = spool.read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 1
    assert (records[0]["intent"], records[0]["context"], records[0]["cue"]) == (
        "asks for tomorrow's weather", "just greeted", "gaze camera")
    assert adapter.presented == [] and "明天天气" not in json.dumps(records, ensure_ascii=False), (
        "the summary is what travels, not the transcript")
    await daemon.handle({"source": "error", "text": "unauthorized_4401"})
    assert adapter.holds == [False], "a channel error leaves no thinking pose on the avatar"
    assert len(spool.read_events(tmp_path / "events.jsonl", 0)[0]) == 2


@pytest.mark.asyncio
async def test_a_failing_event_or_decision_never_ends_the_daemon(tmp_path, capfd):
    def decide(event, recent):
        if event["source"] == "user":
            raise RuntimeError("decider crashed")
        return {"route": "escalate", "intent": "x"}

    events = [{"source": "user", "text": "spoken-words-alpha"}, {"source": "system", "text": "spoken-words-beta"}]
    daemon, _ = _daemon(tmp_path, events, decide)
    assert await daemon.handle(events[0]) == "failed"
    assert await daemon.handle(events[1]) == "escalate"
    assert (daemon.counters["failed"], daemon.counters["escalate"], daemon.last_error) == (1, 1, None)

    async def failing_present(reply, *, pet=False):
        raise OSError("channel down")

    adapter = _FakeAdapter([])
    adapter.present = failing_present
    daemon2 = WatcherDaemon(kind="tohka", directory=tmp_path, adapter=adapter,
                            decide=lambda e, r: {"route": "reflex", "reply": {"ja": "a"}})
    assert await daemon2.handle({"source": "pet"}) == "failed"
    # daemon.log (stderr) names the source, the outcome and the error type, never what was said.
    log = capfd.readouterr().err
    assert "source=user outcome=failed" in log and "error=RuntimeError" in log
    assert "source=system outcome=escalate" in log and "source=pet outcome=failed" in log
    assert "spoken-words" not in log and "channel down" not in log


# ── periodic sync ─────────────────────────────────────────────────────────────

def _local_daemon(tmp_path, sync_every=3):
    """A daemon whose reflex layer answers every line itself; escalation only for a weather question."""
    def decide(event, recent):
        if "天气" in str(event.get("text") or ""):
            return {"route": "escalate", "intent": "asks for the weather"}
        return {"route": "reflex", "reply": {"ja": "むう", "zh": "唔"}}

    daemon, _ = _daemon(tmp_path, [], decide)
    daemon._sync_every = sync_every
    return daemon


def _spooled(tmp_path):
    return spool.read_events(tmp_path / "events.jsonl", 0)[0]


@pytest.mark.asyncio
async def test_every_n_locally_answered_turns_one_sync_line_reaches_the_main_session(tmp_path):
    daemon = _local_daemon(tmp_path, sync_every=3)
    assert await daemon.handle({"source": "pet", "text": ""}) == "reflex"  # a touch is not a turn
    for n, text in enumerate(["嗯", "喂喂", "在吗", "哈哈"]):
        assert await daemon.handle({"source": "user", "text": text}) == "reflex"
        assert len(daemon.adapter.presented) == n + 2, "every line is still answered on the channel"
        if n < 2:
            assert not (tmp_path / "events.jsonl").exists(), "the main session is not woken before the threshold"
    records = _spooled(tmp_path)
    assert len(records) == 1, "one sync line after three locally answered turns"
    assert records[0]["intent"].startswith("Sync only, no reply needed")
    assert all(t in records[0]["intent"] for t in ["嗯", "喂喂", "在吗"]), "the summary says what was said"
    assert (daemon.counters["sync"], daemon.counters["escalate"], daemon._sync_turns) == (1, 0, ["哈哈"]), (
        "the count starts over right after a sync: the fourth turn is the first of the next batch")
    await daemon.handle({"source": "user", "text": "哦"})  # the second turn of the new batch
    assert len(_spooled(tmp_path)) == 1
    await daemon.handle({"source": "user", "text": "在"})
    assert len(_spooled(tmp_path)) == 2, "the third turn of the new batch syncs again"


@pytest.mark.asyncio
async def test_a_normal_report_resets_the_sync_count(tmp_path):
    daemon = _local_daemon(tmp_path, sync_every=3)
    for text in ["嗯", "喂喂"]:
        await daemon.handle({"source": "user", "text": text})
    await daemon.handle({"source": "user", "text": "明天天气？"})  # escalates: the main session is awake
    for text in ["哦", "哈"]:
        await daemon.handle({"source": "user", "text": text})
    assert len(_spooled(tmp_path)) == 1, "two turns since the report, then a third: not yet"
    await daemon.handle({"source": "user", "text": "在"})
    records = _spooled(tmp_path)
    assert len(records) == 2 and records[1]["intent"].startswith("Sync only"), "only what came after the report"
    assert "明天天气" not in records[1]["intent"]


@pytest.mark.asyncio
async def test_the_sync_threshold_comes_from_the_environment_and_can_be_switched_off(tmp_path, monkeypatch):
    assert sync_every_from_env({}) == 5
    assert sync_every_from_env({"HERMES_WATCHER_SYNC_EVERY": " 2 "}) == 2
    assert sync_every_from_env({"HERMES_WATCHER_SYNC_EVERY": "soon"}) == 5, "a bad value falls back to the default"
    monkeypatch.setenv("HERMES_WATCHER_SYNC_EVERY", "0")
    daemon = _daemon(tmp_path, [], lambda e, r: {"route": "reflex", "reply": {"ja": "む"}})[0]
    assert daemon._sync_every == 0
    for _ in range(6):
        await daemon.handle({"source": "user", "text": "嗯"})
    assert not (tmp_path / "events.jsonl").exists() and daemon.counters["sync"] == 0


@pytest.mark.asyncio
async def test_a_heartbeat_does_not_cancel_the_fetch_in_flight(tmp_path):
    class _CountingAdapter(_FakeAdapter):
        cancelled = 0

        async def next_event(self):
            try:
                return await super().next_event()
            except asyncio.CancelledError:
                self.cancelled += 1
                raise

    adapter = _CountingAdapter([])  # nothing arrives until the test says so: several heartbeat intervals pass
    daemon, _ = _daemon(tmp_path, [], lambda e, r: {"route": "reflex", "reply": {"ja": "ん"}}, adapter=adapter)
    daemon._heartbeat_s = 0.02
    task = asyncio.get_running_loop().create_task(daemon.run())
    try:
        first = spool.read_status(tmp_path).get("heartbeat_at")
        await _until(lambda: spool.read_status(tmp_path).get("heartbeat_at", 0) - (first or 0) > 0.1, timeout=5)
        assert adapter.cancelled == 0, "heartbeat intervals leave the pending fetch alone"
        adapter._events.put_nowait({"source": "idle", "text": "prompt"})
        await _until(lambda: daemon.counters["reflex"] == 1, timeout=5)
        assert adapter.cancelled == 0
    finally:
        daemon.request_stop()
        await asyncio.wait_for(task, 10)
    assert spool.read_status(tmp_path)["state"] == "stopped"


@pytest.mark.asyncio
async def test_run_heartbeats_while_idle_and_stops_cleanly(tmp_path):
    adapter = _FakeAdapter([RuntimeError("socket reset"), {"source": "idle", "text": "prompt"}])
    daemon, _ = _daemon(tmp_path, [], lambda e, r: {"route": "reflex", "reply": {"ja": "ん"}}, adapter=adapter)
    daemon._heartbeat_s = 0.05
    task = asyncio.get_running_loop().create_task(daemon.run())
    try:
        await _until(lambda: spool.read_status(tmp_path).get("state") == "running"
                     and spool.read_status(tmp_path).get("counters", {}).get("reflex") == 1, timeout=10)
        status = spool.read_status(tmp_path)
        assert status["pid"] == os.getpid() and status["pid_start"] == spool.process_start(os.getpid())
        assert daemon.counters["failed"] == 1, "a dropped socket is one failure, then the loop goes on"
        first = status["heartbeat_at"]
        await _until(lambda: spool.read_status(tmp_path)["heartbeat_at"] > first, timeout=5)
    finally:
        daemon.request_stop()
        await asyncio.wait_for(task, 10)
    assert adapter.closed and spool.read_status(tmp_path)["state"] == "stopped"


# ── the real process ───────────────────────────────────────────────────────────

def test_daemon_subprocess_answers_locally_reports_the_rest_and_stops_on_sigterm(tmp_path, monkeypatch):
    stub_gateway_intent_probe(monkeypatch)
    from tools.watcher_tool import _daemon_env

    backend = FakeTohkaBackend(token=_SECRET).start_thread()
    home = tmp_path / "watchers" / "tohka"
    home.mkdir(parents=True)
    env = _daemon_env()
    env["HERMES_HOME"] = str(tmp_path / "hermes")  # no model endpoint here: the reflex layer must degrade
    env["TOHKA_MCP_TOKEN"] = _SECRET
    process = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "tools" / "watchers" / "daemon.py"), "tohka", "--home", str(home), "--server-url", backend.url],
        cwd=str(tmp_path), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        _wait_for(home, lambda d: spool.read_status(d).get("state") == "running" and backend.connections)
        status = spool.read_status(home)
        assert status["kind"] == "tohka" and status["pid"] == process.pid
        backend.inject("pet", action="pat", zone="head")
        _wait_for(home, lambda d: spool.read_status(d).get("counters", {}).get("reflex") == 1)
        assert spool.read_status(home)["connected"] is True, "the status written after handling an event names the live link"
        spoken = backend.actions("speak_chunk")
        assert len(spoken) == 1 and spoken[0]["expr"] == "照れ", "without a model the rule-based line answers the touch"
        assert not (home / "events.jsonl").exists()

        backend.inject("user", "帮我查一下明天的天气")
        records = _wait_for(home, lambda d: spool.read_events(d / "events.jsonl", 0)[0])
        assert len(records) == 1 and "帮我查一下明天的天气" in records[0]["intent"]
        assert "帮我查一下明天的天气" not in " ".join(m.get("text", "") for m in backend.actions("speak_chunk")), (
            "the listener's request is not answered by a daemon with no brain")

        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == 0
        assert spool.read_status(home)["state"] == "stopped"
        log = process.stderr.read()
        assert _SECRET not in log and "Bearer" not in log, "the daemon's stderr never carries the channel token"
        assert "Traceback" not in log
    except AssertionError as failure:
        process.terminate()
        _, err = process.communicate(timeout=10)
        raise AssertionError(f"{failure}\nstatus.json: {spool.read_status(home)}\nconnections={backend.connections} "
                             f"refusals={backend.refusals}\ndaemon stderr tail:\n{err[-1500:]}") from None
    finally:
        if process.poll() is None:
            process.kill()
        asyncio.run(backend.stop())
