"""The watcher daemon and the Tohka adapter (``tools/watchers/daemon.py``, ``tohka.py``)."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.tools.watcher_fakes import FakeTohkaBackend, stub_gateway_intent_probe
from tools.watchers import daemon as daemon_module
from tools.watchers import spool
from tools.watchers.daemon import WatcherDaemon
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
async def test_pet_reflex_answers_on_the_channel_and_user_voice_goes_to_main_session(tmp_path):
    seen: list[dict] = []

    def decide(event, recent):
        seen.append(event)
        return {"route": "reflex", "reply": {"ja": "なんだ？", "zh": "怎么了？"}}

    daemon, adapter = _daemon(tmp_path, [{"source": "pet", "text": ""}, {"source": "user", "text": "你好"}], decide)
    assert await daemon.handle({"source": "pet", "text": "", "meta": {}}) == "reflex"
    assert await daemon.handle({"source": "user", "text": "你好"}) == "escalate"
    assert [e["source"] for e in seen] == ["pet"], "user 语音直通主会话，不经过 reflex 小模型"
    assert [reply["ja"] for reply, _ in adapter.presented] == ["なんだ？"]
    assert [pet for _, pet in adapter.presented] == [True]
    records, _ = spool.read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 1
    assert (records[0]["intent"], records[0]["context"], records[0]["cue"], records[0]["raw"]) == (
        "", "", "", "你好")
    assert daemon.counters == {"reflex": 1, "escalate": 1, "failed": 0, "ignored": 0}
    assert [(r["source"], r["text"], r["zh"]) for r in daemon._history["tohka"]] == [
        ("user", "你好", "escalate")], (
        "the daemon remembers what was said and how it was handled; pet touches stay out of history")


@pytest.mark.asyncio
async def test_brain_events_become_one_spool_line(tmp_path):
    def decide(event, recent):
        return {"route": "escalate", "intent": "asks for tomorrow's weather", "context": "just greeted",
                "cue": "gaze camera"}

    daemon, adapter = _daemon(tmp_path, [], decide)
    assert await daemon.handle({"source": "chat", "text": "明天天气？"}) == "escalate"
    records, _ = spool.read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 1
    # 有 raw 原文时不再带 context 复述（原话只在 raw 出现一次），只留极短 intent + cue
    assert (records[0]["intent"], records[0]["context"], records[0]["cue"]) == (
        "asks for tomorrow's weather", "", "gaze camera")
    assert adapter.presented == [], "a line with content is never answered by the daemon itself"
    assert records[0]["raw"] == "明天天气？", "what the listener said travels word for word, next to the summary"
    await daemon.handle({"source": "error", "text": "unauthorized_4401"})
    assert adapter.holds == [False], "a channel error leaves no thinking pose on the avatar"
    assert len(spool.read_events(tmp_path / "events.jsonl", 0)[0]) == 2
    # 没有用户原话的事件（error / system / pet / idle）不附 raw，免得主会话把频道错误当成用户说的话。
    assert spool.read_events(tmp_path / "events.jsonl", 0)[0][1]["raw"] == ""


@pytest.mark.asyncio
async def test_a_failing_event_or_decision_never_ends_the_daemon(tmp_path, capfd):
    def decide(event, recent):
        if event["source"] == "chat":
            raise RuntimeError("decider crashed")
        return {"route": "escalate", "intent": "x"}

    events = [{"source": "chat", "text": "spoken-words-alpha"}, {"source": "system", "text": "spoken-words-beta"}]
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
    assert "source=chat outcome=failed" in log and "error=RuntimeError" in log
    assert "source=system outcome=escalate" in log and "source=pet outcome=failed" in log
    assert "spoken-words" not in log and "channel down" not in log


# ── no periodic sync ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_turns_answered_locally_never_wake_the_main_session(tmp_path):
    """本地应答过的回合只留在频道上：不数轮次、不攒摘要，无论攒了多少条都不写 spool。"""
    def decide(event, recent):
        return {"route": "reflex", "reply": {"ja": "むう", "zh": "唔"}}

    daemon, adapter = _daemon(tmp_path, [], decide)
    for n in range(8):  # far past the sync threshold the daemon used to have
        assert await daemon.handle({"source": "pet", "text": ""}) == "reflex"
    assert len(adapter.presented) == 8
    assert not (tmp_path / "events.jsonl").exists(), "no summary line, however many turns were answered here"
    assert set(daemon.counters) == {"reflex", "escalate", "failed", "ignored"}


@pytest.mark.asyncio
async def test_qq_group_messages_stay_out_of_the_tohka_and_private_history(tmp_path):
    """QQ 群走多轮 messages 续接；tohka 与 qq_private 仍用旧的近期对话记录，互不串台。"""
    seen: list[tuple[dict, list[dict]]] = []

    def decide(event, recent):
        seen.append((event, recent))
        return {"route": "escalate", "intent": "x"}

    daemon, _ = _daemon(tmp_path, [], decide)
    group = {"source": "chat", "text": "十香在吗", "priority": 100,
             "meta": {"channel": "qq_group", "group_id": 20001, "user_id": 7, "sender_name": "小明",
                      "mentions_bot": False, "is_owner": False}}
    assert await daemon.handle(group) == "pending", "群消息先攒批，不立刻判定"
    assert await daemon._flush_group("qq_group:20001") == "escalate"
    assert seen[-1][1] == []
    assert [m["role"] for m in daemon._messages["qq_group:20001"]] == ["user", "assistant"]
    assert daemon._history == {}, "群消息不再写入旧的 _history"
    assert await daemon.handle({"source": "user", "text": "你好"}) == "escalate"
    assert daemon._history["tohka"][0]["text"] == "你好"
    assert "qq_group:20001" not in daemon._history
    private = {"source": "chat", "text": "私信", "priority": 100,
               "meta": {"channel": "qq_private", "user_id": 9, "sender_name": "小红"}}
    assert await daemon.handle(private) == "escalate"
    assert daemon._history["qq_private:9"][0]["text"] == "[小红(9)] 私信"
    assert "qq_private:9" not in daemon._messages, "私信不进入群多轮 messages"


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
        assert len(records) == 1 and records[0]["intent"] == ""
        assert records[0]["context"] == "" and records[0]["cue"] == "", "user 语音直通不经过小模型，intent 留空"
        assert records[0]["raw"] == "帮我查一下明天的天气", "the line itself reaches the main session unsummarized"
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


# ── QQ 群聊日志与每日总结 ───────────────────────────────────────────────────

# 2026-12-26 00:00 Asia/Shanghai（= 2026-12-25 16:00 UTC）对应的 epoch 秒。
_CST_MIDNIGHT = datetime(2026, 12, 25, 16, 0, tzinfo=timezone.utc).timestamp()
# 每日总结脚本 qq_group_daily_summary.py 的测试与脚本同目录（<HERMES_HOME>/scripts/test_qq_group_daily_summary.py）：
# 仓库的 tests/home_io_guard.py 禁止测试读取真实 HERMES_HOME 下的文件，脚本无法从这里加载。

def _group_message(text: str, group_id: str = "784216851", **meta: object) -> dict:
    return {"source": "chat", "text": text, "priority": 100,
            "meta": {"channel": "qq_group", "group_id": group_id, "user_id": 7, "sender_name": "小明",
                     "message_id": 5007, "mentions_bot": False, "is_owner": False, **meta}}


@pytest.mark.asyncio
async def test_group_messages_are_logged_line_by_line_for_the_daily_summary(tmp_path, monkeypatch):
    """每条群消息追加一行 ``HH:MM <昵称>：<正文>`` 到 <群号>-<Asia/Shanghai 日期>.log，被忽略的闲聊也记；
    私信、tohka 频道和十香自己的发言不记；跨日按上海日期分成不同文件。"""
    monkeypatch.setattr(daemon_module, "QQ_GROUP_LOG_DIR", tmp_path / "group_logs")
    clock = [_CST_MIDNIGHT + 30 * 60]  # 00:30
    seen: list[dict] = []

    def decide(event, recent):
        seen.append(event)
        return {"route": "ignore", "model_answer": {"act": "ignore"}}

    daemon, _ = _daemon(tmp_path, [], decide)
    daemon._clock = lambda: clock[0]
    assert await daemon.handle(_group_message("今天 彩六\n上分了吗")) == "pending"
    clock[0] += 60
    assert await daemon.handle(_group_message("哈哈哈哈", sender_name="小红", user_id=8)) == "pending"
    clock[0] = _CST_MIDNIGHT - 60  # 前一天 23:59：另一个日期的文件
    assert await daemon.handle(_group_message("晚安")) == "pending"
    # 三条都还在攒批队列里：日志已经逐条写好，判定要等冲刷（满 10 条 / 静默超时 / @ 十香短静默）。
    assert seen == []
    assert await daemon._flush_group("qq_group:784216851") == "ignored"
    assert len(seen) == 1 and len(seen[0]["meta"]["batch"]) == 3, "写日志不影响攒批，冲刷后整批只判定一次"
    # 以下事件都不是群消息：私信、tohka 频道、十香自己在群里的发言，都不进群聊日志。
    private = {"source": "chat", "text": "私信", "meta": {"channel": "qq_private", "user_id": 9, "sender_name": "小红"}}
    assert await daemon.handle(private) == "ignored"
    assert await daemon.handle({"source": "user", "text": "本地语音"}) == "escalate"
    self_echo = {"source": "self", "text": "十香的话", "meta": {"channel": "qq_group", "group_id": "784216851",
                                                              "user_id": 1, "sender_name": "十香"}}
    assert await daemon.handle(self_echo) == "self"
    logs = sorted((tmp_path / "group_logs").iterdir())
    assert [path.name for path in logs] == ["784216851-2026-12-25.log", "784216851-2026-12-26.log"]
    assert logs[1].read_text(encoding="utf-8") == "00:30 小明：今天 彩六 上分了吗\n00:31 小红：哈哈哈哈\n"
    assert logs[0].read_text(encoding="utf-8") == "23:59 小明：晚安\n"


@pytest.mark.asyncio
async def test_a_group_log_that_cannot_be_written_never_fails_the_event(tmp_path, monkeypatch):
    """日志目录写不了（这里被一个同名文件占住）时静默跳过：事件照常处理，不计 failed。"""
    monkeypatch.setattr(daemon_module, "QQ_GROUP_LOG_DIR", tmp_path / "occupied")
    (tmp_path / "occupied").write_text("not a directory", encoding="utf-8")
    daemon, _ = _daemon(tmp_path, [], lambda event, recent: {"route": "ignore"})
    assert await daemon.handle(_group_message("有人吗")) == "pending"
    assert daemon.counters["failed"] == 0 and daemon.last_error is None


@pytest.mark.asyncio
async def test_tohkas_own_message_flushes_pending_group_messages_first(tmp_path):
    """群里还有攒着的消息时，十香自己的发言（回显）先冲刷它们再入栈，时间顺序不乱。"""
    order: list[str] = []

    def decide(event, recent):
        order.append("decide")
        return {"route": "ignore"}

    daemon, _ = _daemon(tmp_path, [], decide)
    assert await daemon.handle(_group_message("群友先说")) == "pending"
    echo = {"source": "self", "text": "十香接话", "meta": {"channel": "qq_group", "group_id": "784216851",
                                                          "user_id": 1, "sender_name": "十香"}}
    assert await daemon.handle(echo) == "self"
    assert order == ["decide"], "十香发言前先把攒着的群消息冲刷判定"
    messages = daemon._messages["qq_group:784216851"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert json.loads(messages[0]["content"])["text"] == "群友先说"
    assert json.loads(messages[2]["content"])["type"] == "self_sent"


def test_append_group_log_skips_empty_text_and_missing_group(tmp_path):
    """空正文、没有群号的群消息不写；超长正文截成一行并加省略号。"""
    logs = tmp_path / "group_logs"
    assert daemon_module.append_group_log("784216851", "   ", sender="小明", now=_CST_MIDNIGHT, directory=logs) is False
    assert daemon_module.append_group_log(None, "有人吗", now=_CST_MIDNIGHT, directory=logs) is False
    assert not logs.exists()
    assert daemon_module.append_group_log("../x784216851", "长" * 600, sender=" 小\n明 ", now=_CST_MIDNIGHT,
                                         directory=logs) is True
    line = (logs / "784216851-2026-12-26.log").read_text(encoding="utf-8")
    assert line == "00:00 小 明：" + "长" * daemon_module.GROUP_LOG_TEXT_LIMIT + "…\n"

