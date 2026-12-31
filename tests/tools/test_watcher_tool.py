"""The ``watcher`` tool (``tools/watcher_tool.py``): start, stop, status and QQ send of a resident listener.

The daemon here is a real child process (a stand-in loop that writes the same status file), so
start, liveness and the SIGTERM stop run against the process table, not a mock of it.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tools import watcher_tool
from tests.tools.watcher_fakes import stub_gateway_intent_probe
from tools.registry import registry
from tools.toolsets import resolve_toolset
from tools.watchers import spool

REPO_ROOT = Path(__file__).resolve().parents[2]

_FAKE_DAEMON = r'''
import os, signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.watchers.spool import process_start, write_status
home = Path(sys.argv[2])
stopping = [False]
signal.signal(signal.SIGTERM, lambda *args: stopping.__setitem__(0, True))
started = time.time()
def write(state):
    write_status(home, kind="tohka", pid=os.getpid(), pid_start=process_start(os.getpid()), state=state,
                 heartbeat_at=time.time(), started_at=started, endpoint={"model": "group/auto", "host": "x:1"},
                 counters={"reflex": 0, "escalate": 0, "failed": 0, "ignored": 0}, connected=True)
write("running")
while not stopping[0]:
    write("running")
    time.sleep(0.05)
write("stopped")
'''


@pytest.fixture
def armed(tmp_path, monkeypatch):
    """A session that may run a watcher, whose daemon is the stand-in loop."""
    import hermes_constants

    spawned = []

    script = tmp_path / "fake_watcher_daemon.py"
    script.write_text(_FAKE_DAEMON, encoding="utf-8")

    def fake_spawn(kind, directory, server_url, token):
        process = subprocess.Popen([sys.executable, str(script), str(REPO_ROOT), str(directory)],
                                   cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        spawned.append(process)
        return process

    monkeypatch.setattr(watcher_tool, "_delivery_refusal", lambda: None)
    monkeypatch.setattr(watcher_tool, "_config", dict)
    stub_gateway_intent_probe(monkeypatch)
    monkeypatch.setattr(watcher_tool, "_spawn_daemon", fake_spawn)
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    for name, value in {"HERMES_SESSION_KEY": "agent:main:telegram:dm:123:45", "HERMES_SESSION_ID": "sess-1",
                        "HERMES_SESSION_PLATFORM": "telegram", "HERMES_SESSION_CHAT_ID": "123",
                        "HERMES_SESSION_CHAT_TYPE": "dm", "HERMES_SESSION_USER_ID": "7", "HERMES_SESSION_USER_NAME": "koishi"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("TOHKA_MCP_TOKEN", raising=False)
    yield tmp_path, spawned
    for process in spawned:
        if process.poll() is None:
            process.kill()


def _call(action, kind="tohka", **extra):
    return json.loads(watcher_tool.watcher(action=action, kind=kind, **extra))


def _state_dir(tmp_path, kind="tohka"):
    return spool.state_dir(tmp_path, kind)


def test_start_runs_the_daemon_and_records_the_session_to_wake(armed):
    _, spawned = armed
    result = _call("start")
    assert result["ok"] is True and result["state"] == "running"
    assert result["pid"] == spawned[0].pid and result["watcher_id"] == "watcher-tohka"
    assert result["reflex"] == {"model": "group/auto", "host": "x:1"}
    assert "[WATCHER tohka]" in result["note"] and "Do not resume" in result["note"]
    route = spool.read_route(_state_dir(armed[0]))
    assert (route["session_key"], route["parent_session_id"], route["platform"], route["chat_id"]) == (
        "agent:main:telegram:dm:123:45", "sess-1", "telegram", "123")
    assert "token" not in json.dumps(route).lower()


def test_starting_a_running_watcher_changes_nothing(armed):
    _, spawned = armed
    assert _call("start")["state"] == "running"
    again = _call("start")
    assert again["ok"] is True and again["already_running"] is True
    assert len(spawned) == 1


def test_status_stop_and_status_again(armed):
    _, spawned = armed
    _call("start")
    live = _call("status")
    assert (live["state"], live["pid"], live["uptime_s"] is not None) == ("running", spawned[0].pid, True)
    stopped = _call("stop")
    assert (stopped["ok"], stopped["state"], stopped["was_running"], stopped["by"]) == (True, "stopped", True, "stopped")
    assert spawned[0].wait(timeout=10) == 0, "the daemon exits on SIGTERM"
    assert _call("status")["state"] == "stopped"
    assert _call("stop")["was_running"] is False


def test_a_daemon_that_died_on_its_own_is_not_reported_running(tmp_path, monkeypatch):
    stub_gateway_intent_probe(monkeypatch)
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    gone = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    directory = _state_dir(tmp_path)
    spool.write_status(directory, kind="tohka", pid=gone.pid, pid_start=spool.process_start(gone.pid),
                       state="running", heartbeat_at=time.time(), started_at=time.time())
    gone.kill()
    gone.wait(timeout=10)
    live = _call("status")
    assert live["state"] == "stopped", "a dead pid is a stopped watcher, never a live one"
    reused = spool.process_alive(gone.pid, spool.process_start(os.getpid()))
    assert reused is False, "a pid whose start time differs is another process"


def test_kind_and_action_are_checked(armed):
    # qq 现在有适配器（tools/watchers/qq.py）：不再被报告为“没有监听器”。
    from tools.watchers import load_adapter
    assert load_adapter("qq").kind == "qq"
    assert "Unknown watcher kind" in _call("start", kind="matrix")["error"]
    assert "Unknown action" in _call("explode")["error"]
    assert "needs kind" in _call("status", kind="")["error"]


def test_a_session_that_cannot_be_woken_refuses_before_starting_anything(monkeypatch):
    from agent import runtime_session_store

    monkeypatch.setattr(runtime_session_store, "is_worker_process", lambda: True)
    result = _call("start")
    assert result["ok"] is False and "unavailable in this session" in result["error"]
    # qq 的地址、token 和群白名单只来自 QQ_* 环境变量：缺了就在构造时拒绝，且不会借用 daemon 传入的 tohka 参数。
    for name in ("QQ_ONEBOT_URL", "QQ_ONEBOT_TOKEN", "QQ_ALLOWED_GROUPS"):
        monkeypatch.delenv(name, raising=False)
    from tools.watchers import load_adapter
    with pytest.raises(ValueError):
        load_adapter("qq")(server_url="http://127.0.0.1:8000", token="")


def test_channel_token_comes_from_the_environment_or_the_mcp_header(monkeypatch):
    monkeypatch.delenv("TOHKA_MCP_TOKEN", raising=False)
    config = {"mcp_servers": {"tohka": {"headers": {"Authorization": "Bearer ${TOHKA_TEST_TOKEN}"}}}}
    assert watcher_tool.channel_token(config, "tohka") == ""
    monkeypatch.setenv("TOHKA_TEST_TOKEN", "from-config-1")
    assert watcher_tool.channel_token(config, "tohka") == "from-config-1"
    monkeypatch.setenv("TOHKA_MCP_TOKEN", "from-env-2")
    assert watcher_tool.channel_token(config, "tohka") == "from-env-2", "the environment variable wins"
    assert watcher_tool.channel_token(config, "qq") == ""


def test_the_daemon_gets_the_token_through_its_environment_only(tmp_path, monkeypatch):
    stub_gateway_intent_probe(monkeypatch)
    calls = {}

    real_popen = subprocess.Popen

    def fake_popen(command, **kwargs):
        calls.update(command=[str(c) for c in command], env=kwargs["env"])
        return real_popen([sys.executable, "-c", "import time; time.sleep(0.01)"])

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setenv("HERMES_SESSION_KEY", "agent:main:telegram:dm:1:1")
    watcher_tool._spawn_daemon("tohka", tmp_path, "http://127.0.0.1:8000", "sec-ret-value")
    assert "sec-ret-value" not in " ".join(calls["command"]), "never on the command line"
    assert calls["command"][1].endswith("tools/watchers/daemon.py"), "run as a script: the cwd never shadows the package"
    assert calls["env"]["TOHKA_MCP_TOKEN"] == "sec-ret-value"
    assert calls["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(REPO_ROOT)
    assert "notify_on_complete" not in " ".join(calls["command"])
    calls.clear()
    watcher_tool._spawn_daemon("tohka", tmp_path, "http://127.0.0.1:8000", "")
    assert "TOHKA_MCP_TOKEN" not in calls["env"], "an empty token is not inherited from this process either"


def test_start_creates_a_state_directory_that_does_not_exist_yet(tmp_path, monkeypatch):
    """A fresh hermes home has no ``watchers/<kind>/`` yet: the first start must create it
    instead of failing to open daemon.log there (the FileNotFoundError that start used to report)."""
    stub_gateway_intent_probe(monkeypatch)
    real_popen = subprocess.Popen
    seen = {}

    def fake_popen(command, **kwargs):
        seen["cwd"] = kwargs["cwd"]
        return real_popen([sys.executable, "-c", "import time; time.sleep(0.01)"])

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    # Neither ``watchers/`` nor ``watchers/tohka/`` exists: the parent directory is missing too.
    directory = tmp_path / "watchers" / "tohka"
    assert not directory.exists()
    process = watcher_tool._spawn_daemon("tohka", directory, "http://127.0.0.1:8000", "")
    try:
        assert directory.is_dir()
        assert (directory / "daemon.log").is_file(), "the daemon's stderr log lives in the new directory"
        assert seen["cwd"] == str(REPO_ROOT)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


# ── action="send": one message to a QQ group or a private chat ──────────────────
_TOKEN_QQ = "qq-test-token-0000"


def _send_env(monkeypatch, bot, tmp_path, groups="20001,20002"):
    """QQ_* pointing at the stand-in OneBot server; the active-window record goes to a per-test file."""
    from tools.watchers import qq

    for name in ("QQ_ONEBOT_URL", "QQ_ONEBOT_TOKEN", "QQ_ALLOWED_GROUPS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("QQ_ONEBOT_URL", bot.url)
    monkeypatch.setenv("QQ_ONEBOT_TOKEN", _TOKEN_QQ)
    if groups is not None:
        monkeypatch.setenv("QQ_ALLOWED_GROUPS", groups)
    path = tmp_path / "last_sent.json"
    monkeypatch.setattr(qq, "LAST_SENT_PATH", path)
    return path


def test_send_posts_to_the_named_group_to_a_private_chat_or_to_the_only_whitelisted_group(tmp_path, monkeypatch):
    """send 经真实的 WebSocket 假服务端验证：白名单有两个群时不写 target 就拒绝并列出可选群；写明 target 或
    白名单只有一个群时才发群消息；private:<qq> / user:<qq> 走私信；白名单外的群、空正文、其它 kind 一律拒绝。"""
    from tests.tools.test_watcher_qq import FakeOneBot, served

    bot = FakeOneBot(token=_TOKEN_QQ)
    with served(bot):
        path = _send_env(monkeypatch, bot, tmp_path)
        refused = _call("send", kind="qq", text="有人吗")
        assert refused["ok"] is False and "needs target" in refused["error"] and refused["allowed_groups"] == [20001, 20002]
        sent = _call("send", kind="qq", target="20001", text="有人吗")
        assert sent == {"ok": True, "action": "send", "group_id": 20001, "message_id": 9001}
        assert _TOKEN_QQ not in json.dumps(sent) and "message" not in sent, "compact: no credential, no echoed body"
        # 白名单只有一个群时省略 target：自动发往那唯一的群；写成 group:<id> 与裸群号等价。
        monkeypatch.setenv("QQ_ALLOWED_GROUPS", "20002")
        assert _call("send", kind="qq", text="只发这一个群")["group_id"] == 20002
        assert _call("send", kind="qq", target="group:20002", text="群号带前缀")["ok"] is True
        # 富文本：segments 原样作为消息段数组，text 追加为末尾一个 text 段。
        segments = [{"type": "at", "data": {"qq": "8"}}, {"type": "reply", "data": {"id": "5007"}}]
        assert _call("send", kind="qq", segments=segments)["ok"] is True
        assert bot.sent[-1] == ("send_group_msg", {"group_id": 20002, "message": segments})
        # 私信：private:<qq> 走 send_private_msg，不看群白名单。
        direct = _call("send", kind="qq", target="private:778899", text="私信")
        assert direct == {"ok": True, "action": "send", "user_id": 778899, "message_id": 9001}
        assert bot.sent[-1] == ("send_private_msg", {"user_id": 778899, "message": "私信"})
        # 白名单为空或 *：不拦截群号，但也不再替模型猜默认目标。
        monkeypatch.setenv("QQ_ALLOWED_GROUPS", "*")
        assert _call("send", kind="qq", target="30003", text="不限制群号")["ok"] is True
        no_default = _call("send", kind="qq", text="发到哪")
        assert no_default["ok"] is False and no_default["allowed_groups"] == "any group"
        # 白名单外的群、空正文、不支持发送的 kind：都是拒绝，不会多发出一条。
        monkeypatch.setenv("QQ_ALLOWED_GROUPS", "20001,20002")
        outside = _call("send", kind="qq", target="30003", text="x")
        assert outside["ok"] is False and "not in QQ_ALLOWED_GROUPS" in outside["error"]
        assert "empty" in _call("send", kind="qq", target="20002", text="   ")["error"]
        assert "Only the 'qq'" in _call("send", kind="tohka", text="x")["error"]
        assert len(bot.sent) == 6
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["20002"]["text"] == "@8" and "private:778899" in record


def test_a_sent_group_line_reaches_the_daemons_multi_turn_messages(tmp_path, monkeypatch):
    """watcher send 写入 last_sent.json 后，daemon 同步时把十香的话作为 self_sent JSON 的 user 消息补进该群 messages。"""
    from tests.tools.test_watcher_qq import FakeOneBot, served
    from tools.watchers import reflex
    from tools.watchers.daemon import WatcherDaemon

    bot = FakeOneBot(token=_TOKEN_QQ)
    with served(bot):
        path = _send_env(monkeypatch, bot, tmp_path)
        assert _call("send", kind="qq", target="20001", text="大家晚上好")["ok"] is True
        assert json.loads(path.read_text(encoding="utf-8"))["20001"]["text"] == "大家晚上好"
    daemon = WatcherDaemon(kind="qq", directory=tmp_path, adapter=object(),
                           decide=lambda event, recent: {"route": "ignore"})
    daemon._sync_self_messages()
    assert daemon._messages["qq_group:20001"] == [
        {"role": "user", "content": reflex.self_sent_json("20001", "大家晚上好")}]
    assert daemon._history == {}, "群里的 self_sent 只进多轮 messages，不写旧的 _history"


def test_the_schema_offers_send_and_the_handler_passes_its_arguments_through(monkeypatch):
    props = registry.get_schema("watcher")["parameters"]["properties"]
    assert props["action"]["enum"] == ["start", "stop", "status", "send", "history", "inspect"]
    assert {"target", "text", "segments", "limit"} <= set(props) and "reserved" not in props["kind"]["description"]
    assert props["segments"]["type"] == "array"
    assert props["limit"]["type"] == "integer" and props["limit"]["maximum"] == 30
    entry = registry.get_entry("watcher")
    assert entry is not None
    result = json.loads(entry.handler({"action": "send", "kind": "tohka", "text": "x"}))
    assert result["ok"] is False and "Only the 'qq'" in result["error"]


def test_history_reads_recent_group_messages_as_plain_text_and_enforces_limits(tmp_path, monkeypatch):
    """action='history' 经真实 WebSocket 假服务端读取群历史：返回 time/sender/text，默认 15 条、上限 30，
    非 qq kind / 私聊目标 / 白名单外的群 / 非法 limit / 服务端失败一律拒绝。"""
    from tests.tools.test_watcher_qq import FakeOneBot, served

    bot = FakeOneBot(token=_TOKEN_QQ)
    with served(bot):
        _send_env(monkeypatch, bot, tmp_path)
        bot.history = [
            {"message_id": 2, "time": 1_800_000_060, "user_id": 8, "sender": {"nickname": "小红"},
             "message": [{"type": "text", "data": {"text": "第二句"}}]},
            {"message_id": 1, "time": 1_800_000_000, "user_id": 7, "sender": {"card": "小明"},
             "message": [{"type": "text", "data": {"text": "第一句"}}]},
        ]
        result = _call("history", kind="qq", target="group:20001")
        assert result == {"ok": True, "action": "history", "kind": "qq", "group_id": 20001, "count": 2,
                          "messages": [{"time": "16:00", "sender": "小明", "text": "第一句"},
                                       {"time": "16:01", "sender": "小红", "text": "第二句"}]}
        calls = [(frame["action"], frame["params"]) for frame in bot.api]
        assert ("get_group_msg_history", {"group_id": 20001, "count": 15}) in calls, "默认拉取 15 条"
        # limit 生效；超过 30 按上限 30 拉取。
        limited = _call("history", kind="qq", target="20001", limit=1)
        assert limited["count"] == 1 and limited["messages"] == [{"time": "16:01", "sender": "小红", "text": "第二句"}]
        _call("history", kind="qq", target="20001", limit=50)
        assert ("get_group_msg_history", {"group_id": 20001, "count": 30}) in [
            (frame["action"], frame["params"]) for frame in bot.api], "上限 30"
        # 白名单恰好一个群时省略 target：自动读那一个群。
        monkeypatch.setenv("QQ_ALLOWED_GROUPS", "20001")
        assert _call("history", kind="qq")["group_id"] == 20001
        monkeypatch.setenv("QQ_ALLOWED_GROUPS", "20001,20002")
        # 各类拒绝：非 qq kind、私聊目标、白名单外的群、非法 limit。
        assert "Only the 'qq'" in _call("history", kind="tohka", target="20001")["error"]
        assert "group chats" in _call("history", kind="qq", target="private:7")["error"]
        assert "not in QQ_ALLOWED_GROUPS" in _call("history", kind="qq", target="30003")["error"]
        for bad in (0, -1, "abc", "1.5"):
            assert "limit must be" in _call("history", kind="qq", target="20001", limit=bad)["error"]
        # 服务端不支持 / 报错：返回拒绝结果，错误文本不含凭据。
        bot.history_status = "failed"
        failed = _call("history", kind="qq", target="20001")
        assert failed["ok"] is False and "get_group_msg_history failed" in failed["error"]
        assert _TOKEN_QQ not in json.dumps(failed)


def test_the_tool_is_registered_and_reachable_through_the_delegation_toolset():
    entry = registry.get_entry("watcher")
    assert entry is not None and entry.toolset == "delegation"
    assert registry.get_schema("watcher")["parameters"]["required"] == ["action", "kind"]
    assert "watcher" in resolve_toolset("delegation", include_registry=False)


# ── desired state + restore after a gateway restart ────────────────────────────

def _desired(tmp_path, kind="tohka"):
    return spool.read_desired(_state_dir(tmp_path, kind))


def test_start_records_the_watcher_as_wanted_running_and_stop_as_stopped(armed):
    """start 把期望状态记为 running（已在运行时再次 start 也一样），stop 记为 stopped。"""
    _call("start")
    assert _desired(armed[0]) == "running"
    assert _call("start")["already_running"] is True
    assert _desired(armed[0]) == "running"
    _call("stop")
    assert _desired(armed[0]) == "stopped"
    # daemon 不在时 stop 也会把期望状态写成 stopped。
    spool.write_desired(_state_dir(armed[0]), "running", "tohka")
    assert _call("stop")["was_running"] is False
    assert _desired(armed[0]) == "stopped"


def test_restore_bring_back_a_watcher_the_restart_killed_on_its_saved_route(armed):
    """期望 running、进程已不在：按 route.json 的原路由重新拉起，路由不被改写。"""
    tmp_path, spawned = armed
    _call("start")
    route = spool.read_route(_state_dir(tmp_path))
    spawned[0].kill()  # what the unit's cgroup cleanup does to every daemon on restart
    spawned[0].wait(timeout=10)
    assert _call("status")["state"] == "stopped"

    results = watcher_tool.restore_watchers(tmp_path, config={})

    assert [(r["kind"], r["outcome"]) for r in results] == [("tohka", "restored")]
    assert len(spawned) == 2 and results[0]["pid"] == spawned[1].pid
    assert _call("status")["state"] == "running"
    assert spool.read_route(_state_dir(tmp_path)) == route, "the route stays the one the user started it with"
    assert _desired(tmp_path) == "running"


def test_restore_never_starts_a_second_daemon_and_leaves_a_stopped_watcher_alone(armed):
    """进程还活着就跳过（不重复拉起）；用户 stop 过的（期望 stopped）不再拉起。"""
    home, spawned = armed
    assert watcher_tool.restore_watchers(home, config={}) == [], "nothing was ever started here"
    (home / "watchers" / "not_a_kind!").mkdir(parents=True)  # a directory that is not a kind's: ignored
    assert watcher_tool.restore_watchers(home, config={}) == []
    assert not spawned, "a daemon nobody asked for is not started"
    _call("start")  # desired=running and alive
    results = watcher_tool.restore_watchers(home, config={})
    assert [(r["kind"], r["outcome"]) for r in results] == [("tohka", "running")]
    assert len(spawned) == 1, "one daemon per kind"
    _call("stop")
    assert watcher_tool.restore_watchers(home, config={})[0]["outcome"] == "skipped"
    assert len(spawned) == 1


def test_restore_adopts_a_daemon_started_before_the_desired_file_existed(tmp_path, monkeypatch):
    """本功能上线前启动的 watcher（没有 desired.json）还活着：补记为 running，下次重启才会被恢复。"""
    stub_gateway_intent_probe(monkeypatch)
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        directory = _state_dir(tmp_path)
        spool.write_status(directory, kind="tohka", pid=alive.pid, pid_start=spool.process_start(alive.pid),
                           state="running", heartbeat_at=time.time(), started_at=time.time())
        results = watcher_tool.restore_watchers(tmp_path, config={})
        assert [(r["kind"], r["outcome"]) for r in results] == [("tohka", "adopted")]
        assert _desired(tmp_path) == "running"
    finally:
        alive.kill()
        alive.wait(timeout=10)


def test_one_watcher_that_cannot_start_does_not_stop_the_others(armed, monkeypatch):
    """单个 kind 恢复失败只记在自己的结果里，其余 kind 照常恢复，restore_watchers 本身不抛异常。"""
    tmp_path, spawned = armed
    spool.write_desired(_state_dir(tmp_path, "nope"), "running", "nope")  # no adapter for this kind
    spool.write_desired(_state_dir(tmp_path), "running", "tohka")

    results = watcher_tool.restore_watchers(tmp_path, config={})

    assert [(r["kind"], r["outcome"]) for r in results] == [("nope", "failed"), ("tohka", "restored")]
    assert "Unknown watcher kind" in results[0]["error"] and "pid" not in results[0]
    assert len(spawned) == 1, "the failing kind never stopped the next one"


def test_an_error_inside_one_kinds_restore_is_reported_not_raised(armed, monkeypatch):
    """某个 kind 的恢复过程中抛出异常：只变成它的 failed 结果（异常类型名），其余 kind 继续，函数不抛出。"""
    tmp_path, spawned = armed
    spool.write_desired(_state_dir(tmp_path, "nope"), "running", "nope")
    spool.write_desired(_state_dir(tmp_path), "running", "tohka")
    calls = []

    def failing_liveness(directory):
        calls.append(directory.name)
        raise OSError("state directory vanished")

    monkeypatch.setattr(watcher_tool, "_liveness", failing_liveness)
    results = watcher_tool.restore_watchers(tmp_path, config={})
    assert results == [{"kind": "nope", "outcome": "failed", "error": "OSError"},
                       {"kind": "tohka", "outcome": "failed", "error": "OSError"}]
    assert calls == ["nope", "tohka"], "the first failure does not stop the pass"
    assert not spawned


def test_a_restored_daemon_needs_no_session_context(armed, monkeypatch):
    """恢复由 gateway 自己发起：没有会话上下文、不做“能否接收上报”检查，也不会把路由写成空。"""
    tmp_path, spawned = armed
    _call("start")
    route = spool.read_route(_state_dir(tmp_path))
    _call("stop")
    for name in ("HERMES_SESSION_KEY", "HERMES_SESSION_ID", "HERMES_SESSION_PLATFORM", "HERMES_SESSION_CHAT_ID",
                 "HERMES_SESSION_CHAT_TYPE", "HERMES_SESSION_USER_ID", "HERMES_SESSION_USER_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(watcher_tool, "_delivery_refusal", lambda: "no idle loop here")
    spool.write_desired(_state_dir(tmp_path), "running", "tohka")

    assert watcher_tool.restore_watchers(tmp_path, config={})[0]["outcome"] == "restored"
    assert spool.read_route(_state_dir(tmp_path)) == route
