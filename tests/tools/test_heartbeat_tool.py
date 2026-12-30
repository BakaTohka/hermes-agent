"""Targeted unit tests for the zero-token ``heartbeat`` tool and daemon.

Covers time parsing, schedule CRUD, quiet-hour deferral, due firing / repeat rolling, empty-list
idle fallback, watcher-spool rendering as ``[HEARTBEAT] {...}``, tool actions with a stand-in
daemon process, gateway-restart restore, and one real daemon process start/stop.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import heartbeat_tool, watcher_tool
from tools.registry import registry
from tools.toolsets import resolve_toolset
from tools.watchers import heartbeat as hb
from tools.watchers import spool

REPO_ROOT = Path(__file__).resolve().parents[2]

ROUTE = {"session_key": "agent:main:telegram:dm:123:45", "parent_session_id": "sess-1",
         "platform": "telegram", "chat_id": "123", "chat_type": "dm", "user_id": "7",
         "user_name": "koishi", "started_at": 5.0}

_FAKE_DAEMON = r'''
import os, signal, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.watchers import heartbeat as hb
home = Path(sys.argv[2])
stopping = [False]
signal.signal(signal.SIGTERM, lambda *args: stopping.__setitem__(0, True))
started = time.time()
def write(state):
    hb.write_status(home, state=state, started_at=started,
                    counters={"fired": 0, "idle_fallback": 0, "errors": 0},
                    last_wake_at=0.0, last_error=None, pending_count=0)
write("running")
while not stopping[0]:
    write("running")
    time.sleep(0.05)
write("stopped")
'''


def _shanghai(hour: int, minute: int = 0, day: int = 28) -> float:
    """A fixed epoch for 2026-12-<day> HH:MM Asia/Shanghai."""
    return datetime(2026, 12, day, hour, minute, tzinfo=hb.SHANGHAI_TZ).timestamp()


@pytest.fixture
def armed(tmp_path, monkeypatch):
    """A main-session-like home whose daemon is the stand-in child process."""
    import hermes_constants

    spawned = []
    script = tmp_path / "fake_heartbeat_daemon.py"
    script.write_text(_FAKE_DAEMON, encoding="utf-8")

    def fake_spawn(home):
        process = subprocess.Popen([sys.executable, str(script), str(REPO_ROOT), str(home)],
                                   cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        spawned.append(process)
        return process

    monkeypatch.setattr(watcher_tool, "_delivery_refusal", lambda: None)
    monkeypatch.setattr(heartbeat_tool, "_spawn_daemon", fake_spawn)
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    from tests.tools.watcher_fakes import stub_gateway_intent_probe
    stub_gateway_intent_probe(monkeypatch)
    for name, value in {"HERMES_SESSION_KEY": ROUTE["session_key"], "HERMES_SESSION_ID": "sess-1",
                        "HERMES_SESSION_PLATFORM": "telegram", "HERMES_SESSION_CHAT_ID": "123",
                        "HERMES_SESSION_CHAT_TYPE": "dm", "HERMES_SESSION_USER_ID": "7",
                        "HERMES_SESSION_USER_NAME": "koishi"}.items():
        monkeypatch.setenv(name, value)
    yield tmp_path, spawned
    for process in spawned:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def _call(action: str, **extra):
    return json.loads(heartbeat_tool.heartbeat(action=action, **extra))


# ── time parsing / quiet window ────────────────────────────────────────────────

def test_relative_and_iso_time_parsing_uses_shanghai():
    now = _shanghai(15, 0)
    assert hb.parse_at("+30m", now=now) == now + 1800
    assert hb.parse_at("+2h", now=now) == now + 7200
    assert hb.parse_at("+1h30m", now=now) == now + 5400
    assert hb.parse_at("2026-12-28T15:30:00+08:00") == _shanghai(15, 30)
    assert hb.parse_at("2026-12-28T15:30:00") == _shanghai(15, 30), "naive ISO is Asia/Shanghai"
    assert hb.parse_at("2026-12-28T07:30:00Z") == _shanghai(15, 30), "Z is UTC"
    assert hb.format_at(_shanghai(15, 30)) == "2026-12-28T15:30:00+08:00"
    for bad in ("", "tomorrow", "+30x", "+"):
        with pytest.raises(ValueError):
            hb.parse_at(bad, now=now)


def test_quiet_window_is_0100_to_0600_local():
    assert not hb.in_quiet_hours(_shanghai(0, 59))
    assert hb.in_quiet_hours(_shanghai(1, 0))
    assert hb.in_quiet_hours(_shanghai(3, 30))
    assert hb.in_quiet_hours(_shanghai(5, 59))
    assert not hb.in_quiet_hours(_shanghai(6, 0))
    assert not hb.in_quiet_hours(_shanghai(23, 0))
    assert hb.quiet_end_ts(_shanghai(2, 30)) == _shanghai(6, 0)


# ── schedule persistence / CRUD ────────────────────────────────────────────────

def test_schedule_crud_is_persisted_sorted_and_atomic(tmp_path):
    now = _shanghai(15, 0)
    later = hb.add_item(tmp_path, at="2026-12-28T16:00:00+08:00", note="later", now=now)
    earlier = hb.add_item(tmp_path, at="2026-12-28T15:30:00+08:00", note="earlier",
                          repeat="daily", ignore_quiet=True, now=now)
    assert [item["id"] for item in hb.list_items(tmp_path)] == [earlier["id"], later["id"]]
    stored = json.loads(hb.schedule_path(tmp_path).read_text(encoding="utf-8"))
    assert [item["note"] for item in stored["pending"]] == ["earlier", "later"]
    assert not list(hb.schedule_path(tmp_path).parent.glob("*.tmp")), "atomic write leaves no tmp file"

    updated = hb.update_item(tmp_path, later["id"], at="+45m", note="changed", repeat="hourly",
                             ignore_quiet=True, now=now)
    assert updated is not None
    assert updated["at"] == hb.format_at(now + 2700)
    assert (updated["note"], updated["repeat"], updated["ignore_quiet"]) == ("changed", "hourly", True)
    assert hb.update_item(tmp_path, "hb-missing", note="x") is None

    removed = hb.remove_item(tmp_path, earlier["id"])
    assert removed["id"] == earlier["id"] and [i["id"] for i in hb.list_items(tmp_path)] == [later["id"]]
    assert hb.remove_item(tmp_path, "hb-missing") is None

    with pytest.raises(ValueError):
        hb.add_item(tmp_path, at="+10m", note="  ", now=now)
    with pytest.raises(ValueError):
        hb.add_item(tmp_path, at="+10m", note="x", repeat="weekly", now=now)


# ── due firing / repeat rolling / quiet deferral ───────────────────────────────

def test_due_items_fire_once_and_repeats_roll_forward(tmp_path):
    now = _shanghai(15, 0)
    one = hb.add_item(tmp_path, at=hb.format_at(now - 60), note="one-shot", now=now)
    daily = hb.add_item(tmp_path, at=hb.format_at(now - 60), note="daily", repeat="daily", now=now)
    hourly = hb.add_item(tmp_path, at=hb.format_at(now - 60), note="hourly", repeat="hourly", now=now)

    emitted = []
    fired = hb.process_due(tmp_path, now=now, emit=emitted.append)

    assert [r["note"] for r in fired] == ["one-shot", "daily", "hourly"]
    assert emitted == fired
    pending = {item["id"]: item for item in hb.list_items(tmp_path)}
    assert one["id"] not in pending, "one-shot is removed after firing"
    assert pending[daily["id"]]["at_ts"] == now - 60 + 86400
    assert pending[hourly["id"]]["at_ts"] == now - 60 + 3600
    assert hb.load_schedule(tmp_path)["last_wake_at"] == now
    assert hb.process_due(tmp_path, now=now, emit=emitted.append) == [], "nothing fires twice"


def test_quiet_hours_defer_due_items_until_0600_unless_ignore_quiet(tmp_path):
    night = _shanghai(2, 30)
    deferred = hb.add_item(tmp_path, at=hb.format_at(night - 60), note="deferred", now=night)
    urgent = hb.add_item(tmp_path, at=hb.format_at(night - 60), note="urgent", ignore_quiet=True, now=night)

    emitted = []
    fired = hb.process_due(tmp_path, now=night, emit=emitted.append)
    assert [r["id"] for r in fired] == [urgent["id"]], "ignore_quiet fires inside the quiet window"
    assert [item["id"] for item in hb.list_items(tmp_path)] == [deferred["id"]]

    assert hb.process_due(tmp_path, now=_shanghai(5, 59), emit=emitted.append) == []
    fired = hb.process_due(tmp_path, now=_shanghai(6, 0), emit=emitted.append)
    assert [r["id"] for r in fired] == [deferred["id"]]
    assert hb.list_items(tmp_path) == []


# ── empty-list idle fallback ───────────────────────────────────────────────────

def test_empty_list_idle_fallback_and_env_override(tmp_path, monkeypatch):
    now = _shanghai(15, 0)
    emitted = []
    # Empty list with no prior wake is stale (last_wake_at 0): one fallback, then rate-limited.
    fired = hb.process_due(tmp_path, now=now, emit=emitted.append)
    assert [r["id"] for r in fired] == [hb.IDLE_FALLBACK_ID]
    assert "at" not in fired[0] and "自主决定" in fired[0]["note"]
    assert hb.load_schedule(tmp_path)["last_wake_at"] == now
    assert hb.process_due(tmp_path, now=now, emit=emitted.append) == [], "fallback is rate-limited"

    monkeypatch.setenv(hb.IDLE_FALLBACK_ENV, "60")
    spool.write_json(hb.schedule_path(tmp_path), {"version": 1, "pending": [], "last_wake_at": now - 61})
    assert [r["id"] for r in hb.process_due(tmp_path, now=now, emit=emitted.append)] == [hb.IDLE_FALLBACK_ID]
    spool.write_json(hb.schedule_path(tmp_path), {"version": 1, "pending": [], "last_wake_at": now - 59})
    assert hb.process_due(tmp_path, now=now, emit=emitted.append) == []

    old = now - hb.IDLE_FALLBACK_S - 1
    # Pending items no longer suppress idle-fallback (a resident daily entry keeps the list non-empty).
    spool.write_json(hb.schedule_path(tmp_path), {
        "version": 1, "pending": [{"id": "hb-future", "at": hb.format_at(now + 600),
                                   "at_ts": now + 600, "note": "later", "repeat": "none"}],
        "last_wake_at": old})
    assert [r["id"] for r in hb.process_due(tmp_path, now=now, emit=emitted.append)] == [hb.IDLE_FALLBACK_ID]

    # Quiet hours suppress the fallback even when the list is empty.
    spool.write_json(hb.schedule_path(tmp_path), {"version": 1, "pending": [], "last_wake_at": old})
    assert hb.process_due(tmp_path, now=_shanghai(2, 30), emit=emitted.append) == []


# ── chat-pause (mid-conversation nudge) ────────────────────────────────────────

def test_chat_pause_fires_after_threshold_once_and_never_repeats(tmp_path, monkeypatch):
    monkeypatch.setenv(hb.CHAT_PAUSE_MIN_ENV, "600")
    monkeypatch.setenv(hb.CHAT_PAUSE_MAX_ENV, "1500")
    now = _shanghai(15, 0)
    replied_at = now - 3600
    hb.record_user_activity(tmp_path, now=replied_at - 60, working=False)
    hb.record_assistant_activity(tmp_path, now=replied_at, working=False)
    threshold = hb.chat_pause_threshold(replied_at)
    assert 600 <= threshold <= 1500, "threshold stays in the 10-25 minute window"

    emitted = []
    assert hb.process_due(tmp_path, now=replied_at + threshold - 1, emit=emitted.append) == []
    fired = hb.process_due(tmp_path, now=replied_at + threshold + 1, emit=emitted.append)
    assert [r["id"] for r in fired] == [hb.CHAT_PAUSE_ID]
    assert fired[0]["note"] == hb.CHAT_PAUSE_NOTE
    assert hb.load_schedule(tmp_path)["last_chat_pause_for"] == replied_at
    assert hb.process_due(tmp_path, now=replied_at + threshold + 300, emit=emitted.append) == [], \
        "the same assistant reply only nudges once"


def test_chat_pause_skips_working_quiet_and_unanswered_user(tmp_path, monkeypatch):
    monkeypatch.setenv(hb.CHAT_PAUSE_MIN_ENV, "600")
    monkeypatch.setenv(hb.CHAT_PAUSE_MAX_ENV, "600")
    now = _shanghai(15, 0)
    replied_at = now - 3600
    hb.record_user_activity(tmp_path, now=replied_at - 60, working=False)
    hb.record_assistant_activity(tmp_path, now=replied_at, working=True)
    emitted = []
    assert hb.process_due(tmp_path, now=replied_at + 600, emit=emitted.append) == [], \
        "working state suppresses chat-pause"

    # Quiet hours: assistant replied at 02:00, threshold 10 min, now 02:30 -> no wake.
    hb.record_user_activity(tmp_path, now=_shanghai(2, 0) - 60, working=False)
    hb.record_assistant_activity(tmp_path, now=_shanghai(2, 0), working=False)
    assert hb.process_due(tmp_path, now=_shanghai(2, 30), emit=emitted.append) == []

    # A newer real user message (assistant has not answered yet) suppresses chat-pause.
    hb.record_user_activity(tmp_path, now=_shanghai(15, 0) - 30, working=False)
    hb.record_assistant_activity(tmp_path, now=_shanghai(15, 0) - 120, working=False)
    assert hb.process_due(tmp_path, now=_shanghai(15, 0) + 3600, emit=emitted.append) == []


def test_chat_pause_threshold_is_deterministic_and_env_bounded(monkeypatch):
    monkeypatch.delenv(hb.CHAT_PAUSE_MIN_ENV, raising=False)
    monkeypatch.delenv(hb.CHAT_PAUSE_MAX_ENV, raising=False)
    first = hb.chat_pause_threshold(1767000000.0)
    assert first == hb.chat_pause_threshold(1767000000.0)
    assert 600 <= first <= 1500


def test_idle_fallback_with_pending_items_respects_working_and_recent_chat(tmp_path):
    now = _shanghai(15, 0)
    old = now - hb.IDLE_FALLBACK_S - 1
    pending = [{"id": "hb-future", "at": hb.format_at(now + 600), "at_ts": now + 600,
                "note": "daily journal", "repeat": "none"}]
    spool.write_json(hb.schedule_path(tmp_path), {
        "version": 1, "pending": pending, "last_wake_at": old})
    emitted = []
    assert [r["id"] for r in hb.process_due(tmp_path, now=now, emit=emitted.append)] == [hb.IDLE_FALLBACK_ID]

    # Working state suppresses idle-fallback even when the baseline is stale.
    spool.write_json(hb.schedule_path(tmp_path), {
        "version": 1, "pending": pending, "last_wake_at": old})
    hb.record_user_activity(tmp_path, now=old - 60, working=True)
    hb.record_assistant_activity(tmp_path, now=old - 30, working=True)
    assert hb.process_due(tmp_path, now=now, emit=emitted.append) == []

    # A recent real exchange (within 10 min) suppresses idle-fallback even with pending items.
    spool.write_json(hb.schedule_path(tmp_path), {
        "version": 1, "pending": pending, "last_wake_at": old})
    hb.record_user_activity(tmp_path, now=now - 360, working=False)
    hb.record_assistant_activity(tmp_path, now=now - 300, working=False)
    assert hb.process_due(tmp_path, now=now, emit=emitted.append) == []


# ── watcher spool delivery + rendering ─────────────────────────────────────────

def test_heartbeat_wake_goes_through_watcher_spool_and_renders_heartbeat_line(tmp_path):
    from agent.completion_notices.rendering import format_process_notification, format_watcher_event

    now = _shanghai(15, 0)
    spool.write_route(hb.watcher_dir(tmp_path), ROUTE)
    item = hb.add_item(tmp_path, at=hb.format_at(now - 1), note="喝水\n记得休息", now=now)
    fired = hb.process_due(tmp_path, now=now)
    assert [r["id"] for r in fired] == [item["id"]]

    outbox = []
    moved = spool.drain_watcher_events(tmp_path, {}, outbox.append, boot_ts=0.0, now=time.time() + 60)
    assert moved == 1
    event = outbox[0]
    assert (event["type"], event["kind"], event["id"], event["note"]) == (
        "watcher_event", "heartbeat", item["id"], "喝水\n记得休息")
    line = format_watcher_event(event)
    assert line.startswith("[HEARTBEAT] ") and "\n" not in line
    payload = json.loads(line.split("] ", 1)[1])
    assert payload == {"id": item["id"], "at": item["at"], "note": "喝水\n记得休息"}
    assert format_process_notification(event) == line

    # Fallback payload has no at field and still renders as one [HEARTBEAT] line.
    fallback = format_watcher_event({"kind": "heartbeat", "id": "idle-fallback", "note": "列表为空"})
    assert json.loads(fallback.split("] ", 1)[1]) == {"id": "idle-fallback", "note": "列表为空"}


# ── tool actions / daemon lifecycle ────────────────────────────────────────────

def test_add_auto_starts_daemon_records_route_and_persists(armed):
    home, spawned = armed
    first = _call("add", at="+30m", note="check email")
    assert first["ok"] is True and first["item"]["id"].startswith("hb-")
    assert first["daemon"]["state"] == "running" and len(spawned) == 1
    assert spool.read_desired(hb.watcher_dir(home)) == "running"
    route = spool.read_route(hb.watcher_dir(home))
    assert (route["session_key"], route["platform"], route["chat_id"]) == (
        ROUTE["session_key"], "telegram", "123")
    assert "token" not in json.dumps(route).lower()
    assert hb.schedule_path(home).is_file()

    second = _call("add", at="+10m", note="earlier")
    assert second["ok"] is True and len(spawned) == 1, "a running daemon is not spawned twice"
    listed = _call("list")
    assert [item["note"] for item in listed["pending"]] == ["earlier", "check email"]
    assert listed["daemon"]["state"] == "running" and listed["quiet"] in (True, False)


def test_update_remove_and_unknown_ids(armed):
    home, _ = armed
    added = _call("add", at="+30m", note="first")
    item_id = added["item"]["id"]
    updated = _call("update", id=item_id, at="+2h", note="second", repeat="hourly", ignore_quiet=True)
    assert updated["ok"] is True
    assert (updated["item"]["note"], updated["item"]["repeat"], updated["item"]["ignore_quiet"]) == (
        "second", "hourly", True)
    assert _call("update", id="hb-nope", note="x")["ok"] is False
    removed = _call("remove", id=item_id)
    assert removed["ok"] is True and removed["pending"] == []
    assert _call("remove", id=item_id)["ok"] is False


def test_add_rolls_back_when_the_session_cannot_be_woken(armed, monkeypatch):
    home, spawned = armed
    monkeypatch.setattr(watcher_tool, "_delivery_refusal", lambda: "no idle loop here")
    refused = _call("add", at="+10m", note="nope")
    assert refused["ok"] is False and "no idle loop" in refused["error"]
    assert hb.list_items(home) == [] and not spawned


def test_start_status_stop_and_status_again(armed):
    home, spawned = armed
    started = _call("start")
    assert started["ok"] is True and started["state"] == "running" and len(spawned) == 1
    live = _call("status")
    assert (live["state"], live["pid"]) == ("running", spawned[0].pid)
    stopped = _call("stop")
    assert (stopped["ok"], stopped["state"], stopped["was_running"]) == (True, "stopped", True)
    assert spawned[0].wait(timeout=10) == 0, "the daemon exits on SIGTERM"
    assert _call("status")["state"] == "stopped"
    assert spool.read_desired(hb.watcher_dir(home)) == "stopped"
    assert _call("stop")["was_running"] is False


def test_tool_is_registered_and_main_only_not_subagent():
    from agent.subagents import toolsets as child_toolsets

    entry = registry.get_entry("heartbeat")
    assert entry is not None and entry.toolset == "heartbeat"
    assert registry.get_schema("heartbeat")["parameters"]["required"] == ["action"]
    assert "heartbeat" in resolve_toolset("hermes-telegram", include_registry=False)
    assert "heartbeat" in resolve_toolset("heartbeat", include_registry=False)
    assert "heartbeat" in child_toolsets.DELEGATE_BLOCKED_TOOLS
    assert "heartbeat" in child_toolsets._blocked_toolsets_for_role("worker")


# ── restart restore ────────────────────────────────────────────────────────────

def test_restore_brings_back_desired_running_daemon_on_saved_route(tmp_path, monkeypatch):
    home = tmp_path
    directory = hb.watcher_dir(home)
    spool.write_route(directory, ROUTE)
    spool.write_status(directory, kind="heartbeat", pid=999_999_999, pid_start=1.0, state="running",
                       heartbeat_at=time.time(), started_at=time.time())
    spool.write_desired(directory, "running", "heartbeat")
    spawned = []

    def fake_spawn(spawn_home):
        spool.write_status(directory, kind="heartbeat", pid=os.getpid(),
                           pid_start=spool.process_start(os.getpid()), state="running",
                           heartbeat_at=time.time(), started_at=time.time())
        spawned.append(spawn_home)
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    monkeypatch.setattr(heartbeat_tool, "_spawn_daemon", fake_spawn)
    monkeypatch.setattr(watcher_tool, "_spawn_daemon", lambda *a, **k: pytest.fail("watcher adapter path used"))

    results = watcher_tool.restore_watchers(home, config={})

    assert [(r["kind"], r["outcome"]) for r in results] == [("heartbeat", "restored")]
    assert len(spawned) == 1 and spool.read_route(directory) == ROUTE
    assert spool.read_desired(directory) == "running"


def test_restore_skips_stopped_and_alive_daemons(tmp_path, monkeypatch):
    home = tmp_path
    directory = hb.watcher_dir(home)
    spool.write_desired(directory, "stopped", "heartbeat")
    spawned = []
    monkeypatch.setattr(heartbeat_tool, "_spawn_daemon", lambda h: spawned.append(h))
    assert watcher_tool.restore_watchers(home, config={})[0]["outcome"] == "skipped"

    spool.write_desired(directory, "running", "heartbeat")
    spool.write_status(directory, kind="heartbeat", pid=os.getpid(),
                       pid_start=spool.process_start(os.getpid()), state="running",
                       heartbeat_at=time.time(), started_at=time.time())
    results = watcher_tool.restore_watchers(home, config={})
    assert results[0]["outcome"] == "running" and not spawned


# ── real daemon loop / process ─────────────────────────────────────────────────

def test_daemon_loop_runs_once_then_stops(tmp_path):
    now = _shanghai(15, 0)
    spool.write_route(hb.watcher_dir(tmp_path), ROUTE)
    hb.add_item(tmp_path, at=hb.format_at(now - 1), note="loop wake", now=now)
    daemon = hb.HeartbeatDaemon(tmp_path, tick=0.02, clock=lambda: now)
    thread = threading.Thread(target=daemon.run)
    thread.start()
    deadline = time.time() + 5
    while time.time() < deadline:
        events_path = hb.watcher_dir(tmp_path) / "events.jsonl"
        if events_path.exists() and events_path.stat().st_size > 0:
            break
        time.sleep(0.02)
    daemon.request_stop()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert daemon.counters["fired"] == 1
    status = spool.read_status(hb.watcher_dir(tmp_path))
    assert status["state"] == "stopped"
    records, _ = spool.read_events(hb.watcher_dir(tmp_path) / "events.jsonl", 0)
    assert [r["note"] for r in records] == ["loop wake"]


def test_real_daemon_process_starts_fires_and_stops(tmp_path, monkeypatch):
    from tests.tools.watcher_fakes import stub_gateway_intent_probe

    stub_gateway_intent_probe(monkeypatch)
    monkeypatch.setenv("HEARTBEAT_TICK_S", "0.05")
    spool.write_route(hb.watcher_dir(tmp_path), ROUTE)
    hb.add_item(tmp_path, at=hb.format_at(time.time() - 5), note="real wake", ignore_quiet=True)
    process = heartbeat_tool._spawn_daemon(tmp_path)
    try:
        deadline = time.time() + 5
        live = {"state": "not_started"}
        while time.time() < deadline:
            live = watcher_tool._liveness(hb.watcher_dir(tmp_path))
            if live["state"] == "running":
                break
            time.sleep(0.05)
        assert live["state"] == "running", "real heartbeat.py daemon writes a running status"
        events_path = hb.watcher_dir(tmp_path) / "events.jsonl"
        while time.time() < deadline and not (events_path.exists() and events_path.stat().st_size > 0):
            time.sleep(0.05)
        records, _ = spool.read_events(events_path, 0)
        assert [r["note"] for r in records] == ["real wake"]
        stopped = heartbeat_tool._stop(tmp_path)
        assert stopped["ok"] is True and stopped["was_running"] is True
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
