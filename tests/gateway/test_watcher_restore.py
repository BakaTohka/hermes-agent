"""The gateway brings back, at boot, the watcher daemons a restart killed (``gateway/run_watcher_restore.py``).

``gateway.run`` is imported at collection, as the other wiring tests do: importing it inside a test trips
the suite's hermes-home I/O guard (its bootstrap reads the install manifest).

``_start_finish_wiring`` spawns ``restore_watcher_daemons`` as a supervised one-shot task, so boot is never
held up by a slow or failing start; the pass itself is ``tools.watcher_tool.restore_watchers`` (tested with
real child processes in ``tests/tools/test_watcher_tool.py``). Here the daemon is a stand-in that only writes
a status file.
"""

import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import gateway.run as gateway_run
from tools import watcher_tool
from tools.watchers import spool


def _wanted_running(home: Path, kind: str = "tohka") -> Path:
    """A kind the user left running, whose daemon is gone (what a restart leaves behind)."""
    directory = spool.state_dir(home, kind)
    spool.write_route(directory, {"session_key": "agent:main:telegram:dm:1:1", "platform": "telegram", "chat_id": "1"})
    spool.write_status(directory, kind=kind, pid=999_999_999, pid_start=1.0, state="running",
                       heartbeat_at=time.time(), started_at=time.time())
    spool.write_desired(directory, "running", kind)
    return directory


@pytest.fixture
def stand_in_daemon(tmp_path, monkeypatch):
    """The home is a temp dir; starting a daemon only writes a status line for THIS process."""
    import hermes_constants

    started = []

    def fake_spawn(kind, directory, server_url, token):
        spool.write_status(directory, kind=kind, pid=os.getpid(), pid_start=spool.process_start(os.getpid()),
                           state="running", heartbeat_at=time.time(), started_at=time.time())
        started.append(kind)
        return SimpleNamespace(pid=os.getpid(), poll=lambda: None)

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(watcher_tool, "_spawn_daemon", fake_spawn)
    return tmp_path, started


def test_boot_spawns_the_restore_as_a_supervised_one_shot_task(monkeypatch):
    """启动收尾阶段把恢复派成一个受监督、不重启的后台任务，不 await 它：拉起得慢也不拖住启动。"""
    from gateway.run_watcher_restore import restore_watcher_daemons

    async def noop(*_args, **_kwargs):
        return None

    spawned = []
    monkeypatch.setattr("gateway.shutdown_flush.recover_gateway_pending", lambda runner: 0)
    monkeypatch.setattr(gateway_run, "_restart_notification_pending", lambda: False)
    monkeypatch.setattr(gateway_run, "_planned_restart_notification_pending", lambda: False)
    runner = SimpleNamespace(
        _start_post_connect_services=noop, _await_startup_boot_sends=noop, _schedule_resume_pending_sessions=lambda: None,
        _finish_startup_restore=noop, _send_session_db_warning_notifications=noop,
        _spawn_supervised=lambda factory, name, **kwargs: spawned.append((factory, name, kwargs)),
    )
    asyncio.run(gateway_run.GatewayRunner._start_finish_wiring(runner, 0))

    assert spawned == [(restore_watcher_daemons, "watcher_restore", {"restart": False})]


@pytest.mark.asyncio
async def test_a_watcher_the_user_left_running_is_brought_back_and_logged(stand_in_daemon, caplog):
    home, started = stand_in_daemon
    _wanted_running(home)
    spool.write_desired(spool.state_dir(home, "nope"), "running", "nope")  # no adapter for this kind

    with caplog.at_level(logging.INFO, logger="gateway.run"):
        await asyncio.wait_for(_restore(), 10)

    assert started == ["tohka"], "only the kind that can start is started, once"
    assert spool.read_status(spool.state_dir(home, "tohka"))["pid"] == os.getpid()
    text = caplog.text
    assert "Restored watcher tohka" in text and "Could not restore watcher nope" in text
    assert "agent:main:telegram:dm:1:1" not in text, "the log holds the kind and the outcome, never a route"


@pytest.mark.asyncio
async def test_the_restore_runs_off_the_loop_and_a_crash_only_logs(stand_in_daemon, monkeypatch, caplog):
    """扫描在工作线程里执行（不占事件循环）；restore_watchers 自身抛异常时只记一条告警，不向启动流程传播。"""
    import hermes_constants
    from gateway import run_watcher_restore

    threads, homes = [], []

    def crashing_restore(home):
        threads.append(threading.current_thread().name)
        homes.append(home)
        raise RuntimeError("state directory vanished")

    monkeypatch.setattr(watcher_tool, "restore_watchers", crashing_restore)
    with caplog.at_level(logging.WARNING, logger="gateway.run"):
        await asyncio.wait_for(run_watcher_restore.restore_watcher_daemons(), 10)

    assert threads and threads[0] != threading.current_thread().name
    assert homes == [hermes_constants.get_hermes_home()]
    assert "Watcher restore failed" in caplog.text


@pytest.mark.asyncio
async def test_nothing_to_restore_is_quiet(stand_in_daemon, caplog):
    home, started = stand_in_daemon
    spool.write_desired(spool.state_dir(home, "tohka"), "stopped", "tohka")
    with caplog.at_level(logging.INFO, logger="gateway.run"):
        await asyncio.wait_for(_restore(), 10)
    assert started == [] and caplog.text == ""


async def _restore():
    from gateway.run_watcher_restore import restore_watcher_daemons

    await restore_watcher_daemons()
