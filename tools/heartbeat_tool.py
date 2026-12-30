"""The ``heartbeat`` model tool: zero-token self-wakeups and a persisted pending list.

``heartbeat`` replaces the old LLM-driven proactive/autonomous behaviour with a tiny resident host
process (``tools/watchers/heartbeat.py``). The model manages a pending list (add / update / remove /
list) and may start / stop / inspect the daemon; the daemon itself polls the schedule every 10 s
without calling a model, fires due items through the existing watcher spool so the main session is
woken with one ``[HEARTBEAT] {"id": ..., "at": ..., "note": ...}`` line, honours the 01:00-06:00
quiet window, rolls repeating items, sends a one-shot mid-conversation ``chat-pause`` nudge 10-25 min
after the assistant's last real reply, and an ``idle-fallback`` wake after 2 h without recent chat or
wake activity.

【中文说明】
职责：``heartbeat`` 模型工具——增删改查待办、显式启停/查看常驻调度进程。
- 待办持久化在 ``<HERMES_HOME>/heartbeat/schedule.json``（逻辑在 ``tools/watchers/heartbeat.py``）。
- daemon 的状态目录沿用 watcher 约定 ``<HERMES_HOME>/watchers/heartbeat/``（route.json /
  desired.json / status.json / events.jsonl），因此 spool 投递和 gateway 重启恢复都复用现有链路。
- ``add`` 时若 daemon 尚未运行，会按当前会话路由自动拉起并写入 desired=running；路由只含会话标识，
  不含任何凭据。
- 本文件只做工具入口、参数校验与进程管理；时间解析、静默段、重复滚动、空列表兜底都在
  ``watchers/heartbeat.py``，重启恢复入口是 ``restore_heartbeat``（由 ``watcher_tool.restore_watchers``
  在 gateway 启动时调用）。
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tools import watcher_tool
from tools.registry import registry
from tools.watchers import heartbeat as hb
from tools.watchers import spool

HEARTBEAT_KIND = hb.HEARTBEAT_KIND

HEARTBEAT_SCHEMA: dict[str, Any] = {
    "name": "heartbeat",
    "description": (
        "Your zero-token personal clock: keep a persisted pending list of self-wakeups and let a "
        "resident daemon wake this session with one line, [HEARTBEAT] {\"id\":..., \"at\":..., \"note\":...}, "
        "when an item is due. add/update/remove/list manage the schedule; start/stop/status control the "
        "daemon (add starts it automatically on this session's route). Times are ISO-8601 or relative "
        "like '+30m' / '+2h' in Asia/Shanghai. repeat is none, hourly or daily. Local 01:00-06:00 is "
        "quiet: due items wait until 06:00 unless ignore_quiet is true. A one-shot chat-pause wake "
        "may arrive 10-25 min after your last real reply when the user has gone quiet mid-conversation "
        "(never while working or during quiet hours). After 2 h without recent chat or wake activity, "
        "the daemon sends one lightweight idle-fallback wake so you can decide whether to message, "
        "plan, or stay [SILENT]."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "update", "remove", "list", "start", "stop", "status"],
                "description": "add a wakeup item, update or remove one by id, list pending items and "
                               "daemon state, or explicitly start / stop / inspect the daemon.",
            },
            "id": {
                "type": "string",
                "description": "update/remove only: the pending item's id (from add or list).",
            },
            "at": {
                "type": "string",
                "description": "add/update: when to wake, as ISO-8601 (e.g. '2026-12-28T15:30:00+08:00') "
                               "or a relative time like '+30m', '+2h', '+1h30m' in Asia/Shanghai.",
            },
            "note": {
                "type": "string",
                "description": "add/update: what to remind yourself to do when the wake arrives.",
            },
            "repeat": {
                "type": "string",
                "enum": ["none", "hourly", "daily"],
                "description": "add/update: 'none' (one-shot, default), 'hourly' or 'daily' (rolls forward "
                               "to the next future occurrence after each wake).",
            },
            "ignore_quiet": {
                "type": "boolean",
                "description": "add/update: if true, this item may wake even during the 01:00-06:00 quiet "
                               "window (default false: due items wait until 06:00).",
            },
        },
        "required": ["action"],
        "additionalProperties": False,
    },
}


def _result(**fields: Any) -> str:
    """工具返回值统一为一个紧凑 JSON 对象（保留非 ASCII 字符）。"""
    return json.dumps(fields, ensure_ascii=False)


def _refusal(text: str, **fields: Any) -> str:
    """统一格式的拒绝结果：ok=False，error 为给模型看的原因。"""
    return _result(ok=False, error=text, **fields)


def _home() -> Path:
    """当前进程的 hermes home（与 watcher 状态目录、gateway 启动恢复使用同一根目录）。"""
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home())


def _delivery_refusal() -> str | None:
    """当前会话无法接收唤醒时的拒绝原因；复用 watcher 的同一套会话检查。

    中文：包一层便于测试替换，同时仍走 watcher_tool 的生产判定（worker/委派/无空闲循环等）。
    """
    return watcher_tool._delivery_refusal()


def _session_route() -> dict[str, Any]:
    """当前会话路由（只含会话标识）；复用 watcher 的提取逻辑。"""
    return watcher_tool._session_route()


def _liveness(directory: Path) -> dict[str, Any]:
    """用进程表校正 watcher 状态文件；复用 watcher_tool 的存活判定。"""
    return watcher_tool._liveness(directory)


def _spawn_daemon(home: Path) -> subprocess.Popen:
    """Start the heartbeat daemon detached on *home*; stderr goes to watchers/heartbeat/daemon.log.

    中文：以独立会话启动 ``tools/watchers/heartbeat.py --home <home>``。stdout 丢弃、stderr 追加到
    ``watchers/heartbeat/daemon.log``；状态目录与 heartbeat 目录在打开日志前创建，避免全新 home
    上因目录不存在而抛 FileNotFoundError。Popen 记入 watcher_tool._SPAWNED，liveness 检查时顺带回收僵尸。
    """
    root = Path(__file__).resolve().parents[1]
    directory = hb.watcher_dir(home)
    directory.mkdir(parents=True, exist_ok=True)
    hb.schedule_path(home).parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(root / "tools" / "watchers" / "heartbeat.py"), "--home", str(home)]
    env = watcher_tool._daemon_env()
    with open(directory / "daemon.log", "ab") as log:
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
            cwd=str(root), env=env, start_new_session=True, close_fds=True,
        )
    watcher_tool._SPAWNED[str(directory)] = process
    return process


def _summary(home: Path) -> dict[str, Any]:
    """Compact daemon + schedule summary for tool results (state, pid, pending count, quiet flag).

    中文：汇总给模型看的守护状态：liveness 校正后的 state、pid、运行时长、最近心跳、pending 数、
    上次唤醒时间、当前是否静默段、计数器与最近错误。不含任何凭据或待办正文。
    """
    live = _liveness(hb.watcher_dir(home))
    status = live["status"]
    schedule = hb.load_schedule(home)
    last_wake = float(schedule.get("last_wake_at") or 0.0)
    beat = status.get("heartbeat_at")
    return {
        "state": live["state"],
        "pid": status.get("pid"),
        "uptime_s": int(time.time() - status["started_at"]) if status.get("started_at") else None,
        "last_heartbeat_ago_s": round(time.time() - beat, 1) if isinstance(beat, (int, float)) else None,
        "pending_count": len(schedule["pending"]),
        "last_wake_at": last_wake or None,
        "last_wake_at_iso": hb.format_at(last_wake) if last_wake else None,
        "quiet": hb.in_quiet_hours(time.time()),
        "counters": status.get("counters") or {},
        "last_error": status.get("last_error"),
    }


def _start(home: Path, *, route: dict[str, Any] | None = None, check_delivery: bool = True) -> dict[str, Any]:
    """Start the daemon if it is not alive; record desired=running and (for a fresh start) the route.

    中文：启动守护进程。步骤：
    - ``route`` 为空且 ``check_delivery`` 为真（模型在本会话里调用）：先检查当前会话能否接收唤醒，
      再取当前会话路由；
    - 进程已存活（running/stale）：只写 desired=running，不重复拉起、不改写已有路由；
    - 否则写入路由、拉起 daemon，最多等 START_WAIT_S 直到状态为 running 且 pid 匹配新进程，
      再写 desired=running。gateway 重启恢复时传原路由并跳过会话检查（``check_delivery=False``）。
    返回紧凑 dict（ok / error / 摘要），由调用方转成 JSON。
    """
    if route is None and check_delivery:
        refusal = _delivery_refusal()
        if refusal:
            return {"ok": False, "error": refusal}
        route = _session_route()
    directory = hb.watcher_dir(home)
    live = _liveness(directory)
    if live["state"] in ("running", "stale"):
        spool.write_desired(directory, spool.DESIRED_RUNNING, HEARTBEAT_KIND)
        return {"ok": True, "action": "start", "already_running": True, **_summary(home)}
    if route is not None:
        spool.write_route(directory, route)
    try:
        process = _spawn_daemon(home)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"Could not start the heartbeat daemon: {type(exc).__name__}"}
    deadline = time.monotonic() + watcher_tool.START_WAIT_S
    while time.monotonic() < deadline:
        live = _liveness(directory)
        if live["state"] == "running" and live["status"].get("pid") == process.pid:
            spool.write_desired(directory, spool.DESIRED_RUNNING, HEARTBEAT_KIND)
            return {"ok": True, "action": "start", **_summary(home)}
        if process.poll() is not None:
            break
        time.sleep(0.1)
    tail = ""
    try:
        with open(directory / "daemon.log", "rb") as handle:
            tail = handle.read()[-400:].decode("utf-8", "replace").strip()
    except OSError:
        pass
    return {"ok": False, "error": "The heartbeat daemon did not start.",
            "exit_code": process.poll(), "log_tail": tail}


def _stop(home: Path) -> dict[str, Any]:
    """Stop the daemon (SIGTERM, then SIGKILL after STOP_WAIT_S) and record desired=stopped.

    中文：停止守护进程并写 desired=stopped，gateway 下次启动就不会再自动拉起它；
    本来就没在运行时只纠正状态文件与期望状态，不发信号。
    """
    directory = hb.watcher_dir(home)
    live = _liveness(directory)
    if live["state"] not in ("running", "stale"):
        spool.write_status(directory, state="stopped")
        spool.write_desired(directory, spool.DESIRED_STOPPED, HEARTBEAT_KIND)
        return {"ok": True, "action": "stop", "state": "stopped", "was_running": False}
    status = spool.read_status(directory)
    try:
        pid, pid_start = int(status["pid"]), status.get("pid_start")
    except (KeyError, TypeError, ValueError):
        spool.write_status(directory, state="stopped")
        spool.write_desired(directory, spool.DESIRED_STOPPED, HEARTBEAT_KIND)
        return {"ok": True, "action": "stop", "state": "stopped", "was_running": False}
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError as exc:
        return {"ok": False, "error": f"Could not stop the heartbeat daemon: {type(exc).__name__}"}
    how = "stopped"
    deadline = time.monotonic() + watcher_tool.STOP_WAIT_S
    while time.monotonic() < deadline and spool.process_alive(pid, pid_start):
        time.sleep(0.1)
    if spool.process_alive(pid, pid_start):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        how = "killed"
    spool.write_status(directory, state="stopped", stop_reason=f"heartbeat stop ({how})")
    spool.write_desired(directory, spool.DESIRED_STOPPED, HEARTBEAT_KIND)
    return {"ok": True, "action": "stop", "state": "stopped", "was_running": True, "by": how}


def restore_heartbeat(home: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Restore the heartbeat daemon after a gateway restart (called by ``restore_watchers``).

    Outcomes mirror the watcher restore: ``skipped`` (desired is not running / never asked for),
    ``running`` (already alive, never a second daemon), ``restored`` (spawned on the saved route),
    ``adopted`` (alive before desired.json existed) and ``failed`` (error text only).

    中文：gateway 启动时由 ``watcher_tool.restore_watchers`` 对 ``watchers/heartbeat`` 目录调用。
    - desired != running：skipped（若没有 desired.json 但进程活着，则补记 running → adopted）；
    - desired == running 且进程还活着：running，不重复拉起；
    - 否则按 route.json 里保存的原路由重新拉起（跳过“当前会话能否接收”的检查），成功后 restored。
    单个失败只返回 failed 结果，绝不抛出。
    """
    directory = hb.watcher_dir(home)
    live = _liveness(directory)
    pid = live["status"].get("pid")
    if spool.read_desired(directory) != spool.DESIRED_RUNNING:
        if not (directory / "desired.json").exists() and live["state"] == "running":
            spool.write_desired(directory, spool.DESIRED_RUNNING, HEARTBEAT_KIND)
            return {"kind": HEARTBEAT_KIND, "outcome": "adopted", "pid": pid}
        return {"kind": HEARTBEAT_KIND, "outcome": "skipped", "pid": pid}
    if live["state"] in ("running", "stale"):
        return {"kind": HEARTBEAT_KIND, "outcome": "running", "pid": pid}
    started = _start(Path(home), route=spool.read_route(directory), check_delivery=False)
    if started.get("ok"):
        return {"kind": HEARTBEAT_KIND, "outcome": "restored", "pid": started.get("pid")}
    return {"kind": HEARTBEAT_KIND, "outcome": "failed",
            "error": str(started.get("error") or "the heartbeat daemon did not start")}


def _add(home: Path, at: Any, note: Any, repeat: Any, ignore_quiet: Any) -> str:
    """action='add': persist the item, then auto-start the daemon on this session's route.

    中文：先写入待办，再确保 daemon 运行；拉起失败（例如当前会话不能接收唤醒）时回滚刚加的条目，
    返回拒绝结果，避免留下一条永远不会触发的待办。
    """
    item = hb.add_item(home, at=at, note=note, repeat=repeat, ignore_quiet=bool(ignore_quiet))
    started = _start(home)
    if not started.get("ok"):
        hb.remove_item(home, item["id"])
        return _refusal(str(started.get("error") or "could not start the heartbeat daemon"))
    return _result(ok=True, action="add", item=item, pending=hb.list_items(home), daemon=_summary(home))


def heartbeat(action: str = "list", id: Any = None, at: Any = None, note: Any = None,
              repeat: Any = None, ignore_quiet: Any = None, **kwargs: Any) -> str:
    """``heartbeat(action='add'|'update'|'remove'|'list'|'start'|'stop'|'status', ...)`` -> JSON.

    中文：工具入口。规范化 action 并分发；参数错误（坏时间、未知 repeat、缺 id、找不到条目）
    和文件系统错误统一转成 ``ok=False`` 的拒绝结果，不把异常抛给模型。
    """
    action = str(action or "list").strip().lower()
    if action not in ("add", "update", "remove", "list", "start", "stop", "status"):
        return _refusal(f"Unknown action '{action}'. Use add, update, remove, list, start, stop, or status.")
    try:
        home = _home()
        if action == "add":
            return _add(home, at, note, repeat, ignore_quiet)
        if action == "update":
            item = hb.update_item(home, id, at=at, note=note, repeat=repeat, ignore_quiet=ignore_quiet)
            if item is None:
                return _refusal(f"No pending heartbeat with id '{id}'.", action="update")
            return _result(ok=True, action="update", item=item, pending=hb.list_items(home))
        if action == "remove":
            removed = hb.remove_item(home, id)
            if removed is None:
                return _refusal(f"No pending heartbeat with id '{id}'.", action="remove")
            return _result(ok=True, action="remove", removed=removed["id"], pending=hb.list_items(home))
        if action == "list":
            return _result(ok=True, action="list", pending=hb.list_items(home), daemon=_summary(home),
                           quiet=hb.in_quiet_hours(time.time()))
        if action == "start":
            return _result(**{**_start(home), "action": "start"})
        if action == "stop":
            return _result(**_stop(home))
        return _result(ok=True, action="status", **_summary(home))
    except (ValueError, OSError) as exc:
        return _refusal(str(exc), action=action)


registry.register(
    name="heartbeat",
    toolset="heartbeat",
    schema=HEARTBEAT_SCHEMA,
    handler=lambda args, **kw: heartbeat(
        action=args.get("action"), id=args.get("id"), at=args.get("at"), note=args.get("note"),
        repeat=args.get("repeat"), ignore_quiet=args.get("ignore_quiet"),
    ),
    emoji="⏰",
)
