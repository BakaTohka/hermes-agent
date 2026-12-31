"""The ``watcher`` model tool: run, stop and ask about a zero-token always-on channel listener.

``watcher`` is the light alternative to keeping a ``delegate_task`` subagent alive as a watcher.
It starts ONE resident host process (``tools/watchers/daemon.py``) that blocks on a live
channel with no model call, answers what needs no main-session memory itself, and reports
everything else to the main session as a single ``[WATCHER <kind>] {...}`` line through the
gateway's notification queue. There is nothing to resume afterwards: the listener never ended.

【中文说明】
职责：``watcher`` 模型工具——启动、停止、查询一个“零 token”的常驻频道监听器。
- 它是“用 delegate_task 子代理当监听器”的轻量替代：只起一个常驻宿主机进程（``tools/watchers/daemon.py``），
  阻塞等待频道事件，期间不调用模型。
- 不需要主会话记忆的事件由 daemon 自己应答；其余事件经 gateway 的通知队列，以一行
  ``[WATCHER <kind>] {...}`` 唤醒主会话。
- 监听器不会结束，所以没有需要 resume 的东西。本文件只做进程管理与工具入口：
  判定逻辑在 ``watchers/reflex.py``，文件交换在 ``watchers/spool.py``。
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import sysconfig
import time
from pathlib import Path
from typing import Any

from tools.registry import registry

# 启动后等待 daemon 报告 running 的最长时间 / stop 时等待其退出的最长时间 / 心跳超过该秒数判为 stale。
START_WAIT_S = 5.0
STOP_WAIT_S = 5.0
HEARTBEAT_STALE_S = 90.0
# action="history" 读取群聊记录的默认条数与上限（条）。
HISTORY_DEFAULT_LIMIT = 15
HISTORY_MAX_LIMIT = 30
# action="inspect" 拉取的原图落盘目录：固定 scratch，方便十香直接拿返回的 path 调 vision_analyze。
INSPECT_DIR = Path("/root/.hermes/cache/scratch")

WATCHER_SCHEMA: dict[str, Any] = {
    "name": "watcher",
    "description": (
        "Run a zero-token always-on watcher for a live channel like the desktop avatar. "
        "It is a resident daemon, not a subagent: it answers simple touches and greetings itself "
        "and wakes you with one line, [WATCHER <kind>] {...}, for anything that needs your memory "
        "or tools. Nothing to resume: the listener stays up until stopped. "
        "With action='send' and kind='qq' it posts one message to a QQ group or a QQ private chat. "
        "With action='history' and kind='qq' it reads the recent messages of a QQ group. "
        "With action='inspect' and kind='tohka' it downloads the original watch frame (target is a "
        "frame_id or the full inspect_api URL) to local scratch and returns its path for vision_analyze."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "status", "send", "history", "inspect"],
                "description": "start the listener (returns at once; starting a running one changes nothing), "
                               "stop it, report whether it is up, send one message on QQ, read recent QQ "
                               "group messages (kind='qq' only), or fetch the original watch frame to local "
                               "scratch (kind='tohka' only).",
            },
            "kind": {
                "type": "string",
                "enum": ["tohka", "qq"],
                "description": "The channel. 'tohka': the desktop avatar listener. 'qq': QQ over OneBot 11 "
                               "(whitelisted groups and private chats), listening with start/status/stop and "
                               "speaking with send.",
            },
            "target": {
                "type": "string",
                "description": "send only: where the message goes. A group number or 'group:<id>' posts to that "
                               "QQ group (it must be in the group whitelist); 'private:<qq>' or 'user:<qq>' sends a "
                               "direct message. Leave it out for a group only when the whitelist holds exactly one group. "
                               "history only: the QQ group number or 'group:<id>'. "
                               "inspect only: the frame_id (e.g. '2f99a9ef312449ff') or the full inspect_api URL "
                               "(e.g. 'http://100.100.39.39:8000/api/watch/frame/2f99a9ef312449ff').",
            },
            "text": {
                "type": "string",
                "description": "send only: the message body as plain text. Required unless segments is given.",
            },
            "segments": {
                "type": "array",
                "items": {"type": "object"},
                "description": "send only: OneBot 11 message segments, e.g. [{\"type\": \"at\", \"data\": {\"qq\": \"...\"}}, "
                               "{\"type\": \"reply\", \"data\": {\"id\": \"...\"}}, {\"type\": \"image\", \"data\": {\"file\": \"...\"}}]. "
                               "Sent as the message array; text, when also given, is appended as a final text segment.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 30,
                "description": "history only: how many recent group messages to return (default 15, max 30).",
            },
        },
        "required": ["action", "kind"],
        "additionalProperties": False,
    },
}

# 在没有 gateway 通知循环的会话里（一次性运行、托管 agent、Kanban、worker 进程）收不到上报，统一用此理由拒绝。
_REFUSED_HOSTED = (
    "watcher is unavailable in this session: it needs the gateway's notification loop to deliver "
    "its reports (a one-shot run, a hosted agent, a Kanban or worker process has none)."
)


def _result(**fields: Any) -> str:
    """工具返回值统一为一个紧凑 JSON 对象（保留非 ASCII 字符）。"""
    return json.dumps(fields, ensure_ascii=False)


def _refusal(text: str, **fields: Any) -> str:
    """统一格式的拒绝结果：ok=False，error 为给模型看的原因。"""
    return _result(ok=False, error=text, **fields)


def _config() -> dict[str, Any]:
    """读取当前配置；延迟导入，避免模块加载期就依赖配置模块。"""
    from hermes_cli.config import load_config
    return load_config()


def _session_route() -> dict[str, Any]:
    """Who the daemon's reports wake: this session's route, as a background process's own
    notification carries it. Session identifiers only; nothing here is a credential.

    中文：即“daemon 的上报要唤醒谁”。字段与后台进程自身通知携带的路由一致，只含会话标识，
    不含任何凭据；started_at 为调用 start 的时刻。
    """
    from gateway.session_context import get_session_env

    def env(name: str) -> str:
        return str(get_session_env(name, "") or "")

    return {
        "session_key": env("HERMES_SESSION_KEY"),
        "parent_session_id": env("HERMES_SESSION_ID"),
        "platform": env("HERMES_SESSION_PLATFORM"),
        "chat_id": env("HERMES_SESSION_CHAT_ID"),
        "chat_type": env("HERMES_SESSION_CHAT_TYPE"),
        "user_id": env("HERMES_SESSION_USER_ID"),
        "user_name": env("HERMES_SESSION_USER_NAME"),
        "thread_id": env("HERMES_SESSION_THREAD_ID"),
        "started_at": time.time(),
    }


def _delivery_refusal() -> str | None:
    """Why this session cannot receive a watcher's report, or None when it can.

    中文：返回当前会话无法接收 watcher 上报的原因，可以接收则返回 None。判定顺序：
    worker 进程或托管环境 -> 委派子代理上下文 -> 不支持异步投递 -> 不在 gateway 进程内
    （没有空闲循环来投递）。最后一项的判断模块导入失败时不拦截（拿不到依据就不误拒）。
    """
    from agent.delegation_context import is_delegated_child_context
    from agent.runtime_session_store import is_worker_process
    from gateway.session_context import async_delivery_supported
    from terminal_backends.hosted_scope import hosted_scope

    if is_worker_process() or hosted_scope() is not None:
        return _REFUSED_HOSTED
    if is_delegated_child_context():
        return "Start a watcher from the main session, not from a delegated subagent."
    if not async_delivery_supported():
        return _REFUSED_HOSTED
    try:
        from agent.subagents.auto_resume import _scheduler_runs
        if not _scheduler_runs():
            return ("This session is not served by the gateway process, so no idle loop would deliver "
                    "a watcher's report to it.")
    except Exception:
        return None
    return None


def _expand(value: str) -> str:
    """``${NAME}`` references replaced from this process's environment.

    中文：把 ``${NAME}`` 用本进程的环境变量替换；未定义的变量替换为空串。
    """
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.environ.get(m.group(1), ""), value)


def channel_token(config: dict[str, Any], kind: str) -> str:
    """The channel's bearer token for its daemon: the ``TOHKA_MCP_TOKEN`` environment variable, else
    the token inside the ``Authorization`` header of the channel's MCP server entry. Kept for the
    the daemon's environment only: never returned, logged or written anywhere.

    中文：取频道 daemon 用的 bearer token——优先环境变量 TOHKA_MCP_TOKEN，否则取 MCP 条目
    Authorization 头里 Bearer 之后的部分。只放进 daemon 的环境变量，绝不返回、记日志或落盘。
    """
    if kind == "tohka":
        if os.environ.get("TOHKA_MCP_TOKEN", "").strip():
            return os.environ["TOHKA_MCP_TOKEN"].strip()
        headers = ((config.get("mcp_servers") or {}).get("tohka") or {}).get("headers") or {}
        auth = re.sub(r"^Bearer\s+", "", _expand(str(headers.get("Authorization") or headers.get("authorization") or "")).strip(),
                      flags=re.IGNORECASE)
        return "" if auth.lower() == "bearer" else auth.strip()  # an unexpanded ${VAR} leaves the scheme alone
    return ""


def _server_url(config: dict[str, Any]) -> str:
    """tohka 后端地址：优先环境变量 TOHKA_SERVER_URL，否则用 MCP 条目的 url 去掉结尾的 /mcp。"""
    if os.environ.get("TOHKA_SERVER_URL", "").strip():
        return os.environ["TOHKA_SERVER_URL"].strip()
    from tools.watchers.tohka import server_url_from_mcp
    url = str(((config.get("mcp_servers") or {}).get("tohka") or {}).get("url") or "")
    return server_url_from_mcp(_expand(url))


def _daemon_env() -> dict[str, str]:
    """The daemon runs with this process's import path: the checkout and the site-packages its
    interpreter loaded its dependencies from (the checkout's launcher is isolated, so a plain
    interpreter would find neither). The standard library is left to the interpreter.

    中文：daemon 复用本进程的导入路径——仓库根目录，加上本解释器实际加载依赖的 site-packages
    （检出目录的启动器是隔离的，普通解释器两者都找不到）。标准库交给解释器自己。
    """
    root = Path(__file__).resolve().parents[1]
    own = {str(Path(p).resolve()) for p in sysconfig.get_paths().values() if p}
    entries = [str(root)] + [p for p in sys.path if p and os.path.isdir(p)
                             and p != str(root) and str(Path(p).resolve()) not in own and "site-packages" in p]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(entries))
    return env


def _spawn_daemon(kind: str, directory: Path, server_url: str, token: str) -> subprocess.Popen:
    """以独立会话启动 daemon 子进程，并把 Popen 对象记入 _SPAWNED 以便回收。

    stdout 丢弃、stderr 追加到 daemon.log；token 只经环境变量传递，为空时还要从继承的
    环境里摘掉旧值，避免 daemon 误用宿主机上的 token。
    """
    root = Path(__file__).resolve().parents[1]
    # The script, not ``-m tools.watchers.daemon``: a module run puts the working directory first
    # on the import path, where an unrelated ``tools/`` folder would shadow this one.
    command = [sys.executable, str(root / "tools" / "watchers" / "daemon.py"), kind, "--home", str(directory)]
    if server_url:
        command += ["--server-url", server_url]
    env = _daemon_env()
    if token:
        env["TOHKA_MCP_TOKEN"] = token
    elif "TOHKA_MCP_TOKEN" in env:
        env.pop("TOHKA_MCP_TOKEN", None)
    # The state directory is created here, not by the daemon: on a fresh home it does not exist
    # yet, and opening daemon.log for append into a missing directory raises FileNotFoundError
    # before the daemon could ever create it.
    # 状态目录必须在这里创建，不能指望 daemon：全新的 hermes home 下它还不存在，
    # 在不存在的目录里以追加方式打开 daemon.log 会直接抛 FileNotFoundError，daemon 根本没机会被拉起。
    directory.mkdir(parents=True, exist_ok=True)
    log = open(directory / "daemon.log", "ab")
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                                cwd=str(root), env=env, start_new_session=True, close_fds=True)
    _SPAWNED[str(directory)] = process
    return process


# Daemons this process started, so a stopped one is reaped (its exit status collected) instead of
# lingering as a zombie pid a later ``status`` could mistake for a running watcher.
_SPAWNED: dict[str, subprocess.Popen] = {}


def _liveness(directory: Path) -> dict[str, Any]:
    """The daemon's status file corrected against the process table.

    中文：用进程表校正 status.json 里的状态。state 取值：
    - not_started：状态文件里没有 pid；
    - stopped：进程已不在（原状态为 running 时顺手把文件改成 stopped）；
    - dead：进程已不在，但状态既不是 running 也不是 stopped；
    - stale：进程还在，但心跳超过 HEARTBEAT_STALE_S；
    - running：其余情况。
    """
    from tools.watchers.spool import process_alive, read_status, write_status

    status = read_status(directory)
    pid, pid_start = status.get("pid"), status.get("pid_start")
    if not pid:
        return {"state": "not_started", "status": status}
    spawned = _SPAWNED.get(str(directory))
    if spawned is not None:
        spawned.poll()  # collect a daemon that already exited: it must not linger as a zombie
    if not process_alive(pid, pid_start):
        if status.get("state") == "running":
            write_status(directory, state="stopped", stop_reason="process gone")
            status["state"] = "stopped"
        return {"state": "stopped" if status.get("state") == "stopped" else "dead", "status": status}
    stale = time.time() - float(status.get("heartbeat_at") or 0) > HEARTBEAT_STALE_S
    return {"state": "stale" if stale else "running", "status": status}


def _summary(kind: str, live: dict[str, Any]) -> dict[str, Any]:
    """把状态文件整理成给模型看的摘要（pid、运行时长、最近心跳、连接状态、计数器、端点概要）。"""
    status = live["status"]
    beat = status.get("heartbeat_at")
    return {
        "kind": kind,
        "watcher_id": f"watcher-{kind}",
        "state": live["state"],
        "pid": status.get("pid"),
        "uptime_s": int(time.time() - status["started_at"]) if status.get("started_at") else None,
        "last_heartbeat_ago_s": round(time.time() - beat, 1) if isinstance(beat, (int, float)) else None,
        "connected": bool(status.get("connected")),
        "counters": status.get("counters") or {},
        "last_error": status.get("last_error"),
        "reflex": status.get("endpoint") or {},
    }


def _start(kind: str, config: dict[str, Any], route: dict[str, Any] | None = None, **_: Any) -> str:
    """Start the watcher: whether ``start`` succeeded as a compact JSON object.

    步骤：当前会话能否接收上报 -> 该 kind 是否有适配器 -> 已在运行则直接返回现状 ->
    取 token 并拉起 daemon -> 最多等 START_WAIT_S，直到状态为 running 且 pid 与新进程一致，
    然后写入路由与“用户要求运行”的期望状态。启动失败时在结果里带上退出码和日志尾部。

    中文：``route`` 为空表示模型在本会话里调用（路由取自当前会话，先检查能否接收上报）；
    gateway 启动时恢复已有 watcher 则传入 ``route``（route.json 里保存的原路由），
    此时跳过会话检查——恢复动作由 gateway 自己发起，上报本来就投递得到。
    两种入口都会把期望状态记为 running：用户要求运行，或者用户之前要求过、现在由 gateway 代为拉起。
    """
    from tools.watchers import load_adapter
    from tools.watchers.spool import DESIRED_RUNNING, state_dir, write_desired, write_route
    from hermes_constants import get_hermes_home

    if route is None:
        refusal = _delivery_refusal()
        if refusal:
            return _refusal(refusal)
        route = _session_route()
    try:
        load_adapter(kind)
    except NotImplementedError:
        return _refusal(f"The '{kind}' watcher has no listener yet; only 'tohka' has one.", kind=kind)
    except (ValueError, ImportError) as exc:
        return _refusal(str(exc), kind=kind)
    directory = state_dir(get_hermes_home(), kind)
    live = _liveness(directory)
    # 进程还在（包括心跳过期）就不重复启动，直接返回现状；用户明确要它运行，期望状态照记。
    if live["state"] in ("running", "stale"):
        write_desired(directory, DESIRED_RUNNING, kind)
        return _result(ok=True, action="start", already_running=True, **_summary(kind, live))
    token = channel_token(config, kind)
    try:
        process = _spawn_daemon(kind, directory, _server_url(config), token)
    except (OSError, ValueError) as exc:
        return _refusal(f"Could not start the {kind} watcher: {type(exc).__name__}", kind=kind)
    deadline = time.monotonic() + START_WAIT_S
    while time.monotonic() < deadline:
        live = _liveness(directory)
        if live["state"] == "running" and live["status"].get("pid") == process.pid:
            write_route(directory, route)
            write_desired(directory, DESIRED_RUNNING, kind)
            return _result(ok=True, action="start", **_summary(kind, live),
                           note=f"Its reports arrive as one [WATCHER {kind}] line: answer it here, then end "
                                "the turn. Do not resume or re-poll anything.")
        if process.poll() is not None:
            break
        time.sleep(0.1)
    tail = ""
    try:
        with open(directory / "daemon.log", "rb") as f:
            tail = f.read()[-400:].decode("utf-8", "replace").strip()
    except OSError:
        pass
    return _refusal(f"The {kind} watcher did not start.", kind=kind, exit_code=process.poll(), log_tail=tail)


def _stop(kind: str, **_: Any) -> str:
    """停止 watcher：先发 SIGTERM，最多等 STOP_WAIT_S，仍在运行则发 SIGKILL；最后把状态文件和期望状态都写成 stopped。

    中文：期望状态（desired.json）与状态文件（status.json）一起改成 stopped，gateway 下次启动时
    才不会把它重新拉起来。daemon 不在运行时只改期望状态与状态文件，不发信号。
    """
    from tools.watchers.spool import DESIRED_STOPPED, process_alive, read_status, state_dir, write_desired, write_status
    from hermes_constants import get_hermes_home

    directory = state_dir(get_hermes_home(), kind)
    live = _liveness(directory)
    # 本来就没在运行：只把状态文件纠正为 stopped。
    if live["state"] not in ("running", "stale"):
        write_status(directory, state="stopped")
        write_desired(directory, DESIRED_STOPPED, kind)
        return _result(ok=True, action="stop", kind=kind, watcher_id=f"watcher-{kind}", state="stopped",
                       was_running=False)
    status = read_status(directory)
    pid, pid_start = int(status["pid"]), status.get("pid_start")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError as exc:
        return _refusal(f"Could not stop the {kind} watcher: {type(exc).__name__}", kind=kind)
    how = "stopped"
    deadline = time.monotonic() + STOP_WAIT_S
    while time.monotonic() < deadline and process_alive(pid, pid_start):
        time.sleep(0.1)
    if process_alive(pid, pid_start):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        how = "killed"
    write_status(directory, state="stopped", stop_reason=f"watcher stop ({how})")
    write_desired(directory, DESIRED_STOPPED, kind)
    return _result(ok=True, action="stop", kind=kind, watcher_id=f"watcher-{kind}", state="stopped",
                   was_running=True, by=how)


def restore_watchers(home: Any, config: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Bring back, after a gateway restart, the watchers the user left running. One result per kind.

    中文：gateway 启动就绪后调用（``gateway/run_watcher_restore.py``），逐个 kind 处理：
    - 期望状态是 running 且进程还活着：跳过（``"running"``），不重复拉起；
    - 期望状态是 running 且进程已不在（重启时被 cgroup 清理杀掉，或机器重启）：按 route.json 里
      保存的原路由重新拉起（``"restored"``），路由原样保留，所以上报仍然唤醒原来的会话；
    - 还没有期望状态文件、但 daemon 正活着且状态为 running：这是本功能上线前启动的 watcher，
      补记为 running（``"adopted"``），下次重启才会被恢复；
    - 其余情况（期望状态是 stopped，或从未表达过且进程也不在）：``"skipped"``。
    单个 kind 的失败只记进它自己的结果（``"failed"``，带 error），绝不抛出，也不影响其它 kind。
    返回的每个结果只含 kind、outcome、pid 和错误文字，不含任何凭据。
    """
    from tools.watchers.spool import all_kind_dirs, state_dir

    config = _config() if config is None else config
    results: list[dict[str, Any]] = []
    for name in sorted(d.name for d in all_kind_dirs(home)):
        try:
            state_dir(home, name)  # not a kind's directory (an invalid name): nothing to restore there
        except ValueError:
            continue
        try:
            results.append(_restore_one(home, config, name))
        except Exception as exc:  # one kind must never stop the others, nor the gateway's startup
            results.append({"kind": name, "outcome": "failed", "error": type(exc).__name__})
    return results


def _restore_one(home: Any, config: dict[str, Any], kind: str) -> dict[str, Any]:
    """``restore_watchers`` 对单个 kind 的处理：各 outcome 的含义见该函数的中文说明。

    中文：``heartbeat`` 不是频道适配器 kind，而是复用 watcher spool/desired/route 约定的常驻调度器，
    它的恢复逻辑在 ``tools.heartbeat_tool.restore_heartbeat``（同样返回 kind/outcome/pid 结构）。
    """
    if kind == "heartbeat":
        from tools.heartbeat_tool import restore_heartbeat
        return restore_heartbeat(home)
    from tools.watchers.spool import DESIRED_RUNNING, read_desired, read_route, state_dir, write_desired

    directory = state_dir(home, kind)
    live = _liveness(directory)
    pid = live["status"].get("pid")
    if read_desired(directory) != DESIRED_RUNNING:
        if not (directory / "desired.json").exists() and live["state"] == "running":
            write_desired(directory, DESIRED_RUNNING, kind)  # started before this file existed: the user wants it up
            return {"kind": kind, "outcome": "adopted", "pid": pid}
        return {"kind": kind, "outcome": "skipped", "pid": pid}
    if live["state"] in ("running", "stale"):
        return {"kind": kind, "outcome": "running", "pid": pid}  # never a second daemon of the same kind
    # 按 route.json 里保存的原路由重新拉起：跳过“当前会话能否接收上报”的检查，路由原样保留。
    started = json.loads(_start(kind, config, route=read_route(directory)))
    if started.get("ok"):
        return {"kind": kind, "outcome": "restored", "pid": started.get("pid")}
    return {"kind": kind, "outcome": "failed", "error": str(started.get("error") or "the watcher did not start")}


def _status(kind: str, **_: Any) -> str:
    """报告 watcher 当前状态（不改变任何东西）。"""
    from tools.watchers.spool import state_dir
    from hermes_constants import get_hermes_home

    live = _liveness(state_dir(get_hermes_home(), kind))
    return _result(ok=True, action="status", **_summary(kind, live))


def _send(kind: str, target: Any, text: Any, segments: Any) -> str:
    """action='send'：向 QQ 群或私聊发一条消息，不要求 watcher 在运行，也不要求会话能接收上报。

    中文：仅 kind="qq" 支持发送。target 写群号 / ``group:<id>`` 是群消息，``private:<qq>`` / ``user:<qq>``
    是私信。target 省略时，只有群白名单恰好是 1 个群才自动取那一个群（白名单为空、``*`` 或有多个群时
    不替模型猜目标）。目标不合法、群不在白名单、空正文、服务端未确认等失败都转成拒绝结果（ok=False）。
    """
    from tools.watchers import qq

    if kind != "qq":
        return _refusal(f"Only the 'qq' watcher can send; the '{kind}' channel has no sending.", kind=kind)
    destination = str(target or "").strip()
    if not destination:
        try:
            allowed = qq.group_whitelist(os.environ.get(qq.GROUPS_ENV))
        except ValueError as exc:
            return _refusal(str(exc), kind=kind)
        if allowed is None or len(allowed) != 1:
            return _refusal("send needs target (a QQ group number, or 'private:<qq>' for a direct message): "
                            "the group whitelist does not hold exactly one group", kind=kind,
                            allowed_groups=sorted(allowed) if allowed is not None else "any group")
        destination = str(next(iter(allowed)))
    try:
        result = qq.send_message(destination, text, segments=segments)
    except (ValueError, qq.SendError) as exc:
        return _refusal(str(exc), kind=kind)
    return _result(action="send", **result)


def _history(kind: str, target: Any, limit: Any = None) -> str:
    """action='history'：读取 QQ 群最近若干条纯文本群聊记录（仅 kind="qq" 支持）。

    中文：target 写群号或 ``group:<id>``（与 send 一样，省略时只在群白名单恰好 1 个群时自动取它）；
    limit 默认 15、上限 30（超过按 30 拉取，非法值拒绝）。通过 OneBot 11 的 ``get_group_msg_history``
    只读拉取，每条返回 ``{"time": "HH:MM", "sender": 昵称, "text": 正文}``（图片等非文本段保留占位）。
    非 qq kind、私聊目标、群不在白名单、limit 非法或服务端读取失败都转成拒绝结果（ok=False）。
    """
    from tools.watchers import qq

    if kind != "qq":
        return _refusal(f"Only the 'qq' watcher can read history; the '{kind}' channel has no history.", kind=kind)
    destination = str(target or "").strip()
    if not destination:
        try:
            allowed = qq.group_whitelist(os.environ.get(qq.GROUPS_ENV))
        except ValueError as exc:
            return _refusal(str(exc), kind=kind)
        if allowed is None or len(allowed) != 1:
            return _refusal("history needs target (a QQ group number or 'group:<id>'): the group whitelist "
                            "does not hold exactly one group", kind=kind,
                            allowed_groups=sorted(allowed) if allowed is not None else "any group")
        destination = str(next(iter(allowed)))
    try:
        target_kind, group_id = qq.resolve_target(destination)
    except ValueError as exc:
        return _refusal(str(exc), kind=kind)
    if target_kind != "group":
        return _refusal("history only reads group chats: use a group number or 'group:<id>'", kind=kind)
    try:
        allowed = qq.group_whitelist(os.environ.get(qq.GROUPS_ENV))
    except ValueError as exc:
        return _refusal(str(exc), kind=kind)
    if allowed is not None and group_id not in allowed:
        return _refusal(f"group {group_id} is not in {qq.GROUPS_ENV}: only whitelisted groups may be read", kind=kind)
    count = HISTORY_DEFAULT_LIMIT
    if limit is not None and str(limit).strip() != "":
        try:
            count = int(str(limit).strip())
        except (TypeError, ValueError):
            return _refusal(f"limit must be a number between 1 and {HISTORY_MAX_LIMIT}", kind=kind)
        if count < 1:
            return _refusal(f"limit must be a number between 1 and {HISTORY_MAX_LIMIT}", kind=kind)
        count = min(count, HISTORY_MAX_LIMIT)
    try:
        frames = qq.fetch_group_history(group_id, count)
    except (ValueError, qq.SendError) as exc:
        return _refusal(str(exc), kind=kind)
    records: list[dict[str, str]] = []
    for frame in frames:
        record = qq.history_record(frame, group_id)
        if record is not None:
            records.append(record)
    return _result(ok=True, action="history", kind="qq", group_id=group_id, count=len(records), messages=records)


def _inspect(kind: str, target: Any) -> str:
    """action='inspect'：一键拉取陪看原图保存到本地 scratch，返回路径供 vision_analyze 看图。

    中文：仅 kind="tohka" 支持。target 可传裸 frame_id（如 ``2f99a9ef312449ff``）或完整
    ``<inspect_api>`` URL（如 ``http://100.100.39.39:8000/api/watch/frame/2f99a9ef312449ff``）。
    基地址按 TOHKA_SERVER_URL → 配置里的 MCP 条目 → TOHKA_MCP_URL → target 自带的 origin 顺序推导，
    token 复用 channel_token（TOHKA_MCP_TOKEN 或 MCP 头），全程不返回、不落日志。
    图片写入 ``INSPECT_DIR/watch_frame_<frame_id>.jpg``，返回 path 与 bytes；404/过期/网络异常
    等失败一律转成脱敏的拒绝结果（ok=False）。
    """
    from tools.watchers import watch

    if kind != "tohka":
        return _refusal(f"Only the 'tohka' watcher can inspect frames; the '{kind}' channel has none.", kind=kind)
    raw_target = str(target or "").strip()
    if not raw_target:
        return _refusal("inspect needs target: a frame_id (e.g. '2f99a9ef312449ff') or the full "
                        "<inspect_api> URL", kind=kind)
    frame_id, target_origin = watch.resolve_frame_target(raw_target)
    if not frame_id:
        return _refusal("target must be a frame_id or a full http(s) inspect_api URL ending in "
                        "/api/watch/frame/<frame_id>", kind=kind)
    config = _config()
    base = _server_url(config) or watch._server_base_url() or target_origin
    token = channel_token(config, "tohka")
    data, error = watch.download_watch_frame(frame_id, server_url=base, token=token)
    if data is None:
        return _refusal(error or "could not fetch the watch frame", kind=kind, frame_id=frame_id)
    path = INSPECT_DIR / f"watch_frame_{frame_id}.jpg"
    try:
        INSPECT_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    except OSError as exc:
        return _refusal(f"could not save the watch frame ({type(exc).__name__})", kind=kind, frame_id=frame_id)
    return _result(ok=True, action="inspect", kind="tohka", frame_id=frame_id, path=str(path),
                   bytes=len(data))


def watcher(action: str = "status", kind: str = "", target: Any = None, text: Any = None,
            segments: Any = None, limit: Any = None, **kwargs: Any) -> str:
    """``watcher(action='start'|'stop'|'status'|'send'|'history'|'inspect', kind=...)``: one compact JSON object.

    中文：工具入口。规范化 action / kind 并校验后分发到 _start / _stop / _status / _send / _history /
    _inspect；ValueError / OSError（非法 kind、状态目录不可读等）统一转成拒绝结果，不把异常抛给模型。
    """
    action = str(action or "status").strip().lower()
    kind = str(kind or "").strip().lower()
    if action not in ("start", "stop", "status", "send", "history", "inspect"):
        return _refusal(f"Unknown action '{action}'. Use start, stop, status, send, history, or inspect.")
    if not kind:
        return _refusal("watcher needs kind (the channel, e.g. 'tohka' or 'qq').")
    try:
        if action == "start":
            return _start(kind, _config())
        if action == "stop":
            return _stop(kind)
        if action == "send":
            return _send(kind, target, text, segments)
        if action == "history":
            return _history(kind, target, limit)
        if action == "inspect":
            return _inspect(kind, target)
        return _status(kind)
    except (ValueError, OSError) as exc:  # a bad kind or an unreadable state directory
        return _refusal(str(exc), kind=kind)


registry.register(
    name="watcher",
    toolset="delegation",
    schema=WATCHER_SCHEMA,
    handler=lambda args, **kw: watcher(action=args.get("action"), kind=args.get("kind"),
                                       target=args.get("target"), text=args.get("text"),
                                       segments=args.get("segments"), limit=args.get("limit")),
    emoji="👁",
)
