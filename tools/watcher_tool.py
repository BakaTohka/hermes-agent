"""The ``watcher`` model tool: run, stop and ask about a zero-token always-on channel listener.

``watcher`` is the light alternative to keeping a ``delegate_task`` subagent alive as a watcher.
It starts ONE resident host process (``tools/watchers/daemon.py``) that blocks on a live
channel with no model call, answers what needs no main-session memory itself, and reports
everything else to the main session as a single ``[WATCHER <kind>] {...}`` line through the
gateway's notification queue. There is nothing to resume afterwards: the listener never ended.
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

START_WAIT_S = 5.0
STOP_WAIT_S = 5.0
HEARTBEAT_STALE_S = 90.0

WATCHER_SCHEMA: dict[str, Any] = {
    "name": "watcher",
    "description": (
        "Run a zero-token always-on watcher for a live channel like the desktop avatar. "
        "It is a resident daemon, not a subagent: it answers simple touches and greetings itself "
        "and wakes you with one line, [WATCHER <kind>] {...}, for anything that needs your memory "
        "or tools. Nothing to resume: the listener stays up until stopped."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["start", "stop", "status"],
                "description": "start the listener (returns at once; starting a running one changes nothing), "
                               "stop it, or report whether it is up.",
            },
            "kind": {
                "type": "string",
                "enum": ["tohka", "qq"],
                "description": "The channel to listen on. Only 'tohka' has a listener; 'qq' is reserved.",
            },
        },
        "required": ["action", "kind"],
        "additionalProperties": False,
    },
}

_REFUSED_HOSTED = (
    "watcher is unavailable in this session: it needs the gateway's notification loop to deliver "
    "its reports (a one-shot run, a hosted agent, a Kanban or worker process has none)."
)


def _result(**fields: Any) -> str:
    return json.dumps(fields, ensure_ascii=False)


def _refusal(text: str, **fields: Any) -> str:
    return _result(ok=False, error=text, **fields)


def _config() -> dict[str, Any]:
    from hermes_cli.config import load_config
    return load_config()


def _session_route() -> dict[str, Any]:
    """Who the daemon's reports wake: this session's route, as a background process's own
    notification carries it. Session identifiers only; nothing here is a credential."""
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
    """Why this session cannot receive a watcher's report, or None when it can."""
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
    """``${NAME}`` references replaced from this process's environment."""
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", lambda m: os.environ.get(m.group(1), ""), value)


def channel_token(config: dict[str, Any], kind: str) -> str:
    """The channel's bearer token for its daemon: the ``TOHKA_MCP_TOKEN`` environment variable, else
    the token inside the ``Authorization`` header of the channel's MCP server entry. Kept for the
    daemon's environment only: never returned, logged or written anywhere."""
    if kind == "tohka":
        if os.environ.get("TOHKA_MCP_TOKEN", "").strip():
            return os.environ["TOHKA_MCP_TOKEN"].strip()
        headers = ((config.get("mcp_servers") or {}).get("tohka") or {}).get("headers") or {}
        auth = re.sub(r"^Bearer\s+", "", _expand(str(headers.get("Authorization") or headers.get("authorization") or "")).strip(),
                      flags=re.IGNORECASE)
        return "" if auth.lower() == "bearer" else auth.strip()  # an unexpanded ${VAR} leaves the scheme alone
    return ""


def _server_url(config: dict[str, Any]) -> str:
    if os.environ.get("TOHKA_SERVER_URL", "").strip():
        return os.environ["TOHKA_SERVER_URL"].strip()
    from tools.watchers.tohka import server_url_from_mcp
    url = str(((config.get("mcp_servers") or {}).get("tohka") or {}).get("url") or "")
    return server_url_from_mcp(_expand(url))


def _daemon_env() -> dict[str, str]:
    """The daemon runs with this process's import path: the checkout and the site-packages its
    interpreter loaded its dependencies from (the checkout's launcher is isolated, so a plain
    interpreter would find neither). The standard library is left to the interpreter."""
    root = Path(__file__).resolve().parents[1]
    own = {str(Path(p).resolve()) for p in sysconfig.get_paths().values() if p}
    entries = [str(root)] + [p for p in sys.path if p and os.path.isdir(p)
                             and p != str(root) and str(Path(p).resolve()) not in own and "site-packages" in p]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(entries))
    return env


def _spawn_daemon(kind: str, directory: Path, server_url: str, token: str) -> subprocess.Popen:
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
    log = open(directory / "daemon.log", "ab")
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                                cwd=str(root), env=env, start_new_session=True, close_fds=True)
    _SPAWNED[str(directory)] = process
    return process


# Daemons this process started, so a stopped one is reaped (its exit status collected) instead of
# lingering as a zombie pid a later ``status`` could mistake for a running watcher.
_SPAWNED: dict[str, subprocess.Popen] = {}


def _liveness(directory: Path) -> dict[str, Any]:
    """The daemon's status file corrected against the process table."""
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


def _start(kind: str, config: dict[str, Any], **_: Any) -> str:
    from tools.watchers import load_adapter
    from tools.watchers.spool import state_dir, write_route
    from hermes_constants import get_hermes_home

    refusal = _delivery_refusal()
    if refusal:
        return _refusal(refusal)
    try:
        load_adapter(kind)
    except NotImplementedError:
        return _refusal(f"The '{kind}' watcher has no listener yet; only 'tohka' has one.", kind=kind)
    except (ValueError, ImportError) as exc:
        return _refusal(str(exc), kind=kind)
    directory = state_dir(get_hermes_home(), kind)
    live = _liveness(directory)
    if live["state"] in ("running", "stale"):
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
            write_route(directory, _session_route())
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
    from tools.watchers.spool import process_alive, read_status, state_dir, write_status
    from hermes_constants import get_hermes_home

    directory = state_dir(get_hermes_home(), kind)
    live = _liveness(directory)
    if live["state"] not in ("running", "stale"):
        write_status(directory, state="stopped")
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
    return _result(ok=True, action="stop", kind=kind, watcher_id=f"watcher-{kind}", state="stopped",
                   was_running=True, by=how)


def _status(kind: str, **_: Any) -> str:
    from tools.watchers.spool import state_dir
    from hermes_constants import get_hermes_home

    live = _liveness(state_dir(get_hermes_home(), kind))
    return _result(ok=True, action="status", **_summary(kind, live))


def watcher(action: str = "status", kind: str = "", **kwargs: Any) -> str:
    """``watcher(action='start'|'stop'|'status', kind=...)``: one compact JSON object."""
    action = str(action or "status").strip().lower()
    kind = str(kind or "").strip().lower()
    if action not in ("start", "stop", "status"):
        return _refusal(f"Unknown action '{action}'. Use start, stop, or status.")
    if not kind:
        return _refusal("watcher needs kind (the channel to listen on, e.g. 'tohka').")
    try:
        if action == "start":
            return _start(kind, _config())
        if action == "stop":
            return _stop(kind)
        return _status(kind)
    except (ValueError, OSError) as exc:  # a bad kind or an unreadable state directory
        return _refusal(str(exc), kind=kind)


registry.register(
    name="watcher",
    toolset="delegation",
    schema=WATCHER_SCHEMA,
    handler=lambda args, **kw: watcher(action=args.get("action"), kind=args.get("kind")),
    emoji="👁",
)
