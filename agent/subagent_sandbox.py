"""Low-privilege execution sandbox for delegate_task subagents.

Local patch (2026-12-14, Koishi's "subagent 普通用户 + 命令审批" request): when
``delegation.subagent_user`` names an existing unprivileged Linux user and Hermes
runs as root, every MODEL-FACING terminal command issued while a delegate_task
child context is active is rewritten to run as that user via ``setpriv``
(``runuser`` fallback). Wrapping happens in ``tools/terminal_tool.py``'s
``terminal_execute`` AFTER the approval guards have seen the raw command, so:

- foreground ``terminal``, background ``terminal(background=true)`` and PTY
  spawns all execute as the sandbox user (``spawn_local`` receives the already
  wrapped command string);
- the shell command can no longer read ``$HERMES_HOME/keys``, ``.env`` or any
  other root-only file, and has no sudo/docker group to escalate with —
  ``sudo`` fails with "not in the sudoers file";
- in-process tools that consume ``env.execute`` for their own bookkeeping
  (ShellFileOperations read_file/patch/write_file, results.py, RPC reads) keep
  running root-side: the parent's approval/write guards still govern them.
  The ``execute_code`` kernel also stays root-side (an earlier attempt to drop
  it failed: the Hermes venv lives under /root, which the sandbox user cannot
  traverse), so its cells still execute with root's Python — privileged work
  belongs in the parent session;
- dangerous/privileged commands keep the existing approval flow: the guard
  chain runs on the RAW command, and a subagent shares its parent's session
  key, so gateway approval cards surface in the MAIN session where the user
  decides. ``delegation.subagent_auto_approve: false`` (default) auto-denies in
  non-gateway threads.

Gate conditions (all must hold): POSIX, euid==0, ``setpriv`` or ``runuser``
available, ``delegation.subagent_user`` set in config and resolvable in
/etc/passwd, and ``is_delegated_child_process_context()`` (ContextVar for
in-process worker threads, ``HERMES_DELEGATED_CHILD_ENV_MARKER`` env marker for
processes a child spawned). Everything is best-effort cached (30s TTL) — the
context check runs on every terminal call.

Off-switch: ``hermes config set delegation.subagent_user ''`` (empty/absent
value) or removing the user disables wrapping; commands then run as before.
"""

from __future__ import annotations

import logging
import os
import pwd
import shlex
import time
from typing import Any, Optional

logger = logging.getLogger("agent.subagent_sandbox")

_CACHE_TTL_SECS = 30.0
_WARNED: set[str] = set()

_cache: tuple[float, Optional[dict[str, Any]]] = (0.0, None)


def _warn_once(key: str, msg: str, *args: Any) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(msg, *args)


def _config_user() -> Optional[str]:
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly().get("delegation") or {}
        user = str(cfg.get("subagent_user") or "").strip()
        return user or None
    except Exception:
        logger.debug("subagent_sandbox: delegation config unreadable", exc_info=True)
        return None


def _in_child_context() -> bool:
    try:
        from agent.delegation_context import is_delegated_child_process_context

        return is_delegated_child_process_context()
    except Exception:
        return False


def _find_setpriv() -> Optional[str]:
    for candidate in ("/usr/bin/setpriv", "/bin/setpriv"):
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def _find_runuser() -> Optional[str]:
    for candidate in ("/usr/sbin/runuser", "/sbin/runuser"):
        if os.access(candidate, os.X_OK):
            return candidate
    return None


def _resolve() -> Optional[dict[str, Any]]:
    global _cache
    now = time.monotonic()
    if 0 <= now - _cache[0] < _CACHE_TTL_SECS:
        return _cache[1]
    info: Optional[dict[str, Any]] = None
    try:
        if os.name == "posix" and hasattr(os, "geteuid") and os.geteuid() == 0:
            user = _config_user()
            if user:
                setpriv = _find_setpriv()
                runuser = None if setpriv else _find_runuser()
                if not setpriv and not runuser:
                    _warn_once("privdrop", "subagent_sandbox: neither setpriv nor runuser found; "
                                           "subagent commands stay root.")
                else:
                    try:
                        pw = pwd.getpwnam(user)
                    except KeyError:
                        _warn_once("user", "subagent_sandbox: delegation.subagent_user %r "
                                           "is not a system user here; sandbox inactive.", user)
                    else:
                        if pw.pw_uid == 0:
                            _warn_once("root_user", "subagent_sandbox: delegation.subagent_user %r "
                                                    "has uid 0; refusing to run as root.", user)
                        else:
                            info = {
                                "user": user,
                                "uid": pw.pw_uid,
                                "gid": pw.pw_gid,
                                "home": pw.pw_dir or f"/home/{user}",
                                "shell": pw.pw_shell or "/bin/sh",
                                "setpriv": setpriv,
                                "runuser": runuser,
                            }
    except Exception:
        logger.debug("subagent_sandbox: resolution failed", exc_info=True)
        info = None
    _cache = (now, info)
    return info


def info() -> Optional[dict[str, Any]]:
    """Sandbox user info when the feature is configured and possible, else None.

    Does NOT check the child context: use :func:`active` for the full gate."""
    return _resolve()


def active() -> bool:
    """True when a delegate_task child's terminal command should be privilege-dropped."""
    return _in_child_context() and _resolve() is not None


# --- reachability of the requested cwd for the sandbox user ---

def _component_ok(st: os.stat_result, uid: int, gid: int, need: int) -> bool:
    mode = st.st_mode
    if st.st_uid == uid:
        return bool(mode & (need << 6))
    if st.st_gid == gid:
        return bool(mode & (need << 3))
    return bool(mode & need)


def _user_reachable(path: str, uid: int, gid: int) -> bool:
    """Every component of the *real* path searchable by (uid, gid), and the final
    directory itself readable+searchable. Conservative: any stat failure denies."""
    try:
        real = os.path.realpath(path)
        parts = real.split(os.sep)
        cur = ""
        for part in parts[1:-1]:
            cur = f"{cur}/{part}"
            if not _component_ok(os.stat(cur), uid, gid, os.X_OK):
                return False
        return _component_ok(os.stat(real), uid, gid, os.R_OK | os.X_OK)
    except OSError:
        return False


def _sandbox_tmpdir(sb: dict[str, Any]) -> str:
    """A writable TMPDIR for the sandbox user (best-effort; /tmp fallback)."""
    tmpdir = os.path.join(sb["home"], "tmp")
    try:
        os.makedirs(tmpdir, exist_ok=True)
        if os.stat(tmpdir).st_uid != sb["uid"]:
            os.chown(tmpdir, sb["uid"], sb["gid"])
        os.chmod(tmpdir, 0o700)
        return tmpdir
    except OSError:
        logger.debug("subagent_sandbox: sandbox tmpdir unavailable", exc_info=True)
        return "/tmp"


def wrap_terminal_command(command: str, cwd: str = "") -> str:
    """Rewrite *command* to execute as the sandbox user when the sandbox is active.

    Returns *command* unchanged otherwise (main sessions, cron, control-plane
    ``_host_local`` calls, and every context where the gate conditions fail).
    The result is a single valid shell command line: the caller embeds it in the
    backend's wrapper exactly as it would the raw command.
    """
    sb = _resolve()
    if sb is None or not _in_child_context():
        return command
    q = shlex.quote
    unset_prefix = ("unset NYLAS_API_KEY TOHKA_MCP_TOKEN MCP_TOHKA_SAMA_API_KEY "
                    "NUMEN_TOKEN HERMES_SESSION_KEY TERMINAL_DOCKER_SHARED_CONTAINER_KEY "
                    "2>/dev/null || true; ")
    inner = unset_prefix + command
    if cwd and not _user_reachable(cwd, sb["uid"], sb["gid"]):
        note = (f"[subagent-sandbox] cwd {cwd} is not accessible to {sb['user']}; running in "
                f"{sb['home']}. Use absolute paths, or report back so the parent session "
                f"(which has approval-gated root access) does the privileged part.")
        inner = (f"{unset_prefix}cd {q(sb['home'])} 2>/dev/null || true; printf '%s\\n' {q(note)} >&2; {command}")
    if sb["setpriv"]:
        env_prefix = (f"HOME={q(sb['home'])} USER={q(sb['user'])} LOGNAME={q(sb['user'])} "
                      f"SHELL={q(sb['shell'])} TMPDIR={q(_sandbox_tmpdir(sb))} ")
        return (env_prefix + f"{q(sb['setpriv'])} --reuid {sb['uid']} --regid {sb['gid']} "
                f"--init-groups -- bash -c {q(inner)}")
    return f"{q(sb['runuser'])} -u {q(sb['user'])} -- bash -c {q(inner)}"
