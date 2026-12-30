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

Two tracks (patch F, 2026-12-24): a delegate_task task may carry ``sandbox`` =
``"docker"`` | ``"local"`` (tools/delegate_task_tool.py); unset uses
``delegation.default_sandbox`` (default ``"docker"``).

- ``docker`` (default): the command runs via ``docker exec`` in the persistent unprivileged
  container ``hermes-sandbox`` (agent/subagent_sandbox_docker.py): only
  ``$HERMES_HOME/sandbox-workspace`` is mounted (as ``/workspace``); ``/root/.hermes``, the host
  keys and the docker socket are not visible. When the container is unusable, an EXPLICIT
  ``sandbox="docker"`` is refused (exit 125, fail closed) and the DEFAULT falls back to the
  ``subagent_user`` track below (unchanged pre-patch behaviour when that is not configured).
- ``local``: host execution with the gateway's own privileges, but every terminal child process
  is capped at 2 GiB (``LOCAL_MEMORY_MAX_BYTES``; systemd cgroup ``MemoryMax`` when available,
  ``prlimit`` RLIMIT_AS fallback) so a runaway local command cannot OOM the host. For tasks
  that need the host (Hermes config, backups, host operations); never for untrusted code.

The track is bound to the child at spawn (``child._delegate_sandbox``) and re-entered for
every child turn (``child_sandbox_scope``); outside a delegated child nothing is wrapped.
"""

from __future__ import annotations

import functools
import logging
import os
import pwd
import shlex
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, Iterator, Optional

logger = logging.getLogger("agent.subagent_sandbox")

SANDBOX_DOCKER = "docker"
SANDBOX_LOCAL = "local"
SANDBOX_MODES = (SANDBOX_DOCKER, SANDBOX_LOCAL)
_USER_TRACK = "user"  # internal: the setpriv/runuser track below (the docker fallback)
_REFUSED = "refused"  # internal sentinel: an explicit docker track that cannot run

_CACHE_TTL_SECS = 30.0
_WARNED: set[str] = set()

# local 轨道子代理的宿主机子进程内存硬上限：2 GiB。超出后由 cgroup OOM（或 RLIMIT_AS）
# 只杀掉该子进程/作用域，避免拖垮网关和整台 VPS。
LOCAL_MEMORY_MAX_BYTES = 2 * 1024 * 1024 * 1024

# The track of the delegate_task child whose turn is running (None: no child, or a child spawned
# before this patch). Same ContextVar discipline as delegation_context._DELEGATED_CHILD_CONTEXT.
_MODE: ContextVar[Optional[str]] = ContextVar("hermes_subagent_sandbox_mode", default=None)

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


def normalize_sandbox(value: Any) -> Optional[str]:
    """``"docker"`` / ``"local"`` (case- and blank-insensitive), None for absent/empty; ValueError otherwise."""
    text = str(value or "").strip().lower()
    if not text:
        return None
    if text not in SANDBOX_MODES:
        raise ValueError(f"sandbox must be one of {list(SANDBOX_MODES)}, got {value!r}")
    return text


def _config_default() -> str:
    try:
        from hermes_cli.config import load_config_readonly

        return normalize_sandbox((load_config_readonly().get("delegation") or {}).get("default_sandbox")) or SANDBOX_DOCKER
    except Exception:
        _warn_once("default", "subagent_sandbox: delegation.default_sandbox unreadable; using 'docker'.")
        return SANDBOX_DOCKER


def child_mode(task_sandbox: Any = None) -> str:
    """Track a child is launched with: its task's ``sandbox``, else ``delegation.default_sandbox``."""
    try:
        return normalize_sandbox(task_sandbox) or _config_default()
    except ValueError:
        _warn_once("task_sandbox", "subagent_sandbox: ignoring invalid task sandbox %r.", task_sandbox)
        return _config_default()


@contextmanager
def sandbox_scope(mode: Optional[str]) -> Iterator[None]:
    """Bind *mode* as the running child's track for the duration of its turn."""
    token: Token[Optional[str]] = _MODE.set(mode)
    try:
        yield
    finally:
        _MODE.reset(token)


def child_sandbox_scope(child: Any) -> Any:
    """``sandbox_scope`` for a built child (no-op for children without a bound track)."""
    return sandbox_scope(getattr(child, "_delegate_sandbox", None))


def docker_track_active() -> bool:
    """当前 delegate_task 子代理是否绑定 docker 轨道（不检查容器此刻是否可用）。

    供环境构建分流：只要轨道是 docker，就必须构建 SandboxDockerEnvironment；
    容器不可用时由该环境 fail-closed，绝不能回退到宿主机或新建其他容器。
    """
    if not _in_child_context():
        return False
    return (_MODE.get() or _config_default()) == SANDBOX_DOCKER


def effective_mode() -> Optional[str]:
    """``None`` = run as-is; ``docker``; ``local``; ``user`` = the setpriv/runuser track below."""
    if not _in_child_context():
        return None
    task_mode = _MODE.get()
    mode = task_mode or _config_default()
    if mode == SANDBOX_LOCAL:
        return SANDBOX_LOCAL
    from agent import subagent_sandbox_docker

    if subagent_sandbox_docker.available():
        return SANDBOX_DOCKER
    if task_mode == SANDBOX_DOCKER:  # explicit request: fail closed, never silently run elsewhere
        return _REFUSED
    if _resolve() is None:  # no docker track and no subagent_user: the pre-patch behaviour
        return None
    _warn_once("docker_fallback", "subagent_sandbox: sandbox container unavailable; using the subagent_user track.")
    return _USER_TRACK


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


def local_memory_cap_active() -> bool:
    """当前终端命令是否属于 local 轨道的 delegate_task 子代理（需要 2 GiB 内存硬上限）。"""
    return effective_mode() == SANDBOX_LOCAL


def _find_systemd_run() -> Optional[str]:
    """定位 systemd-run：优先固定路径，再退回 PATH（NixOS 等非 FHS 布局）。"""
    for candidate in ("/usr/bin/systemd-run", "/bin/systemd-run"):
        if os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("systemd-run")


def _find_prlimit() -> Optional[str]:
    """定位 prlimit（util-linux）；缺失时返回 None。"""
    for candidate in ("/usr/bin/prlimit", "/bin/prlimit"):
        if os.access(candidate, os.X_OK):
            return candidate
    return shutil.which("prlimit")


def _systemd_system_scope_ready() -> bool:
    """当前进程能否直接向 system manager 创建 transient scope（仅 root + systemd 启动后）。"""
    if os.name != "posix" or not sys.platform.startswith("linux"):
        return False
    if not hasattr(os, "geteuid") or os.geteuid() != 0:
        return False
    return os.path.isdir("/run/systemd/system")


@functools.lru_cache(maxsize=8)
def _systemd_run_no_expand_supported(binary: str) -> bool:
    """systemd >= 254 支持 --expand-environment=no；老版本会拒绝该参数。

    只探测一次（按二进制路径缓存）：子进程 argv 里可能带 ``$``，必须阻止
    systemd-run 在交给 bash 之前自行展开变量。
    """
    try:
        result = subprocess.run([binary, "--help"], capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.SubprocessError):
        return False
    return "--expand-environment" in (result.stdout + result.stderr)


def _local_memory_scope_prefix() -> Optional[list[str]]:
    """返回 systemd-run 作用域前缀（已含 ``--``），不可用时返回 None。

    用 system manager 的 ``--scope``（root 网关）而非 ``--user``：不依赖用户 D-Bus，
    且 scope 位于 system.slice，OOM 只杀该 scope 内的子进程，不会波及网关 cgroup。
    """
    if not _systemd_system_scope_ready():
        return None
    binary = _find_systemd_run()
    if binary is None:
        return None
    prefix = [binary, "--scope", "--quiet", "--collect"]
    if _systemd_run_no_expand_supported(binary):
        prefix.append("--expand-environment=no")
    prefix += [
        "--property", "MemoryAccounting=yes",
        "--property", f"MemoryMax={LOCAL_MEMORY_MAX_BYTES}",
        "--property", "MemorySwapMax=0",
        "--",
    ]
    return prefix


def memory_capped_argv(argv: list[str]) -> list[str]:
    """给宿主机上跑的 local 子代理命令 argv 加上 2 GiB 内存硬上限。

    只在 local 轨道子代理上下文生效；主会话、docker 轨道和普通 CLI 原样返回。
    优先 ``systemd-run --scope -p MemoryMax=2G``（cgroup v2 物理内存硬上限，超限立刻
    OOM 杀掉该 scope）；宿主机没有 systemd 时退回 ``prlimit --as=2G``（虚拟地址空间上限，
    对 python/git/pytest 等正常进程无影响）。两者都不可用时只告警一次，不阻断命令。
    """
    if not argv or not local_memory_cap_active():
        return argv
    prefix = _local_memory_scope_prefix()
    if prefix is not None:
        return [*prefix, *argv]
    prlimit = _find_prlimit()
    if prlimit is not None:
        return [prlimit, f"--as={LOCAL_MEMORY_MAX_BYTES}", "--", *argv]
    _warn_once("local_memory", "subagent_sandbox: neither systemd-run nor prlimit is available; "
               "local subagent commands run without the 2 GiB memory cap.")
    return argv


def wrap_terminal_command(command: str, cwd: str = "", workdir: Optional[str] = None) -> str:
    """Rewrite *command* to execute as the sandbox user when the sandbox is active.

    Returns *command* unchanged otherwise (main sessions, cron, control-plane
    ``_host_local`` calls, the ``local`` track, and every context where the gate conditions
    fail). The result is a single valid shell command line: the caller embeds it in the
    backend's wrapper exactly as it would the raw command. ``workdir`` (an explicit per-call
    working directory) is what the docker track maps into the container, else ``cwd``; the
    subagent_user track inherits it from the backend's own ``cd`` like any host command.
    """
    mode = effective_mode()
    if mode is None or mode == SANDBOX_LOCAL:
        return command
    if mode == _REFUSED:
        from agent.subagent_sandbox_docker import refuse_command

        return refuse_command("the sandbox container is not available; report back so the parent fixes it.")
    if mode == SANDBOX_DOCKER:
        from agent import subagent_sandbox_docker

        return subagent_sandbox_docker.wrap(command, workdir or cwd)
    sb = _resolve()
    if sb is None:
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
