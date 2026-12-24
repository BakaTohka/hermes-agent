"""Docker track of the delegate_task terminal sandbox (site-local, patch F).

``agent.subagent_sandbox`` decides WHERE a delegate_task child's model-facing terminal command
runs; this module executes the ``"docker"`` track inside the persistent unprivileged container
``hermes-sandbox`` (built and started by ``~/.hermes/sandbox/manage.sh``) with ``docker exec``.

Isolation is the container's, not this module's: it mounts ONLY the host workspace
(``<HERMES_HOME>/sandbox-workspace`` -> ``/workspace``), runs as a non-root user without
capabilities, and never sees ``/root/.hermes``, the host keys or the docker socket.
``resolve()`` refuses a container that is not running, runs as root, is privileged, or mounts
anything else under HERMES_HOME / a docker socket, so a misconfigured container can never be
taken for the sandbox.

Secrets slot: ``<HERMES_HOME>/keys/sandbox.env`` (``KEY=VALUE`` lines, docker ``--env-file``
syntax, values unquoted; absent = nothing injected) is handed to every ``docker exec`` via
``--env-file``. The docker CLI reads the file itself, so a value never appears in a host
process's argv, in the workspace, or in a log.

Process lifetime: killing the host-side ``docker exec`` client does NOT stop the command inside
the container, so the wrapper adds two guards. In the container the command runs in its own
session and publishes its pgid in ``/tmp/hermes-exec-<tag>``; on the host a detached babysitter
watches the wrapper and, once the wrapper is gone (timeout, ``/stop``, process kill, gateway
death), runs one more ``docker exec`` that TERM/KILLs that pgid. A finished command removes its
own tag, so the babysitter then finds nothing to kill and exits at once.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import stat
import subprocess
import time
import uuid
from typing import Any, Optional

logger = logging.getLogger("agent.subagent_sandbox_docker")

DEFAULT_CONTAINER = "hermes-sandbox"
DEFAULT_WORKSPACE_NAME = "sandbox-workspace"  # under HERMES_HOME; the ONLY host path mounted
ENV_FILE_RELPATH = os.path.join("keys", "sandbox.env")  # optional fine-grained secrets for the sandbox
CONTAINER_WORKSPACE = "/workspace"
CONTAINER_ENV_MARKER = "HERMES_SANDBOX=docker"  # lets a child confirm its track in one echo
INSPECT_TIMEOUT_SECS = 8.0
_CACHE_TTL_SECS = 30.0
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_REFUSED_EXIT = 125  # not 126: Hermes pairs that code with a "file not executable" hint

_WARNED: set[str] = set()
_cache: tuple[float, Optional[dict[str, Any]]] = (0.0, None)


def _warn_once(key: str, msg: str, *args: Any) -> None:
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(msg, *args)


def _hermes_home() -> str:
    try:
        from hermes_constants import get_hermes_home

        return str(get_hermes_home())
    except Exception:
        return os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")


def _settings() -> dict[str, str]:
    """``delegation.sandbox_container`` / ``delegation.sandbox_workspace`` (both optional)."""
    home = _hermes_home()
    container, workspace = DEFAULT_CONTAINER, os.path.join(home, DEFAULT_WORKSPACE_NAME)
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly().get("delegation") or {}
        container = str(cfg.get("sandbox_container") or container).strip() or DEFAULT_CONTAINER
        workspace = str(cfg.get("sandbox_workspace") or workspace).strip() or workspace
    except Exception:
        logger.debug("subagent_sandbox_docker: delegation config unreadable", exc_info=True)
    return {"container": container, "workspace": os.path.realpath(workspace), "home": os.path.realpath(home)}


def _env_file(settings: dict[str, str]) -> Optional[str]:
    """The secrets file when present; never an error when absent."""
    path = os.path.join(settings["home"], ENV_FILE_RELPATH)
    try:
        st = os.stat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        _warn_once("env_file_type", "subagent_sandbox_docker: %s is not a regular file; not injected.", path)
        return None
    if st.st_mode & 0o077:
        _warn_once("env_file_mode", "subagent_sandbox_docker: %s is readable by group/others; chmod 600 it.", path)
    return path


def _inspect(settings: dict[str, str]) -> Optional[dict[str, Any]]:
    """Container state when it is usable as the sandbox, else None (reason logged once)."""
    docker = shutil.which("docker")
    name = settings["container"]
    if not docker or not _NAME_RE.match(name):
        _warn_once("docker", "subagent_sandbox_docker: docker CLI or a valid delegation.sandbox_container is missing.")
        return None
    try:
        proc = subprocess.run(
            [docker, "inspect", "--type", "container", name],
            capture_output=True, text=True, timeout=INSPECT_TIMEOUT_SECS,
        )
    except (OSError, subprocess.SubprocessError):
        _warn_once("inspect", "subagent_sandbox_docker: `docker inspect %s` failed; sandbox inactive.", name)
        return None
    if proc.returncode != 0:
        _warn_once("missing", "subagent_sandbox_docker: container %r not found; run ~/.hermes/sandbox/manage.sh up.", name)
        return None
    try:
        data = json.loads(proc.stdout)[0]
    except (ValueError, IndexError, TypeError, KeyError):
        _warn_once("inspect_json", "subagent_sandbox_docker: unreadable `docker inspect %s` output.", name)
        return None
    if not (data.get("State") or {}).get("Running"):
        _warn_once("stopped", "subagent_sandbox_docker: container %r is not running; sandbox inactive.", name)
        return None
    user = str((data.get("Config") or {}).get("User") or "").split(":")[0]
    if user in ("", "root", "0"):
        _warn_once("root", "subagent_sandbox_docker: container %r runs as root; refusing to use it as the sandbox.", name)
        return None
    if (data.get("HostConfig") or {}).get("Privileged"):
        _warn_once("privileged", "subagent_sandbox_docker: container %r is privileged; refusing to use it.", name)
        return None
    home = settings["home"].rstrip("/") + "/"
    workspace = settings["workspace"].rstrip("/") + "/"
    for mnt in data.get("Mounts") or []:
        src = os.path.realpath(str(mnt.get("Source") or ""))
        dst = str(mnt.get("Destination") or "")
        under_home = src == settings["home"] or src.startswith(home)
        is_workspace = src == settings["workspace"] or src.startswith(workspace)
        bad = (
            "docker.sock" in src or "docker.sock" in dst or dst in ("", "/")
            or dst == "/root" or dst.startswith("/root/")
            or (under_home and not is_workspace)
        )
        if bad:
            _warn_once("mount", "subagent_sandbox_docker: container %r mounts %s -> %s; refusing to use it.", name, src, dst)
            return None
    return {**settings, "docker": docker, "env_file": _env_file(settings)}


def resolve() -> Optional[dict[str, Any]]:
    """Sandbox container description (30s cached) or None when the docker track is unusable."""
    global _cache
    now = time.monotonic()
    if 0 <= now - _cache[0] < _CACHE_TTL_SECS:
        return _cache[1]
    try:
        info = _inspect(_settings())
    except Exception:
        logger.debug("subagent_sandbox_docker: resolution failed", exc_info=True)
        info = None
    _cache = (now, info)
    return info


def available() -> bool:
    return resolve() is not None


def container_cwd(cwd: str, workspace: str) -> Optional[str]:
    """Container path for a host *cwd* under the workspace; None for every other host path."""
    real = os.path.realpath(cwd or "")
    if real == workspace:
        return CONTAINER_WORKSPACE
    if real.startswith(workspace.rstrip("/") + "/"):
        return CONTAINER_WORKSPACE + real[len(workspace.rstrip("/")):]
    return None


def _container_script(command: str, tag: str, note: str) -> str:
    q = shlex.quote
    tag_file = f"/tmp/hermes-exec-{tag}"
    inner = (f"printf '%s\\n' {q(note)} >&2; {command}") if note else command
    return (
        f"setsid bash -c {q(inner)} & __hermes_p=$!\n"
        f"printf '%s' \"-$__hermes_p\" > {q(tag_file)} || {{ kill -KILL -- \"-$__hermes_p\" 2>/dev/null; exit {_REFUSED_EXIT}; }}\n"
        '{ wait "$__hermes_p"; } 2>/dev/null; __hermes_rc=$?\n'
        f"rm -f {q(tag_file)}\n"
        'exit "$__hermes_rc"\n'
    )


def _babysitter_script(docker: str, container: str, tag_file: str) -> str:
    """Runs detached on the host: once the wrapper pid ($1) is gone, kill the container-side pgid."""
    q = shlex.quote
    kill_side = (
        f"g=$(cat {q(tag_file)} 2>/dev/null); if [ -n \"$g\" ]; then kill -TERM -- \"$g\" 2>/dev/null; sleep 3; "
        f"kill -KILL -- \"$g\" 2>/dev/null; fi; rm -f {q(tag_file)}; true"
    )
    # sleep 1 before the kill: a wrapper killed right at startup must lose to the tag write above.
    return (
        f'while kill -0 "$1" 2>/dev/null; do sleep 1; done; sleep 1; '
        f"{q(docker)} exec {q(container)} bash -c {q(kill_side)}"
    )


def wrap(command: str, cwd: str = "", info: Optional[dict[str, Any]] = None) -> str:
    """Rewrite *command* into one shell command line that runs it inside the sandbox container."""
    info = info or resolve()
    if info is None:
        return command
    q = shlex.quote
    in_cwd = container_cwd(cwd, info["workspace"])
    note = ""
    if cwd and in_cwd is None:
        note = (
            f"[subagent-sandbox] cwd {cwd} is not under {info['workspace']}; running in {CONTAINER_WORKSPACE} "
            f"(= host {info['workspace']}). Host paths, /root/.hermes and host keys are not visible in the "
            f"container hermes-sandbox."
        )
    docker, container = info["docker"], info["container"]
    tag = uuid.uuid4().hex[:12]
    tag_file = f"/tmp/hermes-exec-{tag}"
    args = [docker, "exec"]
    if in_cwd:
        args += ["-w", in_cwd]
    args += ["-e", CONTAINER_ENV_MARKER]
    if info.get("env_file"):
        args += ["--env-file", info["env_file"]]
    args += [container, "bash", "-c", _container_script(command, tag, note)]
    # Own session when possible: the wrapper's process group is what a timeout / stop kills.
    setsid = shutil.which("setsid")
    line = " ".join(shlex.quote(a) for a in args)
    return (
        f"{line} & __hermes_d=$!\n"
        # Double fork: the babysitter must not be the wrapper's descendant, or a timeout that kills the
        # wrapper's whole process tree (not just its group) would take the babysitter with it.
        f"( {q(setsid)} bash -c {q(_babysitter_script(docker, container, tag_file))} _ \"$$\" >/dev/null 2>&1 & )\n"
        'wait "$__hermes_d"; exit $?'
    )


def refuse_command(reason: str) -> str:
    """A command line that does nothing but explain why the sandbox refused to run."""
    return f"printf '%s\\n' {shlex.quote('[subagent-sandbox] ' + reason)} >&2; exit {_REFUSED_EXIT}"
