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

【中文说明】
职责：执行 delegate_task 终端沙箱的 docker 轨道（本机专用，patch F）。``agent.subagent_sandbox``
只决定子代理的命令“在哪里跑”，本模块负责把它放进常驻的非特权容器 ``hermes-sandbox`` 执行。

- 隔离靠容器本身：只挂载宿主机工作目录（``<HERMES_HOME>/sandbox-workspace`` -> ``/workspace``），
  以非 root、无 capabilities 运行，容器内看不到 ``/root/.hermes``、宿主机密钥和 docker socket。
- ``resolve()`` 的安全闸：容器未运行、以 root 运行、带特权，或挂载了 HERMES_HOME 下除工作目录
  以外的路径 / docker.sock / ``/root`` 时一律拒绝，防止把配错的容器当成沙箱。
- 密钥注入：``<HERMES_HOME>/keys/sandbox.env``（docker ``--env-file`` 格式，可缺省）交给
  ``docker exec --env-file``；文件由 docker CLI 自己读取，密钥值不会进入宿主机进程参数、
  工作目录或日志。
- 进程清理：杀掉宿主机侧的 ``docker exec`` 客户端不会停止容器内的命令，所以有两道保险——
  容器内命令放进独立 session，并把 pgid 写入 ``/tmp/hermes-exec-<tag>``；宿主机侧再起一个
  脱离 wrapper 进程树的 babysitter，wrapper 消失（超时、/stop、被杀、gateway 退出）后
  再 ``docker exec`` 一次，对该 pgid 发 TERM/KILL。命令正常结束会自删 tag，babysitter
  无可杀对象随即退出。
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

from terminal_backends.docker import DockerEnvironment
from terminal_backends.environment import BaseEnvironment, EnvironmentConnectionError
from terminal_backends.environment_output import _popen_bash
from terminal_backends.remote_common import bash_argv, record_exec_group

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
    """同一 key 的告警只输出一次，避免每次工具调用都重复刷日志。"""
    if key not in _WARNED:
        _WARNED.add(key)
        logger.warning(msg, *args)


def _hermes_home() -> str:
    """Hermes 主目录：优先走 hermes_constants；取不到时退回 $HERMES_HOME 或 ~/.hermes。"""
    try:
        from hermes_constants import get_hermes_home

        return str(get_hermes_home())
    except Exception:
        return os.environ.get("HERMES_HOME") or os.path.expanduser("~/.hermes")


def _settings() -> dict[str, str]:
    """``delegation.sandbox_container`` / ``delegation.sandbox_workspace`` (both optional).

    中文：读取这两项可选配置（容器名、宿主机工作目录），缺省为 hermes-sandbox 与
    <home>/sandbox-workspace；配置读不出来时记 debug 日志并沿用默认值，不让沙箱解析因配置问题失败。
    """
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
    """The secrets file when present; never an error when absent.

    中文：密钥文件存在则返回其路径；不存在不是错误（返回 None，即不注入任何变量）。
    边界：不是普通文件则不注入；组/其他用户可读只告警一次，仍然注入。
    """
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
    """Container state when it is usable as the sandbox, else None (reason logged once).

    中文：容器可作为沙箱使用时返回其描述，否则返回 None，原因只告警一次。
    检查顺序：docker CLI 与容器名合法 -> inspect 成功 -> 正在运行 -> 非 root -> 非特权
    -> 挂载点安全（见下方循环）。
    """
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
        # 宿主机源路径在 HERMES_HOME 下、但不是工作目录（或其子目录）时属于越界挂载。
        under_home = src == settings["home"] or src.startswith(home)
        is_workspace = src == settings["workspace"] or src.startswith(workspace)
        # 任一条件成立即拒绝：挂了 docker.sock、容器内目标为空或根目录、目标落在 /root 下、或越界挂载。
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
    """Sandbox container description (30s cached) or None when the docker track is unusable.

    中文：结果缓存 30 秒（失败结果同样缓存，避免每次调用都 docker inspect）；
    解析过程中的任何异常都按“不可用”处理，不向外抛。
    """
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
    """docker 轨道当前是否可用。"""
    return resolve() is not None


class SandboxDockerEnvironment(DockerEnvironment):
    """把 delegate_task 的 docker 轨道接入原生 DockerEnvironment 执行链路。

    职责：让 ``terminal``、``read_file``/``write_file``/``patch``/``search_files`` 与
    ``execute_code`` 全部在同一个常驻容器 ``hermes-sandbox`` 内通过 ``docker exec`` 执行，
    彻底消除宿主机 root 读写。

    边界与防坑：
    - 只绑定 :func:`resolve` 安全闸校验过的现有容器，绝不新建/替换容器；
    - ``uses_host_filesystem = False``，文件工具全部走容器内命令；
    - 只通过 ``docker exec --env-file`` 注入 ``keys/sandbox.env``，不转发任何宿主环境变量；
    - ``cleanup()`` 只清理本环境启动的子进程与会话状态，绝不 stop/rm 共享容器；
    - 容器不可用时构造即抛 :class:`EnvironmentConnectionError`，fail-closed 不回退宿主机。
    """

    uses_host_filesystem = False
    # 禁止 profile-scoped passthrough：容器内只应有 sandbox.env 显式声明的变量。
    _profile_scoped_passthrough = False
    _passwordless_sudo_probe_supported = False

    def __init__(self, *, cwd: str = CONTAINER_WORKSPACE, timeout: int = 180,
                 task_id: str = "default", **_ignored: Any):
        info = resolve()
        if info is None:
            raise EnvironmentConnectionError(
                "subagent-sandbox: the sandbox container is not available; refusing to run "
                "docker-track delegate_task work on the host. Start hermes-sandbox "
                "(~/.hermes/sandbox/manage.sh up) and retry."
            )
        # 跳过 DockerEnvironment.__init__：它会创建/复用新容器；这里只绑定现有容器，
        # 仅调用 BaseEnvironment.__init__ 建立会话快照/cwd 跟踪等公共状态。
        BaseEnvironment.__init__(self, cwd=CONTAINER_WORKSPACE, timeout=timeout)
        self._task_id = task_id
        self._docker_exe = info["docker"]
        self._container_id = info["container"]  # 容器名可直接交给 docker exec
        self._sandbox_env_file = info.get("env_file")
        self._persistent = True  # 共享容器常驻，本对象跨轮次复用（子代理退出时由清理逻辑摘除缓存）
        self._persist_across_processes = False  # 不参与跨进程复用，也不触发重建
        self._session_scoped = False
        self._forward_env = []
        self._env = {}
        self._init_unset_passthrough_names = ()
        self._init_env_values = {}
        self._workspace_dir = None
        self._home_dir = None
        self._sandbox_mounts = []
        self._image = ""
        self._image_pinned = False
        self._labels = {}
        self.init_session()

    def _resolve_passthrough_env(self) -> tuple[dict[str, str], set[str]]:
        """禁用宿主环境变量透传：容器变量只来自 --env-file 与固定标记。"""
        return {}, set()

    def _run_bash(self, cmd_string: str, *, login: bool = False,
                  timeout: int = 120, stdin_data: str | None = None) -> Any:
        """在共享容器内执行命令：仅附带 --env-file 与沙箱标记，不转发宿主环境变量。"""
        assert self._container_id, "Sandbox container not bound"
        cmd = [self._docker_exe, "exec", "-w", "/"]
        if stdin_data is not None:
            cmd.append("-i")
        if self._sandbox_env_file:
            cmd.extend(["--env-file", self._sandbox_env_file])
        cmd.extend(["-e", CONTAINER_ENV_MARKER])
        pidfile = f"{self.get_temp_dir().rstrip('/')}/.hermes-exec-{uuid.uuid4().hex}.pid"
        cmd.extend([self._container_id, *bash_argv(record_exec_group(cmd_string, pidfile), login)])
        proc = _popen_bash(cmd, stdin_data)
        proc._hermes_exec_pidfile = pidfile  # ty: ignore[missing-attribute]  # kill metadata, not a pipe
        return proc

    def _recreate_container(self) -> bool:
        """共享容器不可替换：容器消失时保持 fail-closed，绝不新建容器。"""
        return False

    def cleanup(self, *, force_remove: bool = False):
        """只清理本环境的子进程/会话状态；绝不 stop/rm 共享的 hermes-sandbox 容器。"""
        try:
            self.stop_all_processes()
        except Exception:
            logger.debug("subagent_sandbox_docker: stop_all_processes failed", exc_info=True)
        # 丢弃容器句柄：清理后若被误用会立即失败（fail-closed），且 __del__ 再次调用是幂等的。
        self._container_id = None


def container_cwd(cwd: str, workspace: str) -> Optional[str]:
    """Container path for a host *cwd* under the workspace; None for every other host path.

    中文：先对 cwd 做 realpath，防止用符号链接绕过“必须在工作目录下”的限制；
    工作目录以外的宿主机路径一律返回 None，由调用方决定如何提示。
    """
    real = os.path.realpath(cwd or "")
    if real == workspace:
        return CONTAINER_WORKSPACE
    if real.startswith(workspace.rstrip("/") + "/"):
        return CONTAINER_WORKSPACE + real[len(workspace.rstrip("/")):]
    return None


def _container_script(command: str, tag: str, note: str) -> str:
    """在容器内执行的包装脚本（交给 ``bash -c``）。

    设计要点：用 setsid 把用户命令放进独立 session，并把 pgid（负的 pid）写入 tag 文件，
    供宿主机侧 babysitter 事后清理。写 tag 失败意味着无法保证事后可清理，此时直接 KILL
    自己并以拒绝码退出。命令结束时删除 tag 文件并原样返回其退出码；note 非空时
    （例如 cwd 不在工作目录下的提示）先输出到 stderr。
    """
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
    """Runs detached on the host: once the wrapper pid ($1) is gone, kill the container-side pgid.

    中文：在宿主机上脱离 wrapper 运行。轮询 wrapper 的 pid（$1），消失后读出容器内 tag 文件
    里的 pgid，先 TERM、等 3 秒再 KILL，最后删除 tag 文件。
    """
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
    """Rewrite *command* into one shell command line that runs it inside the sandbox container.

    中文：把 command 改写为一条在沙箱容器内执行它的 shell 命令行。边界：
    - docker 轨道不可用（info 为空）时原样返回 command；
    - cwd 在宿主机工作目录下则换算为容器内路径并设为工作目录；否则在容器的 /workspace 运行，
      并把提示写到 stderr；
    - 末尾把 docker exec 放入后台，另起 babysitter（双 fork，见下方注释），最后 wait 并透传退出码。
    """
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
    """A command line that does nothing but explain why the sandbox refused to run.

    中文：生成一条只向 stderr 输出拒绝原因、并以 _REFUSED_EXIT 退出的命令行。
    """
    return f"printf '%s\\n' {shlex.quote('[subagent-sandbox] ' + reason)} >&2; exit {_REFUSED_EXIT}"
