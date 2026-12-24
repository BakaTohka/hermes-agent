"""Site-local subagent prompt: worker identity + addendum (patch D, ~/.hermes/patches/apply_all.py).

Hermes gives every delegate_task child the stock DEFAULT_AGENT_IDENTITY and skips SOUL.md
("identity belongs to the parent"). Two hooks in the Hermes tree use this module:

- agent/system_prompt.py::_identity_parts -> child_identity(agent): for platform == "subagent"
  agents, the text of ~/.hermes/patches/subagent_identity.md replaces DEFAULT_AGENT_IDENTITY.
- agent/subagents/progress.py::_build_child_system_prompt -> child_prompt_addendum(sandbox):
  appends the text of ~/.hermes/patches/subagent_addendum.md (with {{SANDBOX_ENV}} expanded for
  the child's terminal sandbox track: docker container, host "local", or unprivileged user)
  plus the optional delegation.system_prompt_suffix config value.

Everything here is best-effort and read-only: a missing file or bad config only drops that
block, and the result is byte-identical for every sibling child on the same sandbox track
(prompt-cache friendly).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("agent.subagent_prompt")

_SANDBOX_ENV_TOKEN = "{{SANDBOX_ENV}}"

_ENV_SANDBOX = """\
- `terminal` 工具（以及 `execute_code` 里的 `hermes_tools.terminal()`）跑在降权沙箱用户 `hermes-sub` 下：读不到 `/root` 下任何内容（含 `/root/.hermes`），cwd 在 `/root` 时会自动退到 `/home/hermes-sub`；沙箱里的 `python3` 是系统 Python，没有 Hermes 的依赖；临时文件用 `$TMPDIR`（即 `/home/hermes-sub/tmp`）。
- `execute_code` 的 Python 内核以 root 身份运行，`read_file` / `write_file` / `patch` 也在 root 侧：可直接读写 `/root/.hermes` 下的文件（源码、`workspace/scripts`、`patches` 等），无需 sudo，也不用试探权限。需要在 `/root` 下跑命令（git、脚本）就在 `execute_code` 里用 `subprocess.run([...])`，它以 root 执行。
- `execute_code` 的临时文件放 `/root/.hermes/cache/scratch`（其 `TMPDIR` 已指向这里）。
- 降权 `terminal` 遇到审批会被拦下（网关会话里审批卡片出现在主会话，由用户决定），不要设法绕过；正当的 root 侧读写走 `execute_code` / 文件工具。"""

_ENV_DOCKER = """\
- `terminal` 工具（以及 `execute_code` 里的 `hermes_tools.terminal()`）默认跑在常驻 Docker 容器 `hermes-sandbox` 内（非 root，内存上限 1G）：容器里**看不到宿主机**——`/root/.hermes`、宿主机密钥、`/root/.hermes/hermes-agent`、docker.sock 都不存在，别去试探。
- 容器与宿主机唯一的共享目录：容器内 `/workspace` = 宿主机 `/root/.hermes/sandbox-workspace`。工作文件（克隆的仓库、脚本、输出）一律放在 `/workspace` 下；父会话能在宿主机该路径看到你写的文件。宿主机其它路径在容器里不可用，容器内其它位置（`$HOME`、`/tmp`）是临时的、任务结束不保留。
- 容器内预装 `git`、`python3`（系统 Python，可用 `python3 -m venv` 装 pip 包，没有 Hermes 依赖）、`curl`、`jq` 等；没有 sudo、没有 docker、没有宿主机上的密钥和代理配置。
- `execute_code` 的 Python 内核、`read_file` / `write_file` / `patch` 在宿主机侧以 root 运行（不经过容器），可直接读写 `/root/.hermes` 下的文件；临时文件放 `/root/.hermes/cache/scratch`（其 `TMPDIR` 已指向这里）。需要在宿主机上以 root 跑命令（如 git、脚本）就在 `execute_code` 里用 `subprocess.run([...])`，它以 root 执行——但不要用它绕过沙箱去跑不可信的外部脚本。
- 若配置了沙箱专用密钥文件（`/root/.hermes/keys/sandbox.env`），其中的变量会注入每次 `terminal` 的环境（如 `$GITHUB_TOKEN`）：用变量名引用，绝不回显其值；该文件在容器内不可读。
- 需要宿主机权限的操作（改 Hermes 配置、备份、宿主机运维）本任务做不了：写进汇报交回父会话处理。"""

_ENV_LOCAL = """\
- 本任务由父会话指定 `sandbox="local"`：`terminal` 工具（以及 `execute_code` 里的 `hermes_tools.terminal()`）直接在宿主机以当前进程（root）权限执行，与 `execute_code` / `read_file` / `write_file` / `patch` 相同，可直接读写 `/root/.hermes` 下的文件、做备份和宿主机运维，无需 sudo，也不用试探权限。
- 该权限仅用于任务本身需要的宿主机操作；不要运行不可信的外部脚本或代码。
- `execute_code` 的临时文件放 `/root/.hermes/cache/scratch`（其 `TMPDIR` 已指向这里）；`terminal` 的临时文件放 `$TMPDIR` 或 `/tmp`。"""

_ENV_USER = """\
- `terminal` 工具（以及 `execute_code` 里的 `hermes_tools.terminal()`）跑在降权沙箱用户下（`delegation.subagent_user`）：读不到 `/root` 下任何内容（含 `/root/.hermes`）；沙箱里的 `python3` 是系统 Python，没有 Hermes 的依赖。
- `execute_code` 的 Python 内核以 root 身份运行，`read_file` / `write_file` / `patch` 也在 root 侧：可直接读写 `/root/.hermes` 下的文件，无需 sudo，也不用试探权限。需要在 `/root` 下跑命令（git、脚本）就在 `execute_code` 里用 `subprocess.run([...])`，它以 root 执行。
- `execute_code` 的临时文件放 `/root/.hermes/cache/scratch`（其 `TMPDIR` 已指向这里）。
- 需要宿主机权限的操作（改 Hermes 配置、备份、宿主机运维）本任务做不了：写进汇报交回父会话处理。"""



def _patches_dir() -> Path:
    try:
        from hermes_constants import get_hermes_home

        home = Path(get_hermes_home())
    except Exception:
        home = Path(os.environ.get("HERMES_HOME") or "/root/.hermes")
    return home / "patches"


def _read(name: str) -> str:
    try:
        return (_patches_dir() / name).read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    except Exception:
        logger.warning("subagent_prompt: failed reading %s", name, exc_info=True)
        return ""


def _env_text(sandbox: Optional[str]) -> str:
    """Environment facts for the track this child runs on (agent.subagent_sandbox)."""
    try:
        from agent import subagent_sandbox_docker
        from agent.subagent_sandbox import SANDBOX_LOCAL, child_mode

        if child_mode(sandbox) == SANDBOX_LOCAL:
            return _ENV_LOCAL
        if subagent_sandbox_docker.available():
            return _ENV_DOCKER
        from agent.subagent_sandbox import info as _user_info

        return _ENV_USER if _user_info() is not None else _ENV_DOCKER
    except Exception:
        return _ENV_DOCKER


def _config_suffix() -> str:
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly().get("delegation") or {}
        return str(cfg.get("system_prompt_suffix") or "").strip()
    except Exception:
        return ""


def child_identity(agent: Any) -> Optional[str]:
    """Identity text for a delegate_task child (replaces DEFAULT_AGENT_IDENTITY), else None."""
    if getattr(agent, "platform", None) != "subagent":
        return None
    return _read("subagent_identity.md") or None


def child_prompt_addendum(sandbox: Optional[str] = None) -> str:
    """Environment / credential / reporting addendum for the child system prompt.

    ``sandbox`` is the child's delegate_task track ("docker" | "local"; None = the configured
    default); it only selects which environment facts are stated."""
    text = _read("subagent_addendum.md")
    if not text:
        return ""
    text = text.replace(_SANDBOX_ENV_TOKEN, _env_text(sandbox))
    suffix = _config_suffix()
    if suffix:
        text = text + "\n\n" + suffix
    return text
