"""Site-local subagent prompt: worker identity + addendum (patch D, ~/.hermes/patches/apply_all.py).

Hermes gives every delegate_task child the stock DEFAULT_AGENT_IDENTITY and skips SOUL.md
("identity belongs to the parent"). Two hooks in the Hermes tree use this module:

- agent/system_prompt.py::_identity_parts -> child_identity(agent): for platform == "subagent"
  agents, the text of ~/.hermes/patches/subagent_identity.md replaces DEFAULT_AGENT_IDENTITY.
- agent/subagents/progress.py::_build_child_system_prompt -> child_prompt_addendum(): appends
  the text of ~/.hermes/patches/subagent_addendum.md (with {{SANDBOX_ENV}} expanded for the
  current sandbox state) plus the optional delegation.system_prompt_suffix config value.

Everything here is best-effort and read-only: a missing file or bad config only drops that
block, and the result is byte-identical for every sibling child (prompt-cache friendly).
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

_ENV_PLAIN = """\
- `terminal` 与 `execute_code` / `read_file` / `write_file` / `patch` 都以当前进程（root）权限运行，可直接读写 `/root/.hermes` 下的文件，无需 sudo，也不用试探权限。
- `execute_code` 的临时文件放 `/root/.hermes/cache/scratch`（其 `TMPDIR` 已指向这里）；`terminal` 的临时文件放 `$TMPDIR` 或 `/tmp`。"""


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


def _sandbox_configured() -> bool:
    """True when delegate_task children's terminal commands run as the sandbox user."""
    try:
        from agent.subagent_sandbox import info

        return info() is not None
    except Exception:
        return False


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


def child_prompt_addendum() -> str:
    """Environment / credential / reporting addendum for the child system prompt."""
    text = _read("subagent_addendum.md")
    if not text:
        return ""
    env = _ENV_SANDBOX if _sandbox_configured() else _ENV_PLAIN
    text = text.replace(_SANDBOX_ENV_TOKEN, env)
    suffix = _config_suffix()
    if suffix:
        text = text + "\n\n" + suffix
    return text
