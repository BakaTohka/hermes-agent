"""无人值守回合中，按仓库白名单放行常规 ``git push origin main``。

背景：``approval.detection.remote_vcs`` 会在无人值守（cron、unattended wake 等）且
``approvals.<ctx>_mode: deny`` 时拦截所有向 main/master 的推送。这里提供唯一的正向豁免：
命令必须本身就是一次非破坏性的 ``git push origin main``，且目标仓库命中
``approvals.unattended_git_push_repos``（本地仓库绝对路径/``~`` 路径，或 GitHub ``owner/repo``）。
任何 force/delete/all/mirror、复合命令、未知参数，或无法确认仓库的情况都 fail closed。
"""

from __future__ import annotations

import os
import re
import shlex

from approval import context as approval_context

# 仅允许这些不影响推送语义的安全参数；其余参数（含 -f/--force/--delete/--all/--mirror）一律拒绝。
_ALLOWED_PUSH_FLAGS = frozenset({"-u", "--set-upstream", "--no-verify", "-q", "--quiet"})
# 令牌里出现这些 shell 元字符就拒绝，避免把复合命令误判成单条 push。
_SHELL_META = frozenset(";|&<>`$\n\r")


def _split_tokens(command: str) -> list[str] | None:
    """把命令拆成 shell 词；引号解析失败或含未允许的元字符时返回 None（fail closed）。"""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None
    if not tokens:
        return None
    for token in tokens:
        if token == "&&":
            continue
        if any(ch in _SHELL_META for ch in token):
            return None
    return tokens


def _resolve_dir(path: str, base: str | None) -> str | None:
    """把路径（支持 ``~`` 与相对路径）解析成真实绝对路径；无法解析时返回 None。"""
    if not isinstance(path, str) or not path.strip():
        return None
    expanded = os.path.expanduser(path.strip())
    if not os.path.isabs(expanded):
        if not base:
            return None
        expanded = os.path.join(base, expanded)
    return os.path.realpath(expanded)


def _is_git_repo(repo_dir: str) -> bool:
    """判断目录是否是 git 仓库（.git 目录或 worktree 的 .git 文件）。"""
    if not os.path.isdir(repo_dir):
        return False
    git_path = os.path.join(repo_dir, ".git")
    return os.path.isdir(git_path) or os.path.isfile(git_path)


def _parse_plain_main_push(command: str, cwd: str | None) -> str | None:
    """严格解析一次 ``git push origin main``，返回目标仓库目录；不满足形式返回 None。

    允许的形式只有：可选的 ``cd <dir> &&`` 前缀、``git`` 的可选 ``-C <dir>``、若干安全参数、
    远端 ``origin`` 与唯一 refspec ``main``。多命令、其他远端/分支或任何破坏性参数都不放行。
    """
    if not isinstance(command, str) or not command.strip() or "\n" in command or "\r" in command:
        return None
    tokens = _split_tokens(command)
    if not tokens:
        return None

    cd_dir = None
    if tokens[0] == "cd":
        if len(tokens) < 4 or tokens[2] != "&&":
            return None
        cd_dir = tokens[1]
        tokens = tokens[3:]
        if any(t == "&&" for t in tokens):
            return None
    elif any(t == "&&" for t in tokens):
        return None

    if not tokens or tokens[0] != "git":
        return None

    index = 1
    dash_c_dir = None
    # git 全局选项只允许一个 -C <dir>，避免其他全局选项改变仓库/配置。
    while index < len(tokens) and tokens[index].startswith("-"):
        if tokens[index] == "-C" and index + 1 < len(tokens):
            if dash_c_dir is not None:
                return None
            dash_c_dir = tokens[index + 1]
            index += 2
        else:
            return None
    if index >= len(tokens) or tokens[index] != "push":
        return None
    index += 1

    while index < len(tokens) and tokens[index].startswith("-"):
        if tokens[index] not in _ALLOWED_PUSH_FLAGS:
            return None
        index += 1

    # 远端和 refspec 必须恰好是 origin main，且后面不能再有别的参数。
    if len(tokens) - index != 2 or tokens[index] != "origin" or tokens[index + 1] != "main":
        return None

    base = cwd
    if cd_dir is not None:
        base = _resolve_dir(cd_dir, base)
        if base is None:
            return None
    if dash_c_dir is not None:
        repo_dir = _resolve_dir(dash_c_dir, base)
    else:
        repo_dir = _resolve_dir(".", base) if base else None
    if repo_dir is None or not _is_git_repo(repo_dir):
        return None
    return repo_dir


def _github_slug(url: str) -> str | None:
    """把 GitHub 远端地址归一化成小写 ``owner/repo``；非 GitHub 地址返回 None。"""
    if not isinstance(url, str):
        return None
    raw = url.strip()
    if not raw:
        return None
    match = re.match(r"^(?:[^@/\s]+@)?github\.com:(?P<path>.+)$", raw, re.IGNORECASE)
    if not match:
        match = re.match(
            r"^(?:ssh|git|https?)://(?:[^@/\s]+@)?(?:www\.)?github\.com(?::\d+)?/(?P<path>.+)$",
            raw,
            re.IGNORECASE,
        )
    if not match:
        match = re.match(r"^(?:www\.)?github\.com/(?P<path>.+)$", raw, re.IGNORECASE)
    if not match:
        return None
    path = match.group("path").strip("/")
    if path.lower().endswith(".git"):
        path = path[:-4]
    parts = [part for part in path.split("/") if part]
    if len(parts) < 2:
        return None
    return f"{parts[0]}/{parts[1]}".lower()


def _entry_slug(entry: str) -> str | None:
    """解析白名单里的 GitHub 条目（``owner/repo`` 或完整 GitHub URL）。"""
    value = entry.strip()
    if "://" in value or value.startswith("git@") or value.lower().startswith(("github.com/", "www.github.com/")):
        return _github_slug(value)
    if value.lower().endswith(".git"):
        value = value[:-4]
    parts = value.split("/")
    if len(parts) == 2 and all(parts):
        return f"{parts[0]}/{parts[1]}".lower()
    return None


def _origin_url(repo_dir: str) -> str | None:
    """读取仓库 ``origin`` 的 URL；只读 ``.git/config``，无法读取或缺失时返回 None。"""
    git_path = os.path.join(repo_dir, ".git")
    if os.path.isfile(git_path):
        try:
            with open(git_path, encoding="utf-8", errors="replace") as handle:
                first_line = handle.readline().strip()
        except OSError:
            return None
        if not first_line.lower().startswith("gitdir:"):
            return None
        git_dir = first_line.split(":", 1)[1].strip()
        if not os.path.isabs(git_dir):
            git_dir = os.path.join(repo_dir, git_dir)
    else:
        git_dir = git_path
    config_path = os.path.join(git_dir, "config")
    try:
        with open(config_path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return None
    section = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section != 'remote "origin"':
            continue
        key, sep, value = line.partition("=")
        if sep and key.strip().lower() == "url":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            return value
    return None


def _allowed_repo_entries() -> list[str]:
    """读取 ``approvals.unattended_git_push_repos``；配置缺失/损坏/读取失败时返回空表（拒绝）。"""
    try:
        config = approval_context._get_approval_config()
    except Exception:
        return []
    # FailedConfigRead 是 dict 子类，但带 read_error；读取失败时不能信任其中的白名单。
    if not isinstance(config, dict) or getattr(config, "read_error", None) is not None:
        return []
    raw = config.get("unattended_git_push_repos")
    if not isinstance(raw, list):
        return []
    return [item.strip() for item in raw if isinstance(item, str) and item.strip()]


def is_allowed_unattended_default_branch_push(command: str, cwd: str | None = None) -> bool:
    """无人值守回合的常规 main 推送是否命中仓库白名单。

    仅当命令严格等于一次非破坏性的 ``git push origin main``，且目标仓库路径或 ``origin``
    的 GitHub ``owner/repo`` 命中配置条目时返回 True；其他一切情况返回 False。
    """
    repo_dir = _parse_plain_main_push(command, cwd)
    if repo_dir is None:
        return False
    entries = _allowed_repo_entries()
    if not entries:
        return False
    origin_slug = None
    for entry in entries:
        # 路径条目：必须是绝对路径或 ~ 路径，解析后与仓库真实路径完全一致。
        if entry.startswith(("/", "~")):
            if _resolve_dir(entry, None) == repo_dir:
                return True
            continue
        # 远端条目：按 GitHub owner/repo 比较（大小写不敏感）。
        if origin_slug is None:
            url = _origin_url(repo_dir)
            origin_slug = _github_slug(url) if url else ""
        wanted = _entry_slug(entry)
        if wanted and origin_slug == wanted:
            return True
    return False
