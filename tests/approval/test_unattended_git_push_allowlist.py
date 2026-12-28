"""无人值守模式下按仓库白名单放行 ``git push origin main`` 的定向测试。"""

import pytest

from approval import context as approval_context
from approval.gate import check_all_command_guards
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_context import clear_session_vars, set_session_vars


@pytest.fixture
def unattended_turn(monkeypatch):
    """绑定一个无人值守的唤醒回合，并让 unattended_mode 保持默认的 deny。"""
    for name in ("HERMES_CRON_SESSION", "HERMES_SINGLE_QUERY_SESSION", "HERMES_INTERACTIVE", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval_context, "_get_unattended_approval_mode", lambda: "deny")
    event = MessageEvent(
        text="wake",
        source=SessionSource(platform=Platform.TELEGRAM, chat_id="1"),
        internal=True,
    )
    event.set_turn_origin("kanban_wake")
    token = set_session_vars(
        platform="telegram", chat_id="1", session_key="agent:main:telegram:dm:1", turn_event=event
    )
    yield
    clear_session_vars(token)


def _allow_repos(monkeypatch, entries):
    """把 approvals.unattended_git_push_repos 注入当前配置读取器。"""
    monkeypatch.setattr(
        approval_context,
        "_get_approval_config",
        lambda: {"deny": [], "unattended_mode": "deny", "unattended_git_push_repos": entries},
    )


def _make_repo(tmp_path, origin: str, name: str = "repo"):
    """构造带 origin 远端的最小 git 仓库目录（审批只需读取 .git/config）。"""
    repo = tmp_path / name
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "config").write_text(
        f'[core]\n\tbare = false\n[remote "origin"]\n\turl = {origin}\n', encoding="utf-8"
    )
    return repo


def test_allowlisted_github_slug_permits_plain_push(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Blog.git")
    _allow_repos(monkeypatch, ["BakaTohka/Blog"])
    assert check_all_command_guards("git push origin main", "local", cwd=str(repo))["approved"] is True
    assert check_all_command_guards("git push -u origin main", "local", cwd=str(repo))["approved"] is True
    assert check_all_command_guards("git push --no-verify origin main", "local", cwd=str(repo))["approved"] is True


def test_allowlisted_github_slug_matches_https_url_case_insensitively(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "https://github.com/bakatohka/blog.git")
    _allow_repos(monkeypatch, ["BakaTohka/Blog"])
    assert check_all_command_guards("git push origin main", "local", cwd=str(repo))["approved"] is True


def test_allowlisted_path_permits_dash_c_and_cd_forms(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:Someone/Other.git")
    _allow_repos(monkeypatch, [str(repo)])
    assert check_all_command_guards(f"git -C {repo} push origin main", "local", cwd=str(tmp_path))["approved"] is True
    assert check_all_command_guards(f"cd {repo} && git push origin main", "local", cwd=str(tmp_path))["approved"] is True


def test_non_allowlisted_repo_is_still_denied(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Other.git")
    _allow_repos(monkeypatch, ["BakaTohka/Blog"])
    result = check_all_command_guards("git push origin main", "local", cwd=str(repo))
    assert result["approved"] is False
    assert "remote repository" in result["message"] and "approvals.unattended_mode" in result["message"]


def test_allowlist_requires_matching_origin_or_path(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Blog.git")
    # 路径白名单不匹配另一个目录，且远端也不匹配时拒绝。
    other = tmp_path / "other"
    other.mkdir()
    _allow_repos(monkeypatch, [str(other)])
    assert check_all_command_guards("git push origin main", "local", cwd=str(repo))["approved"] is False


@pytest.mark.parametrize(
    "command",
    [
        "git push --force origin main",
        "git push -f origin main",
        "git push --force-with-lease origin main",
        "git push origin +main",
        "git push origin :main",
        "git push origin --delete main",
        "git push --all origin",
        "git push --mirror origin",
        "git push origin main && git push origin main",
        "git push origin main; git push origin main",
        f"cd {{repo}} && git push origin main && echo ok",
    ],
)
def test_destructive_or_compound_pushes_stay_denied(tmp_path, unattended_turn, monkeypatch, command):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Blog.git")
    _allow_repos(monkeypatch, ["BakaTohka/Blog", str(repo)])
    command = command.format(repo=repo)
    assert check_all_command_guards(command, "local", cwd=str(repo))["approved"] is False


def test_other_remote_writes_are_not_waved_through(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Blog.git")
    _allow_repos(monkeypatch, ["BakaTohka/Blog"])
    assert check_all_command_guards("gh pr merge 1", "local", cwd=str(repo))["approved"] is False
    assert check_all_command_guards("git push origin main && gh pr merge 1", "local", cwd=str(repo))["approved"] is False


def test_missing_or_malformed_allowlist_denies(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Blog.git")
    for entries in (None, [], "BakaTohka/Blog", [123]):
        _allow_repos(monkeypatch, entries)
        assert check_all_command_guards("git push origin main", "local", cwd=str(repo))["approved"] is False


def test_no_cwd_fails_closed(tmp_path, unattended_turn, monkeypatch):
    _allow_repos(monkeypatch, ["BakaTohka/Blog"])
    assert check_all_command_guards("git push origin main", "local")["approved"] is False


def test_feature_branch_push_remains_allowed(tmp_path, unattended_turn, monkeypatch):
    repo = _make_repo(tmp_path, "git@github.com:BakaTohka/Blog.git")
    _allow_repos(monkeypatch, [])
    assert check_all_command_guards("git push origin feature-x", "local", cwd=str(repo))["approved"] is True
