"""Code identity pinned with a session's tool snapshot (``agent/tool_snapshot.py``)."""

import hermes_cli


def test_tool_pin_version_prefers_the_real_commit_sha(monkeypatch):
    """Pin 版本优先取 hermes_cli.version_info 的真实 commit sha，而不是 build_info 的空壳返回值。"""
    from agent import tool_snapshot
    from hermes_cli import version_info

    monkeypatch.setattr(version_info, "get_code_identity", lambda refresh=False: {
        "sha": "abc1234567890abcdef", "short_sha": "abc12345", "version": "1.2.3",
        "source": "git", "commit_date": 1_800_000_000})
    assert tool_snapshot.tool_pin_version() == "abc1234567890abcdef"


def test_tool_pin_version_falls_back_to_version_then_package_version(monkeypatch):
    """没有 commit sha 时用 version_info 的版本号，再失败则回退到包版本。"""
    from agent import tool_snapshot
    from hermes_cli import version_info

    monkeypatch.setattr(version_info, "get_code_identity", lambda refresh=False: {
        "sha": None, "short_sha": None, "version": "1.2.3", "source": "build", "commit_date": None})
    assert tool_snapshot.tool_pin_version() == "1.2.3"

    monkeypatch.setattr(version_info, "get_code_identity", lambda refresh=False: {
        "sha": None, "short_sha": None, "version": None, "source": "unknown", "commit_date": None})
    monkeypatch.setattr(hermes_cli, "__version__", "9.9.9", raising=False)
    assert tool_snapshot.tool_pin_version() == "9.9.9"

    def broken(refresh=False):
        raise RuntimeError("no provenance")

    monkeypatch.setattr(version_info, "get_code_identity", broken)
    assert tool_snapshot.tool_pin_version() == "9.9.9"
