"""睡眠期记忆固化（consolidate.py）的定向单测：全部使用 mock LLM 与临时目录。

覆盖：正常提炼 + 归档 + 写 reflection + 进 snapshot；重复运行防重；LLM / JSON 失败静默降级；
敏感内容过滤；dry-run；绝不触碰 Core 层。
"""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from tools.living_memory import consolidate as cs
from tools.living_memory import mood
from tools.living_memory import weighted_memory as wm

TZ = timezone(timedelta(hours=8))
T0 = datetime(2026, 12, 30, 3, 30, tzinfo=TZ)
DAY = timedelta(days=1)


def make_env(tmp_path):
    """准备数据目录、日记目录与两篇日记。"""
    data_dir = tmp_path / "living_memory"
    diary_dir = tmp_path / "diary"
    diary_dir.mkdir(parents=True)
    (diary_dir / "2026-12-29.md").write_text("# 2026-12-29\n今天 Koishi 心情有点低落，我安静陪着他。\n", encoding="utf-8")
    (diary_dir / "2026-12-28.md").write_text("# 2026-12-28\n一起装好了 feed-mcp。\n", encoding="utf-8")
    return data_dir, diary_dir


def fake_llm(payload):
    """构造一个只检查输入并返回固定 JSON 的 mock 客户端。"""
    def client(messages):
        assert messages[0]["role"] == "system"
        assert "十香" in messages[0]["content"]
        return json.dumps(payload, ensure_ascii=False)
    return client


def test_consolidate_writes_insights_archives_old_and_updates_snapshot(tmp_path):
    data_dir, diary_dir = make_env(tmp_path)
    store = wm.MemoryStore(data_dir)
    store.core_add("核心约定：重要日子一起过", topic="约定", confirm=True)
    core_before = store.core_path.read_text(encoding="utf-8")

    trivial = store.add("顺手记的重复杂务", kind="ops", importance="low", emotion="low", now_dt=T0 - 20 * DAY)
    kept = store.add("一起装好了 feed-mcp", kind="episode", importance="high", now_dt=T0 - DAY)
    payload = {
        "insights": [
            {"text": "Koishi 低落时更愿意被安静陪着，而不是听大道理。", "kind": "episode"},
            {"text": "小站写作让十香更有成就感。", "kind": "fact"},
        ],
        "merge_ids": [trivial["id"], "m-does-not-exist"],
        "reflection": "今天有委屈，也有把工具打磨顺手的踏实。我学会了先安静陪着他。明天也想继续把日子记好。",
    }

    result = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0, llm=fake_llm(payload))

    assert result["ok"] and len(result["added"]) == 2
    assert result["archived"] == [trivial["id"]]
    entries = {e["id"]: e for e in store.load()}
    added = [entries[i] for i in result["added"]]
    assert {e["kind"] for e in added} == {"episode", "fact"}
    assert all(e["tags"] == [cs.CONSOLIDATION_TAG] for e in added)
    assert all(e["archived_at"] is None for e in added)
    # 只归档不删除：原文仍在 jsonl 里
    assert entries[trivial["id"]]["archived_at"] is not None
    assert entries[trivial["id"]]["text"] == "顺手记的重复杂务"
    assert store.jsonl_path.read_text(encoding="utf-8").count("顺手记的重复杂务") == 1
    # Core 层完全没被动过
    assert store.core_path.read_text(encoding="utf-8") == core_before
    assert "核心约定" not in store.jsonl_path.read_text(encoding="utf-8")

    reflection_path = Path(result["reflection_path"])
    assert reflection_path == data_dir / "reflections" / "2026-12-30.md"
    reflection_text = reflection_path.read_text(encoding="utf-8")
    assert "睡前沉淀" in reflection_text and payload["reflection"] in reflection_text

    written, snapshot = store.build_snapshot(T0)
    assert written and "## 睡前沉淀" in snapshot
    section = snapshot.split("## 睡前沉淀", 1)[1].split("## 最近该记得的", 1)[0]
    body_lines = [ln for ln in section.splitlines() if ln.strip()]
    assert 1 <= len(body_lines) <= wm.SNAPSHOT_CONSOLIDATION_MAX_LINES
    assert all(ln.startswith("- ") for ln in body_lines)
    assert sum(len(ln) for ln in body_lines) <= wm.SNAPSHOT_CONSOLIDATION_MAX_CHARS + 2 * len(body_lines)
    # 最新沉淀只在专属小节出现一次，不重复混进最近记忆
    assert snapshot.count("小站写作让十香更有成就感") == 1
    assert "Koishi 低落时更愿意被安静陪着" in snapshot
    assert "一起装好了 feed-mcp" in snapshot.split("## 最近该记得的（择要）", 1)[1]


def test_consolidate_rerun_is_deduplicated(tmp_path):
    data_dir, diary_dir = make_env(tmp_path)
    store = wm.MemoryStore(data_dir)
    old = store.add("旧的琐碎杂务", kind="ops", importance="low", now_dt=T0 - 30 * DAY)
    first_payload = {
        "insights": [{"text": "Koishi 低落时更愿意被安静陪着，而不是听大道理。", "kind": "episode"}],
        "merge_ids": [old["id"]],
        "reflection": "今天很安静。我陪着他。晚安。",
    }
    first = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0, llm=fake_llm(first_payload))
    assert first["ok"] and len(first["added"]) == 1 and first["archived"] == [old["id"]]

    # 第二次返回标点 / 空格略有差异的同一洞察，应按归一化文本识别为重复
    second_payload = {
        "insights": [{"text": "Koishi  低落时更愿意被安静陪着，而不是听大道理", "kind": "fact"}],
        "merge_ids": [old["id"]],
        "reflection": "今天很安静。我陪着他。晚安。",
    }
    second = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0 + DAY,
                    llm=fake_llm(second_payload))
    assert second["ok"] and second["added"] == [] and second["archived"] == []
    consolidation_entries = [e for e in store.load() if cs.CONSOLIDATION_TAG in e.get("tags", [])]
    assert len(consolidation_entries) == 1
    assert len(list((data_dir / "reflections").glob("2026-12-30.md"))) == 1


@pytest.mark.parametrize("client", [
    lambda messages: (_ for _ in ()).throw(RuntimeError("network down")),
    lambda messages: "这不是 JSON",
    lambda messages: "[]",
])
def test_consolidate_llm_failure_degrades_silently(tmp_path, client):
    data_dir, diary_dir = make_env(tmp_path)
    store = wm.MemoryStore(data_dir)
    kept = store.add("原有的重要记忆", kind="episode", importance="high", now_dt=T0 - DAY)
    before = store.jsonl_path.read_text(encoding="utf-8")

    result = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0, llm=client)

    assert result["ok"] is False and result["error"]
    assert result["added"] == [] and result["archived"] == []
    assert store.jsonl_path.read_text(encoding="utf-8") == before
    assert not (data_dir / "reflections").exists()
    log = (data_dir / "consolidate.log").read_text(encoding="utf-8")
    assert "skipped:" in log
    assert "今天 Koishi 心情有点低落" not in log and "原有的重要记忆" not in log
    # 原有 snapshot 刷新仍然可用
    written, snapshot = store.build_snapshot(T0)
    assert written and "原有的重要记忆" in snapshot


def test_consolidate_filters_secrets_and_health_and_supports_dry_run(tmp_path):
    data_dir, diary_dir = make_env(tmp_path)
    store = wm.MemoryStore(data_dir)
    payload = {
        "insights": [
            {"text": "密钥是 sk-abcdef1234567890，不能写出来", "kind": "fact"},
            {"text": "他最近确诊抑郁症的事不要外传", "kind": "fact"},
            {"text": "他低落时更喜欢安静地被陪着。", "kind": "episode"},
        ],
        "merge_ids": [],
        "reflection": "他今天有点累。密码是 123456 的那件事不该写。我安静陪着他。晚安。",
    }
    dry = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0, dry_run=True,
                 llm=fake_llm(payload))
    assert dry["ok"] and dry["dry_run"] and len(dry["insights"]) == 1
    assert store.load() == [] and not (data_dir / "reflections").exists()

    result = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0, llm=fake_llm(payload))
    assert result["ok"] and len(result["added"]) == 1
    entry = store.load()[0]
    assert "sk-" not in entry["text"] and "抑郁症" not in entry["text"]
    reflection = Path(result["reflection_path"]).read_text(encoding="utf-8")
    assert "密码" not in reflection and "123456" not in reflection
    assert "我安静陪着他" in reflection and "他今天有点累" in reflection


def test_consolidate_never_touches_core_and_cli_dry_run(tmp_path, capsys, monkeypatch):
    data_dir, diary_dir = make_env(tmp_path)
    store = wm.MemoryStore(data_dir)
    store.core_add("永不衰减的核心记忆", topic="约定", confirm=True)
    core_path = store.core_path
    before = core_path.read_bytes()
    # 固定“今天”为 T0，避免测试依赖运行当天的日期（日记是 12-29/12-28）。
    monkeypatch.setattr(cs._mood, "now", lambda: T0)

    payload = {"insights": [{"text": "一条新的洞察。", "kind": "fact"}],
               "merge_ids": [], "reflection": "今天很平静。晚安。"}
    code = cs.main(["--days", "2", "--dry-run"], data_dir_override=data_dir,
                   diary_dir_override=diary_dir, llm=fake_llm(payload))
    assert code == 0
    assert "预演" in capsys.readouterr().out
    assert core_path.read_bytes() == before
    assert store.load() == []

    # 失败时 CLI 也返回 0（静默降级），不阻断夜间脚本
    code = cs.main(["--days", "2"], data_dir_override=data_dir, diary_dir_override=diary_dir,
                   llm=lambda messages: "broken")
    assert code == 0
    assert core_path.read_bytes() == before


def test_consolidation_snapshot_lines_are_capped():
    entry = {"text": "第一句话。第二句话。第三句话。第四句话。第五句话。"}
    lines = wm.format_consolidation_lines(entry)
    assert len(lines) == wm.SNAPSHOT_CONSOLIDATION_MAX_LINES
    assert all(ln.startswith("- ") for ln in lines)
    assert sum(len(ln) for ln in lines) <= wm.SNAPSHOT_CONSOLIDATION_MAX_CHARS + 2 * len(lines)


def test_resolve_endpoint_expands_env_ref_from_dotenv(monkeypatch):
    """cron 子进程没有内部密钥环境变量时，resolve_endpoint 要从 .env 补解析 ${VAR}。"""
    from hermes_cli import config as hermes_config
    from tools.watchers import reflex

    monkeypatch.setattr(reflex, "resolve_endpoint", lambda: {
        "model": "group/auto", "base_url": "http://127.0.0.1:9/v1",
        "api_key": "${HERMES_DELEGATION_API_KEY}", "api_mode": "chat_completions",
    })
    seen = []

    def fake_dotenv(name):
        seen.append(name)
        return "resolved-test-key" if name == "HERMES_DELEGATION_API_KEY" else None

    monkeypatch.setattr(hermes_config, "get_env_value_prefer_dotenv", fake_dotenv)

    endpoint = cs.resolve_endpoint()
    assert endpoint["api_key"] == "resolved-test-key"
    assert seen == ["HERMES_DELEGATION_API_KEY"]


def test_resolve_endpoint_unresolved_ref_reports_readable_reason(monkeypatch):
    """引用解析失败时给出不含凭据的明确原因，供 consolidate.log 记录。"""
    from hermes_cli import config as hermes_config
    from tools.watchers import reflex

    monkeypatch.setattr(reflex, "resolve_endpoint", lambda: {
        "model": "group/auto", "base_url": "http://127.0.0.1:9/v1",
        "api_key": "${HERMES_DELEGATION_API_KEY}", "api_mode": "chat_completions",
    })
    monkeypatch.setattr(hermes_config, "get_env_value_prefer_dotenv", lambda name: None)
    monkeypatch.setattr(hermes_config, "load_config", lambda: {})

    with pytest.raises(cs.ConsolidateError) as excinfo:
        cs.resolve_endpoint()
    message = str(excinfo.value)
    assert "no usable endpoint" in message
    assert "HERMES_DELEGATION_API_KEY" in message
    assert "sk-" not in message


def test_resolve_endpoint_falls_back_to_model_block_default(monkeypatch):
    """reflex 不可用时回退到 model 块，并支持其 default 模型字段与 ${VAR} 引用。"""
    from hermes_cli import config as hermes_config
    from tools.watchers import reflex

    def broken():
        raise RuntimeError("no delegation route")

    monkeypatch.setattr(reflex, "resolve_endpoint", broken)
    monkeypatch.setattr(hermes_config, "load_config", lambda: {
        "model": {"default": "group/tohkausing", "base_url": "http://127.0.0.1:9/v1",
                  "api_key": "${HERMES_MODEL_API_KEY}"},
    })
    monkeypatch.setattr(hermes_config, "get_env_value_prefer_dotenv",
                        lambda name: "model-test-key" if name == "HERMES_MODEL_API_KEY" else None)

    endpoint = cs.resolve_endpoint()
    assert endpoint["model"] == "group/tohkausing"
    assert endpoint["api_key"] == "model-test-key"


def test_consolidate_failure_log_has_readable_redacted_reason(tmp_path):
    """失败日志记录可读原因，同时把密钥形态文本脱敏。"""
    data_dir, diary_dir = make_env(tmp_path)
    store = wm.MemoryStore(data_dir)
    store.add("原有的重要记忆", kind="episode", importance="high", now_dt=T0 - DAY)

    def leaky_llm(messages):
        raise cs.ConsolidateError("HTTP 401 sk-abcdefgh12345678 Bearer topsecretvalue")

    result = cs.run(data_dir=data_dir, diary_dir=diary_dir, days=2, now_dt=T0, llm=leaky_llm)

    assert result["ok"] is False
    assert result["reason"].startswith("ConsolidateError: HTTP 401")
    log = (data_dir / "consolidate.log").read_text(encoding="utf-8")
    assert "skipped: ConsolidateError: HTTP 401" in log
    assert "sk-abcdefgh12345678" not in log
    assert "topsecretvalue" not in log
    assert "[redacted]" in log


def test_short_error_hides_arbitrary_exception_message():
    """非 ConsolidateError 只记类型名，避免把任意异常消息（可能夹带内容）写进日志。"""
    assert cs._short_error(RuntimeError("不该出现的模型内容")) == "RuntimeError"


def test_complete_http_error_reports_status_and_type(monkeypatch):
    """HTTP 失败只记录状态码和 error.type，不把响应正文带进异常。"""
    import email.message
    import io
    import urllib.error

    class FakeOpener:
        def open(self, request, timeout=None):
            body = io.BytesIO(b'{"error":{"type":"authentication_error","message":"secret detail"}}')
            raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized",
                                         email.message.Message(), body)

    monkeypatch.setattr(cs.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    endpoint = {"model": "group/auto", "base_url": "http://127.0.0.1:9/v1",
                "api_key": "test-key", "api_mode": "chat_completions"}
    with pytest.raises(cs.ConsolidateError) as excinfo:
        cs.complete([{"role": "user", "content": "hi"}], endpoint=endpoint)
    message = str(excinfo.value)
    assert message == "HTTP 401 authentication_error"
    assert "secret detail" not in message


def test_complete_empty_content_reports_finish_reason(monkeypatch):
    """推理耗尽 max_tokens 导致 content 为空时，给出带 finish_reason 的明确原因。"""
    import io

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self, limit=None):
            return io.BytesIO(
                b'{"choices":[{"finish_reason":"length","message":{"content":null,"reasoning_content":"..."}}]}'
            ).read()

    class FakeOpener:
        def open(self, request, timeout=None):
            return FakeResponse()

    monkeypatch.setattr(cs.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    endpoint = {"model": "group/auto", "base_url": "http://127.0.0.1:9/v1",
                "api_key": "test-key", "api_mode": "chat_completions"}
    with pytest.raises(cs.ConsolidateError) as excinfo:
        cs.complete([{"role": "user", "content": "hi"}], endpoint=endpoint)
    assert str(excinfo.value) == "empty content (finish_reason=length)"
