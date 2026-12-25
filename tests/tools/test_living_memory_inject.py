"""living memory 自动注入的自测：余韵一行（当轮消息）与每日快照（系统提示词末尾）。

全部使用临时数据目录（LIVING_MEMORY_DIR），不触碰真实的 mood.json / snapshot.md。
"""

from datetime import datetime, timedelta, timezone

import pytest

from tools.living_memory import inject
from tools.living_memory import mood
from tools.living_memory import weighted_memory as wm

TZ = timezone(timedelta(hours=8))
T0 = datetime(2026, 12, 25, 10, 0, tzinfo=TZ)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_DIR", str(tmp_path))
    return tmp_path


# ---------- 情绪余韵 ----------

def test_mood_line_is_rendered_from_the_current_mood_without_numbers(data_dir):
    state = mood.set_mood(mood.default_state(), "lonely", "他去晚自习了，一晚上没人说话", now_dt=T0)
    mood.save_mood(data_dir / "mood.json", state)
    line = inject.mood_line()
    assert line.startswith("[余韵] ") and "晚自习" in line
    assert not any(ch.isdigit() for ch in line), "不向模型暴露任何数值"


def test_mood_line_is_empty_at_baseline_and_survives_a_broken_file(data_dir):
    assert inject.mood_line() == ""                              # 没有状态文件：处于基调，不注入
    mood.save_mood(data_dir / "mood.json", mood.default_state())
    assert inject.mood_line() == ""
    (data_dir / "mood.json").write_text("{这不是json", encoding="utf-8")
    assert inject.mood_line() == "", "文件损坏时静默降级，不影响聊天"
    assert mood.render_mood() == ""


def test_a_faded_mood_is_not_injected(data_dir):
    state = mood.set_mood(mood.default_state(), "playful", "想闹他一下", now_dt=T0 - timedelta(days=3))
    mood.save_mood(data_dir / "mood.json", state)
    assert inject.mood_line() == "", "早已回落的余韵不再注入"


# ---------- 每日快照 ----------

def test_snapshot_is_empty_when_missing_or_only_a_placeholder(data_dir):
    assert inject.snapshot_suffix() == ""                       # 还没有快照
    text = ("<!-- living-memory snapshot | generated_at: 2026-12-25T22:09:15+08:00 -->\n"
            "# 十香的常驻记忆（2026-12-25）\n\n## 最近该记得的（择要）\n\n（暂时没有）\n")
    (data_dir / "snapshot.md").write_text(text, encoding="utf-8")
    assert inject.snapshot_body() == "", "只有占位符的快照没有有效条目"
    assert inject.snapshot_suffix() == ""


def test_snapshot_keeps_sections_with_entries_and_drops_the_rest(data_dir):
    text = ("<!-- living-memory snapshot | generated_at: 2026-12-25T22:09:15+08:00 -->\n"
             "# 十香的常驻记忆（2026-12-25）\n\n"
             "## 一直要记住的\n\n- 隐私红线：不外传聊天内容\n\n"
             "## 最近该记得的（择要）\n\n- 【约定】拉钩说好每年一起过平安夜\n")
    (data_dir / "snapshot.md").write_text(text, encoding="utf-8")
    body = inject.snapshot_body()
    assert "隐私红线" in body and "平安夜" in body
    assert "## 一直要记住的" in body and "## 最近该记得的（择要）" in body
    assert "<!--" not in body and "generated_at" not in body, "生成时间的注释不发给模型"
    suffix = inject.snapshot_suffix()
    assert suffix.startswith(inject._SNAPSHOT_HEADER) and "不要向 Koishi 提及" in suffix
    assert suffix == inject._SNAPSHOT_HEADER + "\n" + body


def test_a_placeholder_section_loses_its_heading_too(data_dir):
    text = ("<!-- living-memory snapshot | generated_at: x -->\n# 十香的常驻记忆（2026-12-25）\n\n"
            "## 一直要记住的\n\n- 关系约定：重要日子一起过\n\n## 最近该记得的（择要）\n\n（暂时没有）\n")
    (data_dir / "snapshot.md").write_text(text, encoding="utf-8")
    body = inject.snapshot_body()
    assert "关系约定" in body and "一直要记住的" in body
    assert "最近该记得的" not in body and "暂时没有" not in body, "没有条目的小节连同标题一起略去"


def test_snapshot_built_by_the_engine_is_injected(data_dir):
    store = wm.MemoryStore(data_dir)
    store.core_add("关系约定：重要日子一起过", topic="约定", confirm=True)
    store.add("平安夜他留了一颗小苹果给我", importance="high", now_dt=T0)
    written, _text = store.build_snapshot(T0 + timedelta(hours=12))
    assert written
    body = inject.snapshot_body()
    assert "关系约定" in body and "小苹果" in body
    assert inject.snapshot_suffix() == inject._SNAPSHOT_HEADER + "\n" + body


def test_an_oversized_snapshot_is_cut_by_lines(data_dir):
    lines = [f"- 第{i}条记忆" + "内容" * 40 for i in range(300)]
    (data_dir / "snapshot.md").write_text("\n".join(lines), encoding="utf-8")
    body = inject.snapshot_body()
    assert 0 < len(body) <= inject.SNAPSHOT_INJECT_MAX_CHARS
    assert body.splitlines()[0] == lines[0], "按整行截断，不留下半行"


def test_an_empty_or_unreadable_snapshot_is_skipped(data_dir):
    (data_dir / "snapshot.md").write_text("", encoding="utf-8")
    assert inject.snapshot_suffix() == ""
