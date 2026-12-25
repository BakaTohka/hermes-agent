"""网关对 living memory 的自动注入（gateway/run_turn_runner.py）。

- 情绪余韵：一行，拼在当轮用户消息的最前面，随该条消息原样落盘；
- 每日快照：追加在系统提示词末尾（ephemeral 后缀），不进任何消息，会话记录不膨胀；
- 没有内容或读取出错时，两处都不追加任何东西。

全部使用临时数据目录（LIVING_MEMORY_DIR），不触碰真实的 living_memory 数据。
"""
from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource

SNAPSHOT = ("<!-- living-memory snapshot | generated_at: 2026-12-25T22:09:15+08:00 -->\n"
            "# 十香的常驻记忆（2026-12-25）\n\n## 最近该记得的（择要）\n\n- 【约定】拉钩说好每年一起过平安夜\n")


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("LIVING_MEMORY_DIR", str(tmp_path))
    return tmp_path


def _turn(message="今天过得怎么样", **extra):
    from gateway.turn_context import TurnContext
    runner = SimpleNamespace(session_store=SimpleNamespace(_entries={}), _delivery_adapter_for=lambda _s: None,
                             _get_system_prompt_for_channel=lambda *_a, **_k: "")
    source = SessionSource(platform=Platform.LOCAL, chat_id="desk", chat_type="dm", user_id="u1")
    ctx = TurnContext(message=message, context_prompt="平台说明", channel_prompt="", history=[], source=source,
                      session_id="s1", session_key="k1", run_generation=1, **extra)
    turn = TurnRunner(runner, ctx)
    turn._prepend_pending_note = lambda _attr: None
    return turn, ctx


def _set_mood(data_dir, tone="lonely", reason="他去晚自习了"):
    from tools.living_memory import mood
    state = mood.set_mood(mood.default_state(), tone, reason)
    mood.save_mood(data_dir / "mood.json", state)


# ---------- 余韵：当轮用户消息 ----------

def test_the_mood_line_rides_the_user_message_and_nothing_is_added_at_baseline(data_dir):
    turn, ctx = _turn()
    persist, _ts = turn._prepare_turn_message([])
    assert ctx.message == "今天过得怎么样" and persist is None, "没有余韵时消息原样不动"

    _set_mood(data_dir)
    turn, ctx = _turn()
    persist, _ts = turn._prepare_turn_message([])
    first, _, rest = ctx.message.partition("\n\n")
    assert first.startswith("[余韵] ") and "晚自习" in first
    assert rest == "今天过得怎么样", "用户原话完整保留在余韵之后"
    assert persist is None, "发送的内容就是落盘的内容，前缀缓存才不会被打破"
    assert not any(ch.isdigit() for ch in first), "不暴露任何数值"


def test_no_mood_line_on_an_empty_turn_message(data_dir):
    """启动时的自动续跑没有用户原话：只注入余韵会让模型收到一条没有可回应内容的消息。"""
    _set_mood(data_dir)
    turn, ctx = _turn(message="")
    turn._prepare_turn_message([])
    assert ctx.message == ""


def test_an_existing_clean_text_override_is_kept(data_dir):
    _set_mood(data_dir)
    turn, ctx = _turn("[图片描述]\n\n看看这张照片", persist_user_message="看看这张照片")
    persist, _ts = turn._prepare_turn_message([])
    assert persist == "看看这张照片", "调用方已指定的落盘文本不被改写"
    assert ctx.message.startswith("[余韵] ")


# ---------- 快照：系统提示词末尾 ----------

def test_the_snapshot_is_appended_to_the_system_prompt_suffix_once(data_dir):
    turn, _ctx = _turn()
    assert turn._combined_ephemeral_prompt() == "平台说明", "没有快照时系统提示词后缀不变"

    (data_dir / "snapshot.md").write_text(SNAPSHOT, encoding="utf-8")
    suffix = turn._combined_ephemeral_prompt()
    assert suffix.startswith("平台说明\n\n")
    assert suffix.endswith("拉钩说好每年一起过平安夜")
    assert "generated_at" not in suffix and "<!--" not in suffix
    # 连续多轮取到的文本逐字节相同：当天前缀稳定，缓存照常命中；快照不进任何消息。
    assert turn._combined_ephemeral_prompt() == suffix
    turn, ctx = _turn()
    turn._prepare_turn_message([])
    assert "常驻记忆快照" not in ctx.message


def test_a_placeholder_only_snapshot_adds_nothing(data_dir):
    (data_dir / "snapshot.md").write_text(
        "<!-- living-memory snapshot | generated_at: x -->\n# 十香的常驻记忆\n\n## 最近该记得的（择要）\n\n（暂时没有）\n",
        encoding="utf-8")
    turn, _ctx = _turn()
    assert turn._combined_ephemeral_prompt() == "平台说明"


# ---------- 降级 ----------

def test_a_failing_reader_never_breaks_the_turn(data_dir, monkeypatch):
    (data_dir / "mood.json").write_text("{这不是json", encoding="utf-8")
    (data_dir / "snapshot.md").write_text(SNAPSHOT, encoding="utf-8")

    def boom():
        raise OSError("disk gone")

    monkeypatch.setattr("tools.living_memory.inject.mood_line", boom)
    monkeypatch.setattr("tools.living_memory.inject.snapshot_suffix", boom)
    turn, ctx = _turn()
    persist, _ts = turn._prepare_turn_message([])
    assert ctx.message == "今天过得怎么样" and persist is None
    assert turn._combined_ephemeral_prompt() == "平台说明"
