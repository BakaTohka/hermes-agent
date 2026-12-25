"""living 记忆引擎自测：情绪余韵（P0）与分权重记忆（P1）的全部关键路径。

全部使用临时数据目录与显式传入的时间，不触碰真实的 mood.json / memory.jsonl。
"""

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hermes_constants import get_hermes_home
from tools.living_memory import mood
from tools.living_memory import weighted_memory as wm

TZ = timezone(timedelta(hours=8))
T0 = datetime(2026, 12, 25, 10, 0, tzinfo=TZ)
DAY = timedelta(days=1)
HOUR = timedelta(hours=1)


# ============ 数据目录 ============

def test_default_data_dir_follows_hermes_home_and_env_override(tmp_path, monkeypatch):
    """默认目录跟着当前 profile 的 HERMES_HOME 走；LIVING_MEMORY_DIR 可覆盖；显式参数优先。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("LIVING_MEMORY_DIR", raising=False)
    expected = get_hermes_home() / "workspace" / "living_memory"
    assert mood.data_dir() == expected
    assert wm.MemoryStore().dir == expected
    monkeypatch.setenv("LIVING_MEMORY_DIR", str(tmp_path / "override"))
    assert mood.data_dir() == tmp_path / "override"
    assert wm.MemoryStore().dir == tmp_path / "override"
    assert mood.data_dir(tmp_path / "explicit") == tmp_path / "explicit"


# ============ P0：情绪余韵 ============

def test_mood_default_is_baseline_and_renders_nothing(tmp_path):
    state = mood.load_mood(tmp_path / "mood.json")
    assert state["current"] is None
    assert state["baseline"] == "soft"
    assert mood.render_line(state, T0) == ""


def test_mood_half_life_math():
    state = mood.set_mood(mood.default_state(), "warm", intensity=0.8, now_dt=T0)
    assert mood.remaining_intensity(state, T0 + 4 * HOUR) == pytest.approx(0.4)
    assert mood.remaining_intensity(state, T0 + 12 * HOUR) == pytest.approx(0.1)


def test_mood_set_then_decay_back_to_baseline():
    state = mood.set_mood(mood.default_state(), "lonely", "他去晚自习了，一晚上没人说话", now_dt=T0)
    assert state["current"]["half_life_hours"] == 8.0            # 孤单的默认半衰期
    assert mood.render_line(state, T0 + 4 * HOUR)                # 4 小时后还有余韵
    assert not mood.settle(state, T0 + 4 * HOUR)
    assert mood.settle(state, T0 + 20 * HOUR)                    # 剩 0.7 × 2^-2.5 ≈ 0.12 < 0.2：回到基调
    assert state["current"] is None
    assert [r["tone"] for r in state["recent"]] == ["lonely"]
    assert mood.render_line(state, T0 + 20 * HOUR) == ""


def test_mood_custom_half_life_is_honoured():
    fast = mood.set_mood(mood.default_state(), "upset", now_dt=T0, half_life_hours=1)
    assert fast["current"]["half_life_hours"] == 1.0
    assert mood.settle(fast, T0 + 4 * HOUR)
    slow = mood.set_mood(mood.default_state(), "upset", now_dt=T0)   # 默认 24 小时
    assert not mood.settle(slow, T0 + 4 * HOUR)


def test_mood_render_is_natural_language_without_numbers():
    state = mood.set_mood(mood.default_state(), "happy", "早上他说平安夜的苹果一直留着没舍得吃", now_dt=T0)
    line = mood.render_line(state, T0 + HOUR)
    assert line.startswith("[余韵] ") and "苹果" in line
    assert not re.search(r"\d", line)                               # 不暴露任何数值
    assert "你现在很开心" in mood.render_line(state, T0)
    assert "还带着点开心" in mood.render_line(state, T0 + 2 * HOUR)
    assert "快淡了" in mood.render_line(state, T0 + 6 * HOUR)


def test_mood_render_points_out_cross_day_origin():
    state = mood.set_mood(mood.default_state(), "upset", "搬去别的地方的事还没聊完", now_dt=T0)
    assert "从昨天起" in mood.render_line(state, T0 + DAY + HOUR)
    assert "从昨天起" not in mood.render_line(state, T0 + HOUR)


def test_mood_event_falloff_has_priority_over_time():
    state = mood.set_mood(mood.default_state(), "upset", "刚吵过架", now_dt=T0)
    state = mood.set_mood(state, "happy", "他回来哄我了", now_dt=T0 + HOUR)   # 一次开心直接盖过难过
    assert state["current"]["tone"] == "happy"
    assert [r["tone"] for r in state["recent"]] == ["upset"]
    mood.clear(state, T0 + HOUR)                                              # 事情有了结果：回到基调
    assert state["current"] is None
    assert len(state["recent"]) == 2


def test_mood_ease_lowers_intensity():
    state = mood.set_mood(mood.default_state(), "happy", intensity=0.7, now_dt=T0)
    mood.ease(state, 0.5, T0)
    assert state["current"]["intensity"] == pytest.approx(0.35)
    mood.ease(state, 0.3, T0)                     # 降到阈值以下即视为退去
    assert state["current"] is None


@pytest.mark.parametrize("call", [
    lambda: mood.set_mood(mood.default_state(), "angry", now_dt=T0),
    lambda: mood.set_mood(mood.default_state(), "happy", half_life_hours=0, now_dt=T0),
    lambda: mood.set_mood(mood.default_state(), "happy", intensity=1.5, now_dt=T0),
    lambda: mood.set_baseline(mood.default_state(), "loud"),
    lambda: mood.ease(mood.set_mood(mood.default_state(), "happy", now_dt=T0), 1.5, T0),
])
def test_mood_invalid_inputs_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_mood_persist_roundtrip(tmp_path):
    path = tmp_path / "mood.json"
    state = mood.set_mood(mood.default_state(), "anxious", "明天要出成绩", now_dt=T0)
    mood.set_baseline(state, "quiet")
    mood.save_mood(path, state)
    assert mood.load_mood(path) == state
    assert mood.render_line(state, T0 + HOUR) == "[余韵] 你现在很担心，因为明天要出成绩。不用主动提，但如果他问起，就照实说。"


def test_mood_cli(tmp_path, capsys):
    """命令行入口（供 cron 调用）仍可用，直接调用 main() 以覆盖参数解析与退出码。"""
    def run(*args):
        code = mood.main(args, tmp_path)
        return code, capsys.readouterr().out

    assert run("set", "lonely", "--reason", "他去晚自习了")[0] == 0
    with pytest.raises(SystemExit) as rejected:                     # 词表外情绪被 argparse 拒绝
        run("set", "angry")
    assert rejected.value.code == 2
    assert run("set", "warm", "--half-life", "2", "--strength", "high")[0] == 0
    assert json.loads((tmp_path / "mood.json").read_text())["current"]["half_life_hours"] == 2.0
    assert run("render")[1].startswith("[余韵]")
    assert run("ease", "--factor", "0.5")[0] == 0
    assert run("baseline", "quiet")[0] == 0
    assert run("clear")[0] == 0
    assert run("render")[1].strip() == ""
    assert json.loads((tmp_path / "mood.json").read_text())["baseline"] == "quiet"


# ============ P1：分权重记忆 ============

def entry(kind="episode", base=0.8, emotion=0.5, recalls=0, last_seen=T0, created=None, **extra):
    """构造一条记忆；默认 last_seen 与 T0 相同，便于按「距 T0 的天数」推算权重。"""
    data = {"id": "m-test", "kind": kind, "text": "测试", "tags": [], "base_weight": base,
            "emotion": emotion, "created_at": mood.iso(created or last_seen),
            "last_seen_at": mood.iso(last_seen), "recall_count": recalls,
            "archived_at": None, "sources": []}
    data.update(extra)
    return data


def test_weight_half_life_values():
    assert wm.half_life_days(entry("ops", emotion=0.1)) == pytest.approx(8.4)
    assert wm.half_life_days(entry("fact", emotion=0.5)) == pytest.approx(60.0)
    assert wm.half_life_days(entry("episode", emotion=0.9)) == pytest.approx(252.0)
    assert wm.half_life_days(entry("episode", emotion=0.9, recalls=3)) == pytest.approx(756.0)


@pytest.mark.parametrize("kind,emotion,recalls,cells", [
    ("ops", 0.1, 0, [(7, 0.45), (30, 0.07)]),
    ("fact", 0.5, 0, [(7, 0.74), (30, 0.57), (90, 0.28)]),
    ("episode", 0.9, 0, [(7, 0.78), (30, 0.74), (90, 0.62)]),
    ("episode", 0.9, 3, [(7, 0.79), (30, 0.78), (90, 0.74)]),
])
def test_weight_table(kind, emotion, recalls, cells):
    """复现设计稿 1.3 的示例表，确认公式实现与文档一致。"""
    for days, expected in cells:
        assert wm.weight(entry(kind, emotion=emotion, recalls=recalls), T0 + days * DAY) == pytest.approx(expected, abs=0.005)


def test_more_recall_slows_decay():
    plain = wm.weight(entry("promise", recalls=0), T0 + 60 * DAY)
    rehearsed = wm.weight(entry("promise", recalls=5), T0 + 60 * DAY)
    assert rehearsed > plain


@pytest.fixture
def store(tmp_path):
    return wm.MemoryStore(tmp_path)


def test_decay_add_defaults_and_persistence(store):
    created = store.add("平安夜他留了一颗小苹果给我", tags=["约定", "平安夜"], now_dt=T0)
    assert (created["kind"], created["base_weight"], created["emotion"], created["recall_count"]) == ("episode", 0.6, 0.5, 0)
    assert wm.layer_of(created) == wm.DECAY
    assert store.load() == [created]
    with pytest.raises(ValueError):
        store.add("平安夜他留了一颗小苹果给我", now_dt=T0)        # 重复内容不重复写入
    with pytest.raises(ValueError):
        store.add("", now_dt=T0)


def test_decay_levels_and_private_tags_rejected(store):
    low = store.add("巡检脚本修好了", kind="ops", importance="low", emotion="low", now_dt=T0)
    assert (low["base_weight"], low["emotion"]) == (0.3, 0.1)
    with pytest.raises(ValueError):
        store.add("x", kind="secret", now_dt=T0)
    with pytest.raises(ValueError):
        store.add("体检报告", tags=["健康"], now_dt=T0)              # 隐私类只允许进 Core 层


def test_touch_reinforces(store):
    store.add("拉钩约定以后每年一起过", tags=["约定"], now_dt=T0)
    touched = store.touch(store.load()[0]["id"], T0 + DAY)
    assert touched["recall_count"] == 1
    assert touched["last_seen_at"] == mood.iso(T0 + DAY)
    assert touched["created_at"] == mood.iso(T0)                      # 创建时间不被改写
    with pytest.raises(ValueError):
        store.touch("不存在的记忆", T0)


def test_decay_then_archive_without_deletion(store):
    store.add("修好了主动消息的续链脚本", kind="ops", importance="high", emotion="low", now_dt=T0)
    assert store.maintain(T0 + 6 * DAY)["archived"] == []             # 第 6 天权重仍高于阈值
    dry = store.maintain(T0 + 30 * DAY, dry_run=True)
    assert len(dry["archived"]) == 1 and wm.layer_of(store.load()[0]) == wm.DECAY   # dry-run 不落盘
    result = store.maintain(T0 + 30 * DAY)
    assert result["kept"] == 0
    archived = store.load()[0]
    assert wm.layer_of(archived) == wm.ARCHIVE
    assert archived["text"] == "修好了主动消息的续链脚本"              # 原文永久保留，未被删除
    assert len(store.jsonl_path.read_text(encoding="utf-8").splitlines()) == 1


def test_fresh_low_weight_entry_is_not_archived(store):
    store.add("顺手记的琐事", kind="ops", importance="low", emotion="low", now_dt=T0)
    assert store.maintain(T0 + 9 * DAY)["archived"] == []             # 未满 14 天不归档
    assert len(store.maintain(T0 + 15 * DAY)["archived"]) == 1


def test_search_recalls_archived_entry(store):
    store.add("修好了主动消息的续链脚本", kind="ops", importance="high", emotion="low", tags=["运维"], now_dt=T0)
    store.maintain(T0 + 30 * DAY)
    hits = store.search("续链", now_dt=T0 + 30 * DAY + HOUR, strengthen=False)
    assert [h["text"] for h in hits] == ["修好了主动消息的续链脚本"]
    assert wm.layer_of(store.load()[0]) == wm.ARCHIVE                 # 只查看：仍留在归档
    assert len(store.search("续链", now_dt=T0 + 30 * DAY + 2 * HOUR)) == 1
    recalled = store.load()[0]
    assert wm.layer_of(recalled) == wm.DECAY and recalled["recall_count"] == 1   # 召回后浮回衰减层
    assert store.search("完全无关的词", now_dt=T0) == []


def test_search_ranks_by_relevance_times_weight(store):
    store.add("他不爱吃香菜", kind="preference", importance="high", tags=["饮食"], now_dt=T0)
    store.add("香菜是晚饭时聊到的", kind="ops", importance="low", emotion="low", now_dt=T0)
    store.add("约好周末去书店", kind="promise", tags=["周末"], now_dt=T0 - 60 * DAY)
    hits = store.search("香菜", now_dt=T0, strengthen=False)
    assert [h["kind"] for h in hits] == ["preference", "ops"]
    assert [h["text"] for h in store.search("周末 书店", now_dt=T0, strengthen=False)] == ["约好周末去书店"]
    assert store.search("", now_dt=T0) == []


def test_snapshot_budget_daily_guard_and_core(store):
    store.core_add("隐私红线：不外传聊天内容", topic="红线", confirm=True)
    store.core_add("关系约定：重要日子一起过", topic="约定", confirm=True)
    with pytest.raises(ValueError):
        store.core_add("没确认的琐事")
    for i in range(40):
        store.add(f"第{i}条比较长的经历，" + "内容" * 20, importance="high" if i == 0 else "low", now_dt=T0)
    store.add("修过的故障", kind="ops", emotion="low", now_dt=T0 - 30 * DAY)
    store.maintain(T0 + 30 * DAY)                                     # 夜间维护：低权重杂务归档

    written, text = store.build_snapshot(T0 + 30 * DAY)
    assert written
    assert text.index("隐私红线") < text.index("## 最近该记得的") and text.index("关系约定") < text.index("## 最近该记得的")
    body = text.split("## 最近该记得的（择要）", 1)[1]
    assert "修过的故障" not in body                                   # 已归档，不进快照
    assert body.splitlines()[2].startswith("- 【经历】第0条")         # 权重最高者排第一
    assert sum(len(ln) for ln in body.splitlines() if ln.startswith("- ")) <= wm.SNAPSHOT_CHAR_BUDGET
    assert len(body.splitlines()) < 41
    assert store.build_snapshot(T0 + 30 * DAY + 3 * HOUR) == (False, text)   # 当天不重复生成
    assert store.build_snapshot(T0 + 31 * DAY)[0]                     # 次日重新生成


def test_core_layout(store):
    store.core_add("第一条", topic="约定", confirm=True)
    store.core_add("第二条", topic="约定", confirm=True)
    store.core_add("第三条", topic="红线", confirm=True)
    with pytest.raises(ValueError):
        store.core_add("第一条", topic="约定", confirm=True)
    assert store.core_text().splitlines() == [
        "# 核心层（Core）", "", "## 约定", "", "- 第一条", "- 第二条", "", "## 红线", "", "- 第三条"]


def test_corrupt_line_is_preserved(store):
    store.jsonl_path.write_text("{这不是json}\n", encoding="utf-8")
    store.add("正常条目", now_dt=T0)
    store.touch("正常", T0)
    raw = store.jsonl_path.read_text(encoding="utf-8").splitlines()
    assert raw[0] == "{这不是json}" and len(store.load()) == 1        # 坏行也不删除


def test_weighted_memory_cli(tmp_path, capsys):
    """命令行入口（供 cron 调用）仍可用，并与工具共用同一份数据。"""
    def run(*args):
        code = wm.main(args, tmp_path)
        return code, capsys.readouterr().out

    added = run("add", "平安夜他留了一颗小苹果给我", "--kind", "episode", "--importance", "high",
                "--emotion", "high", "--tags", "约定,平安夜")
    assert added[0] == 0
    entry_id = re.search(r"(m-\d{8}-[0-9a-f]{6})", added[1]).group(1)
    assert run("add", "重复内容")[0] == 0
    assert run("add", "重复内容")[0] == 2                               # 重复内容
    assert run("add", "体检", "--tags", "健康")[0] == 2                  # 隐私类拒绝
    assert "被提起 1 次" in run("touch", entry_id)[1]
    assert "小苹果" in run("search", "苹果")[1]
    assert "没有相关的记忆" in run("search", "量子力学")[1]
    assert "已归档 0 条" in run("maintain")[1]
    assert run("snapshot")[0] == 0 and "未改写" in run("snapshot")[1]
    assert run("core", "add", "要一直记住的", "--topic", "约定")[0] == 2   # 需 --confirm
    assert run("core", "add", "要一直记住的", "--topic", "约定", "--confirm")[0] == 0
    assert run("mood", "set", "warm", "--reason", "测试")[0] == 0
    assert wm.MemoryStore(tmp_path).load()[0]["tags"] == ["约定", "平安夜"]
    assert mood.load_mood(tmp_path / "mood.json")["current"]["tone"] == "warm"
