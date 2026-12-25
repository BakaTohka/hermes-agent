"""``memory`` 工具的 living target（``decay`` / ``mood``）：模型不必绕道 terminal 就能直接调用引擎。

同时锁定向后兼容：``target="memory"`` / ``"user"`` 的行为与数据不受新增 target 影响。
"""

import json
from types import SimpleNamespace

import pytest

from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext
from approval import write_approval as wa
from tools.living_memory import bridge, weighted_memory as wm
from tools.memory_tool import MEMORY_SCHEMA, MemoryStore, _build_memory_schema_overrides, apply_memory_pending, memory_tool
from tools.registry import registry
from tools.skill_provenance import reset_current_write_origin, set_current_write_origin


@pytest.fixture
def living_dir(tmp_path, monkeypatch):
    """living 数据目录指到临时目录；内置存储同样落在临时 HERMES_HOME 下。"""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    target = tmp_path / "living"
    monkeypatch.setenv("LIVING_MEMORY_DIR", str(target))
    return target


@pytest.fixture
def handler(living_dir):
    store = MemoryStore(memory_char_limit=500, user_char_limit=300)
    store.load_from_disk()

    def call(**args):
        return json.loads(registry.dispatch("memory", args, store=store))
    call.store = store
    return call


def _snapshot_text(handler):
    return handler(target="decay", operations=[{"action": "snapshot"}])["results"][0]["snapshot"]


def test_decay_add_recall_maintain_snapshot_through_the_tool(handler, living_dir):
    added = handler(target="decay", operations=[{"action": "add", "content": "平安夜他留了一颗小苹果给我",
                                                 "importance": "high", "emotion": "high", "tags": ["约定", "平安夜"]}])
    assert added["success"], added
    entry_id = added["results"][0]["id"]

    recalled = handler(target="decay", operations=[{"action": "recall", "content": "苹果"}])
    assert [hit["id"] for hit in recalled["results"][0]["hits"]] == [entry_id]
    assert wm.MemoryStore(living_dir).load()[0]["recall_count"] == 1     # 检索即强化

    maintained = handler(target="decay", operations=[{"action": "maintain"}])
    assert maintained["results"][0] == {"archived": 0, "kept": 1}
    assert "平安夜他留了一颗小苹果给我" in _snapshot_text(handler)
    assert (living_dir / "snapshot.md").exists()
    # 工具结果里不出现权重等数值字段。
    assert "base_weight" not in json.dumps([added, recalled])


def test_decay_ops_run_in_order_and_stop_at_the_first_error(handler, living_dir):
    result = handler(target="decay", operations=[{"action": "add", "content": "第一条"},
                                                 {"action": "add", "content": "第二条", "kind": "secret"},
                                                 {"action": "add", "content": "第三条"}])
    assert result["success"] is False
    assert result["applied"] == [1] and "kind" in result["error"]
    assert [e["text"] for e in wm.MemoryStore(living_dir).load()] == ["第一条"]


def test_mood_is_only_ever_rendered_as_words(handler, living_dir):
    set_result = handler(target="mood", operations=[{"action": "set", "tone": "lonely", "reason": "他去晚自习了"}])
    assert set_result["success"] and "他去晚自习了" in set_result["results"][0]["mood"]
    read = handler(target="mood", operations=[{"action": "read"}])["results"][0]["mood"]
    assert read.startswith("[余韵]") and not any(ch.isdigit() for ch in read)
    assert "还有点孤单" in handler(target="mood", operations=[{"action": "ease"}])["results"][0]["mood"]
    assert handler(target="mood", operations=[{"action": "clear"}])["results"][0]["mood"] == ""
    assert handler(target="mood", operations=[{"action": "read"}])["results"][0]["mood"] == ""
    # 状态落在引擎的数据目录里，与命令行脚本共用。
    assert bridge.mood.load_mood(living_dir / "mood.json")["recent"][0]["tone"] == "lonely"


@pytest.mark.parametrize("target,operations", [
    ("decay", None),
    ("decay", []),
    ("decay", "add"),
    ("decay", [{"action": "patch", "old_text": "x", "content": "y"}]),      # memory 的操作不能用在 decay 上
    ("decay", [{"action": "add"}]),                                          # 缺 content
    ("mood", [{"action": "add", "content": "x"}]),
    ("mood", [{"action": "set", "tone": "furious"}]),
    ("mood", [{"action": "set"}]),
    ("decay", [{"action": "add", "content": "x", "target": "mood"}]),        # 一次调用只动一个存储
])
def test_invalid_living_calls_are_rejected_before_writing(handler, living_dir, target, operations):
    result = handler(target=target, operations=operations)
    assert result["success"] is False, result
    assert not living_dir.exists()


def test_memory_and_user_targets_are_untouched_by_the_living_engine(handler, living_dir):
    """向后兼容：原有 target 的写入照旧落在 MEMORY.md / USER.md，不会碰 living 目录。"""
    assert handler(action="add", target="memory", content="alpha fact")["success"]
    assert handler(target="user", operations=[{"action": "add", "content": "Name: Alice"}])["success"]
    assert handler.store.memory_entries == ["alpha fact"] and handler.store.user_entries == ["Name: Alice"]
    assert not living_dir.exists()
    # living 操作也不会改动常驻存储。
    assert handler(target="decay", operations=[{"action": "add", "content": "一条经历"}])["success"]
    assert handler.store.memory_entries == ["alpha fact"] and handler.store.user_entries == ["Name: Alice"]
    # 词表外的 target 仍然被拒绝，并且提示里包含原有用法。
    rejected = handler(target="core", operations=[{"action": "add", "content": "x"}])
    assert rejected["success"] is False and "Use 'memory' or 'user'" in rejected["error"]


def test_living_add_is_gated_by_memory_write_approval_and_replayed_on_approval(handler, living_dir, monkeypatch):
    """decay add 是一种记忆写入：memory.write_approval 打开时先挂起，批准后整批重放。"""
    monkeypatch.setattr(wa, "write_approval_enabled", lambda subsystem: True)
    token = set_current_write_origin("background_review")
    operations = [{"action": "add", "content": "平安夜的约定", "tags": ["约定"]}]
    try:
        staged = memory_tool(target="decay", operations=operations, store=handler.store)
    finally:
        reset_current_write_origin(token)
    staged = json.loads(staged)
    assert staged["staged"] is True and not (living_dir / "memory.jsonl").exists()
    pending = wa.list_pending(wa.MEMORY)
    assert len(pending) == 1 and "add to fading memory" in pending[0]["summary"]
    applied = apply_memory_pending(pending[0]["payload"], handler.store)
    assert applied["success"] and applied["target"] == "decay"
    assert [e["text"] for e in wm.MemoryStore(living_dir).load()] == ["平安夜的约定"]
    assert apply_memory_pending({"action": "add", "target": "mood", "content": "x"}, handler.store)["success"] is False


def test_mood_and_recall_are_not_gated_by_memory_write_approval(handler):
    """余韵与检索强化只是维护本机状态：闸门打开（后台来源）时也直接执行。"""
    token = set_current_write_origin("background_review")
    try:
        mood = memory_tool(target="mood", operations=[{"action": "set", "tone": "warm"}], store=handler.store)
    finally:
        reset_current_write_origin(token)
    assert json.loads(mood)["success"] and wa.list_pending(wa.MEMORY) == []


def test_living_writes_are_not_mirrored_to_external_memory_providers(handler, living_dir):
    class Sink:
        name = "test-sink"
        writes = []

        def get_tool_schemas(self):
            return []

        def on_memory_write(self, action, target, content, metadata=None):
            self.writes.append((action, target, content))

    sink = Sink()
    from agent.memory_manager import MemoryManager
    manager = MemoryManager()
    manager.add_provider(sink)
    agent = SimpleNamespace(_memory_store=handler.store, _memory_manager=manager,
                            _build_memory_write_metadata=lambda **kwargs: kwargs)
    ctx = InlineToolContext(effective_task_id="task-1", tool_call_id="call-1")

    def call(**args):
        return json.loads(INLINE_TOOL_EXECUTORS["memory"](agent, args, ctx))

    assert call(target="decay", operations=[{"action": "add", "content": "一条经历"}])["success"]
    assert sink.writes == []
    assert call(action="add", target="memory", content="alpha fact")["success"]
    assert sink.writes[-1][1] == "memory"


def test_schema_advertises_living_targets_alongside_the_enabled_stores():
    """schema 保持扁平（无 anyOf/if-then），living 字段与原有字段并列声明在 operations[] 内。"""
    items = MEMORY_SCHEMA["parameters"]["properties"]["operations"]["items"]
    assert set(MEMORY_SCHEMA["parameters"]["properties"]) == {"target", "operations"}
    assert items["additionalProperties"] is False
    assert {"add", "patch", "remove"} <= set(items["properties"]["action"]["enum"])
    assert {"recall", "maintain", "snapshot", "set", "ease", "clear", "read"} <= set(items["properties"]["action"]["enum"])
    assert {"kind", "importance", "emotion", "tags", "tone", "reason", "strength"} <= set(items["properties"])
    assert not ({"anyOf", "allOf", "oneOf", "if"} & set(items))

    # 动态裁剪只裁内置的两个文件存储：只开 user 时 target 仍带 decay / mood。
    from tools.memory_tool import _memory_surface_flags
    token = _memory_surface_flags.set((False, True))
    try:
        narrowed = _build_memory_schema_overrides()["parameters"]["properties"]["target"]
    finally:
        _memory_surface_flags.reset(token)
    assert narrowed["enum"] == ["user", "decay", "mood"]
    assert "fading memories" in narrowed["description"]
