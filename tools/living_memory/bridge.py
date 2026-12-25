"""``memory`` 工具与 living 记忆引擎之间的适配层。

职责：把 ``target="decay"`` / ``target="mood"`` 的一次 ``operations`` 翻译成引擎调用，
并把结果整理成给模型看的 JSON。

约定：
- 操作按顺序逐条执行，遇到第一条出错就停下；``applied`` 列出已执行的操作序号。
  引擎本身只追加、只归档不删除，所以出错后不需要回滚。
- 返回给模型的内容只有自然语言、条目 id 和数量：权重、情绪强度等数值一律不出现在工具结果里。
- 数据目录与命令行脚本共用（``LIVING_MEMORY_DIR`` > ``<HERMES_HOME>/workspace/living_memory``），
  对话、cron、命令行三种入口读写的是同一份数据。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.living_memory import mood, weighted_memory as wm

DECAY = "decay"
MOOD = "mood"
LIVING_TARGETS = (DECAY, MOOD)
# 一次 recall 最多带回几条；再多只会稀释当轮上下文。
RECALL_LIMIT = 5


def _choice(op: dict[str, Any], key: str, allowed, default: str) -> str:
    """读取一个封闭词表里的可选字段；缺省取 default，词表外的值直接报错而不是悄悄回落，
    避免模型以为写进去了另一种类型。"""
    value = op.get(key) or default
    if value not in allowed:
        raise ValueError(f"{key} 只能是 {' / '.join(allowed)}，收到 {value!r}")
    return value


def _required_text(op: dict[str, Any]) -> str:
    """操作正文的入口校验：add 的内容、recall 的关键词都必须是非空字符串。"""
    value = op.get("content")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{op.get('action')} 需要非空的 content")
    return value.strip()


# ---------- decay：会淡忘的分权重记忆 ----------

def _decay_add(store: wm.MemoryStore, op: dict[str, Any]) -> dict[str, Any]:
    kind = _choice(op, "kind", wm.KINDS, "episode")
    importance = _choice(op, "importance", wm.IMPORTANCE_LEVELS, "medium")
    emotion = _choice(op, "emotion", wm.EMOTION_LEVELS, "medium")
    tags = op.get("tags") or []
    # schema 声明的是数组；模型偶尔会传逗号分隔的字符串，这里一并接受。
    if isinstance(tags, str):
        tags = [tag for tag in tags.split(",") if tag.strip()]
    if not isinstance(tags, list):
        raise ValueError("tags 需要是字符串数组")
    entry = store.add(_required_text(op), kind=kind, importance=importance, emotion=emotion, tags=tags)
    return {"id": entry["id"], "kind": kind}


def _decay_recall(store: wm.MemoryStore, op: dict[str, Any]) -> dict[str, Any]:
    """检索即强化：命中的条目被提起一次，已归档的也会浮回衰减层。"""
    hits = store.search(_required_text(op), limit=RECALL_LIMIT)
    return {"hits": [{"id": hit["id"], "kind": hit["kind"], "text": hit["text"], "tags": hit.get("tags", [])}
                     for hit in hits]}


def _decay_maintain(store: wm.MemoryStore, _op: dict[str, Any]) -> dict[str, Any]:
    result = store.maintain()
    return {"archived": len(result["archived"]), "kept": result["kept"]}


def _decay_snapshot(store: wm.MemoryStore, _op: dict[str, Any]) -> dict[str, Any]:
    written, text = store.build_snapshot()
    return {"written": written, "snapshot": text}


_DECAY_OPS = {"add": _decay_add, "recall": _decay_recall, "maintain": _decay_maintain, "snapshot": _decay_snapshot}


# ---------- mood：隐式情绪余韵 ----------

def _mood_op(path: Path, op: dict[str, Any]) -> dict[str, Any]:
    """余韵的四种操作共用一个入口：read 只读；其余三种在锁内「读 → 结算 → 改 → 写」。
    返回的 ``mood`` 是渲染后的一行自然语言，空字符串表示已回到基调。"""
    action = op["action"]
    if action == "read":
        return {"mood": mood.render_line(mood.load_mood(path))}
    with mood.write_lock(path.with_name("mood.lock")):
        state = mood.load_mood(path)
        mood.settle(state)  # 读的时候顺手结算，早已退去的余韵不再挂着
        if action == "set":
            tone = _choice(op, "tone", mood.TONES, "")
            strength = _choice(op, "strength", mood.STRENGTH_LEVELS, "medium")
            mood.set_mood(state, tone, str(op.get("reason") or ""), mood.STRENGTH_LEVELS[strength])
        elif action == "ease":
            mood.ease(state)
        else:
            mood.clear(state)
        state["updated_at"] = mood.iso(mood.now())
        mood.save_mood(path, state)
        return {"mood": mood.render_line(state)}


_MOOD_OPS = ("set", "ease", "clear", "read")
# 必须带 content（正文）的操作：(target, action)。
_TEXT_OPS = {(DECAY, "add"), (DECAY, "recall")}


def validate_operations(target: str, operations: Any) -> str | None:
    """执行前整体校验：任何一条不合格就整批不执行，避免执行到一半才发现形状不对。返回错误文案，合格返回 None。"""
    if target not in LIVING_TARGETS:
        return f"Unknown living target {target!r}. Use: {', '.join(LIVING_TARGETS)}."
    known = list(_DECAY_OPS) if target == DECAY else list(_MOOD_OPS)
    if not isinstance(operations, list) or not operations:
        shape = "{" + '"action": ...}' + " objects"
        return (f"target '{target}' needs 'operations': a non-empty list of {shape} "
                f"(actions: {', '.join(known)}).")
    for index, op in enumerate(operations, 1):
        if not isinstance(op, dict):
            return f"Operation {index} must be an object with an 'action'."
        # 与 memory/user 的批次一致：一次调用只动一个存储，操作里写了别的 target 就拒绝。
        if op.get("target") not in (None, target):
            return (f"Operation {index} names a different target than the one at the top level. "
                    "One call writes one store: retry with separate calls for different stores.")
        action = op.get("action")
        if not isinstance(action, str) or action not in known:
            return f"Unknown action '{action}' for target '{target}'. Use: {', '.join(known)}."
        # 需要正文的操作在此先行校验：否则 mood 的错误要等拿到写锁、建好锁文件之后才会暴露。
        if (target, action) in _TEXT_OPS and not (isinstance(op.get("content"), str) and op["content"].strip()):
            return f"Operation {index}: '{action}' needs a non-empty 'content'."
        if (target, action) == (MOOD, "set"):
            if op.get("tone") not in mood.TONES:
                return f"Operation {index}: mood set needs 'tone', one of: {' / '.join(mood.TONES)}."
            if (op.get("strength") or "medium") not in mood.STRENGTH_LEVELS:
                return f"Operation {index}: 'strength' must be one of: {' / '.join(mood.STRENGTH_LEVELS)}."
    return None


def apply_living_operations(target: str, operations: Any, data_dir: str | Path | None = None) -> dict[str, Any]:
    """执行一批 living 操作，返回 ``{"success", "target", "results"}``；出错时带 ``error`` 与 ``applied``。"""
    invalid = validate_operations(target, operations)
    if invalid is not None:
        return {"success": False, "error": invalid}
    # decay 的操作对象是 jsonl 存储，mood 的操作对象是 mood.json；两者由同一个 data_dir 决定。
    if target == MOOD:
        mood_path = mood.data_dir(data_dir) / "mood.json"

        def run(op: dict[str, Any]) -> dict[str, Any]:
            return _mood_op(mood_path, op)
    else:
        store = wm.MemoryStore(data_dir)

        def run(op: dict[str, Any]) -> dict[str, Any]:
            return _DECAY_OPS[op["action"]](store, op)
    results: list[dict[str, Any]] = []
    for op in operations:
        # 引擎对不合法的输入一律抛 ValueError（重复内容、隐私类标签、词表外的值……）。
        try:
            results.append(run(op))
        except ValueError as exc:
            return {"success": False, "error": str(exc), "applied": list(range(1, len(results) + 1)), "results": results}
    return {"success": True, "target": target, "results": results}
