#!/usr/bin/env python3
"""十香的分权重记忆引擎（设计方案 P1）。

三层结构：
- Core    核心层：core.md，常驻、不衰减，人工维护；新增必须显式 --confirm。
- Decay   衰减层：memory.jsonl 中 archived_at 为空的条目，按半衰期衰减，择优进入每日快照。
- Archive 归档层：memory.jsonl 中 archived_at 非空的条目，不进快照，但检索命中后自动浮回衰减层。

核心规则（全部纯脚本，不调用模型）：
- 权重不落盘，按需计算：
      T½ = T0(kind) × (1 + 2 × emotion) × (1 + log2(1 + recall_count))
      w  = base_weight × 2^(-距 last_seen 的天数 / T½)
- 强化：被聊到或检索命中时 recall_count += 1、last_seen_at 刷新。
- 归档：w 低于阈值且写入已满 14 天才归档；只写 archived_at，任何条目都不会被删除。

命令行（供 cron 等外部任务调用；对话中请直接用 memory 工具的 target="decay" / "mood"）：
    python3 -m tools.living_memory.weighted_memory add "<内容>" --kind episode --importance high --emotion high --tags 约定,平安夜
    python3 -m tools.living_memory.weighted_memory touch <id 或内容片段>        # 被聊到了，强化一次
    python3 -m tools.living_memory.weighted_memory search "<关键词>" [--limit 3] [--no-strengthen]
    python3 -m tools.living_memory.weighted_memory maintain [--dry-run]           # 夜间维护：归档低权重条目
    python3 -m tools.living_memory.weighted_memory snapshot [--force]             # 生成每日常驻快照（每天只生成一次）
    python3 -m tools.living_memory.weighted_memory list [--layer decay|archive]   # 内部视图，含权重，勿发给 Koishi
    python3 -m tools.living_memory.weighted_memory core list | core add "<内容>" --topic 约定 --confirm
    python3 -m tools.living_memory.weighted_memory mood ...                       # 转发给 mood.py 的同名子命令

数据目录默认是 <HERMES_HOME>/workspace/living_memory，可用环境变量 LIVING_MEMORY_DIR 覆盖。
对话中的调用入口在 bridge.py（memory 工具的适配层）。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import secrets
import sys
from pathlib import Path

try:  # 作为包导入或作为脚本直接运行都可以
    from . import mood as _mood
except ImportError:  # pragma: no cover
    import mood as _mood

# ---------- 可调参数（均为设计稿中的建议初值，尚待 Koishi 与十香拍板） ----------

KINDS = ("episode", "preference", "promise", "fact", "ops")
# 各类型的基准半衰期（天）。
BASE_HALF_LIFE_DAYS = {"ops": 7.0, "fact": 30.0, "preference": 60.0, "episode": 90.0, "promise": 90.0}
KIND_LABEL = {"episode": "经历", "preference": "他的偏好", "promise": "约定", "fact": "事实", "ops": "杂务"}
# 权重低于该值、且写入满 MIN_AGE_DAYS_BEFORE_ARCHIVE 天，才归档。
ARCHIVE_THRESHOLD = 0.15
MIN_AGE_DAYS_BEFORE_ARCHIVE = 14
# 每日常驻快照中衰减层内容的字数预算（核心层不计入，始终完整保留）。
SNAPSHOT_CHAR_BUDGET = 1500
# 睡眠期固化（consolidate.py）写入的沉淀标签，以及快照里紧凑小节的行数 / 字数上限。
CONSOLIDATION_TAG = "sleep-consolidation"
SNAPSHOT_CONSOLIDATION_MAX_LINES = 3
SNAPSHOT_CONSOLIDATION_MAX_CHARS = 240
# 写入时的三档重要度与情绪强度。
IMPORTANCE_LEVELS = {"high": 0.9, "medium": 0.6, "low": 0.3}
EMOTION_LEVELS = {"high": 0.9, "medium": 0.5, "low": 0.1}
# 带这些词的标签属于隐私 / 健康类内容：只允许进本机 Core 层，不进会被归档、召回的 jsonl。
PRIVATE_TAG_KEYWORDS = ("隐私", "健康", "红线", "私密", "病史")
SNAPSHOT_HEADER_RE = re.compile(r"generated_at:\s*(\S+)")

CORE = "core"
DECAY = "decay"
ARCHIVE = "archive"


# ---------- 权重计算（纯函数） ----------

def half_life_days(entry: dict) -> float:
    """T½ = T0(kind) × (1 + 2 × emotion) × (1 + log2(1 + recall_count))。"""
    t0 = BASE_HALF_LIFE_DAYS[entry["kind"]]
    return t0 * (1 + 2 * entry["emotion"]) * (1 + math.log2(1 + entry["recall_count"]))


def weight(entry: dict, now_dt=None) -> float:
    """w = base_weight × 2^(-Δ天 / T½)，Δ天 为距 last_seen_at 的天数。"""
    now_dt = now_dt or _mood.now()
    delta_days = max(0.0, (now_dt - _mood.parse_iso(entry["last_seen_at"])).total_seconds() / 86400.0)
    return entry["base_weight"] * 2.0 ** (-delta_days / half_life_days(entry))


def layer_of(entry: dict) -> str:
    return ARCHIVE if entry.get("archived_at") else DECAY


def age_days(entry: dict, now_dt=None) -> float:
    now_dt = now_dt or _mood.now()
    return max(0.0, (now_dt - _mood.parse_iso(entry["created_at"])).total_seconds() / 86400.0)


def should_archive(entry: dict, now_dt=None) -> bool:
    """归档需同时满足「权重够低」与「写入满 14 天」，避免刚写入的低权重条目立刻被归档。"""
    return layer_of(entry) == DECAY and weight(entry, now_dt) < ARCHIVE_THRESHOLD \
        and age_days(entry, now_dt) >= MIN_AGE_DAYS_BEFORE_ARCHIVE


# ---------- 存储 ----------

class MemoryStore:
    """memory.jsonl / core.md / snapshot.md 的读写入口；所有写入都经 flock 串行化并原子替换。"""

    def __init__(self, data_dir=None):
        # 不传目录时按调用时的 HERMES_HOME 解析，每个 profile 有自己的 living 记忆。
        self.dir = Path(data_dir or os.environ.get("LIVING_MEMORY_DIR") or _mood.default_data_dir())

    @property
    def jsonl_path(self) -> Path:
        return self.dir / "memory.jsonl"

    @property
    def lock_path(self) -> Path:
        return self.dir / "memory.lock"

    @property
    def core_path(self) -> Path:
        return self.dir / "core.md"

    @property
    def snapshot_path(self) -> Path:
        return self.dir / "snapshot.md"

    # -- jsonl --

    @staticmethod
    def _parse(lines):
        """逐行解析成「槽位」列表：正常行是条目字典，无法解析的行原样保留为字符串。

        只降权归档、绝不删除的原则同样适用于坏行——写回时按原位置放回，不丢弃也不擅自修复。
        """
        slots = []
        for line in lines:
            try:
                obj = json.loads(line)
                slots.append(obj if isinstance(obj, dict) and "id" in obj and "text" in obj else line)
                continue
            except json.JSONDecodeError:
                pass
            slots.append(line)
        return slots

    def _read(self):
        text = self.jsonl_path.read_text(encoding="utf-8") if self.jsonl_path.exists() else ""
        return [ln for ln in text.splitlines() if ln.strip()]

    def load(self):
        return [s for s in self._parse(self._read()) if isinstance(s, dict)]

    def _mutate(self, fn):
        """在锁内执行「读 → 改 → 写」，fn 收到条目列表，返回值原样返回给调用方。

        条目都是就地修改，所以原有槽位（含坏行）按原位置原样写回；fn 新追加的条目排在末尾。
        """
        with _mood.write_lock(self.lock_path):
            slots = self._parse(self._read())
            entries = [s for s in slots if isinstance(s, dict)]
            result = fn(entries)
            fresh = [e for e in entries if all(e is not s for s in slots)]
            body = "".join(
                (json.dumps(e, ensure_ascii=False) if isinstance(e, dict) else e) + "\n"
                for e in list(slots) + fresh)
            _mood.atomic_write_text(self.jsonl_path, body)
            return result

    @staticmethod
    def _find(entries, key):
        """按 id 或内容片段定位条目；片段匹配到多条时报错，避免强化错对象。"""
        by_id = [e for e in entries if e["id"] == key]
        if by_id:
            return by_id
        return [e for e in entries if key in e["text"] or key in e.get("tags", [])]

    # -- Decay / Archive 操作 --

    def add(self, text, kind="episode", importance="medium", emotion="medium",
            tags=None, sources=None, now_dt=None, entry_id=None):
        """新增一条衰减层记忆。重要度与情绪默认中档，忘了填也不会出错。"""
        if kind not in KINDS:
            raise ValueError(f"未知的类型 {kind!r}，可选：{' / '.join(KINDS)}")
        text = (text or "").strip()
        if not text:
            raise ValueError("记忆内容不能为空")
        tags = list(dict.fromkeys(t.strip() for t in (tags or []) if t and t.strip()))
        private = [t for t in tags if any(k in t for k in PRIVATE_TAG_KEYWORDS)]
        if private:
            raise ValueError(f"隐私 / 健康类内容（{', '.join(private)}）只能进本机 Core 层，请改用 core add，不要写入衰减层")
        now_dt = now_dt or _mood.now()
        stamp = _mood.iso(now_dt)
        entry = {
            "id": entry_id or f"m-{now_dt:%Y%m%d}-{secrets.token_hex(3)}",
            "kind": kind,
            "text": text,
            "tags": tags,
            "base_weight": IMPORTANCE_LEVELS[importance],
            "emotion": EMOTION_LEVELS[emotion],
            "created_at": stamp,
            "last_seen_at": stamp,
            "recall_count": 0,
            "archived_at": None,
            "sources": list(sources or []),
        }

        def fn(entries):
            for old in entries:
                if old["text"] == text:
                    raise ValueError(f"已有相同内容的记忆 {old['id']}，如需强化请用 touch")
            entries.append(entry)
            return entry

        return self._mutate(fn)

    def touch(self, key, now_dt=None):
        """强化一次：recall_count +1、last_seen_at 刷新；若已归档则同时浮回衰减层。"""
        now_dt = now_dt or _mood.now()

        def fn(entries):
            hits = self._find(entries, key)
            if not hits:
                raise ValueError(f"没有找到匹配 {key!r} 的记忆")
            if len(hits) > 1:
                raise ValueError(f"{key!r} 匹配到多条记忆，请改用 id：" + "、".join(e["id"] for e in hits))
            entry = hits[0]
            entry["recall_count"] = int(entry.get("recall_count", 0)) + 1
            entry["last_seen_at"] = _mood.iso(now_dt)
            entry["archived_at"] = None
            return entry

        return self._mutate(fn)

    def search(self, query, limit=5, now_dt=None, strengthen=True):
        """在衰减层与归档层中检索，按「相关度 × 当前权重」排序。

        strengthen=True（默认，对应「召回」语义）：命中的条目各强化一次，归档条目随之浮回衰减层。
        只想查看、不想影响权重时传 strengthen=False。
        """
        now_dt = now_dt or _mood.now()
        terms = tokenize(query)
        if not terms:
            return []
        scored = []
        for entry in self.load():
            relevance = relevance_of(entry, terms)
            if relevance > 0:
                scored.append((relevance * weight(entry, now_dt), relevance, entry))
        scored.sort(key=lambda item: (-item[0], item[2]["id"]))
        hits = [item[2] for item in scored[:max(0, int(limit))]]
        if strengthen and hits:
            for entry in hits:
                self.touch(entry["id"], now_dt)
            fresh = {e["id"]: e for e in self.load()}
            hits = [fresh[e["id"]] for e in hits]
        return hits

    def maintain(self, now_dt=None, dry_run=False):
        """夜间维护：把权重跌破阈值的衰减层条目归档（只写 archived_at，不删除）。"""
        now_dt = now_dt or _mood.now()

        if dry_run:
            entries = self.load()
            archived = [e["id"] for e in entries if should_archive(e, now_dt)]
            return {"archived": archived, "kept": sum(1 for e in entries if not e.get("archived_at"))}

        def fn(entries):
            archived = []
            for entry in entries:
                if should_archive(entry, now_dt):
                    archived.append(entry["id"])
                    entry["archived_at"] = _mood.iso(now_dt)
            return {"archived": archived, "kept": sum(1 for e in entries if not e.get("archived_at"))}

        return self._mutate(fn)

    def archive_many(self, ids, now_dt=None):
        """按 id 批量归档（只写 archived_at，不删除）；不存在或已归档的 id 会被忽略。

        供睡眠期固化合并重复 / 琐碎旧条目使用：归档后仍留在 jsonl 里，检索命中可浮回。
        """
        wanted = {str(i) for i in (ids or []) if i}
        now_dt = now_dt or _mood.now()

        def fn(entries):
            archived = []
            for entry in entries:
                if entry["id"] in wanted and not entry.get("archived_at"):
                    entry["archived_at"] = _mood.iso(now_dt)
                    archived.append(entry["id"])
            return archived

        return self._mutate(fn)

    # -- Core 层 --

    def core_text(self) -> str:
        return self.core_path.read_text(encoding="utf-8").strip() if self.core_path.exists() else ""

    def core_add(self, text, topic="未分类", confirm=False):
        """向 Core 层追加一条。Core 永不衰减，所以必须显式 confirm，避免把琐事写成永久记忆。"""
        if not confirm:
            raise ValueError("Core 层是永不衰减的常驻记忆，请确认「这是要一直记住的」后加 --confirm")
        text = (text or "").strip()
        if not text:
            raise ValueError("内容不能为空")
        topic = (topic or "未分类").strip() or "未分类"

        def fn(_entries):
            current = self.core_text()
            line = f"- {text}"
            if line in current.splitlines():
                raise ValueError("Core 层已有相同内容")
            heading = f"## {topic}"
            lines = current.splitlines()
            if not lines:
                body = f"# 核心层（Core）\n\n{heading}\n\n{line}\n"
            elif heading in lines:
                idx = lines.index(heading)
                end = next((i for i in range(idx + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
                # 去掉该节末尾的空行后再追加，保持节内格式整齐。
                while end > idx + 1 and not lines[end - 1].strip():
                    end -= 1
                lines[end:end] = [line]
                body = "\n".join(lines).rstrip() + "\n"
            else:
                body = "\n".join(lines).rstrip() + f"\n\n{heading}\n\n{line}\n"
            _mood.atomic_write_text(self.core_path, body)
            return line

        with _mood.write_lock(self.lock_path):
            return fn(None)

    # -- 每日快照 --

    def snapshot_generated_at(self):
        """读取现有快照的生成时间；不存在或格式不符时返回 None。"""
        if not self.snapshot_path.exists():
            return None
        match = SNAPSHOT_HEADER_RE.search(self.snapshot_path.read_text(encoding="utf-8")[:300])
        return _mood.parse_iso(match.group(1)) if match else None

    def build_snapshot(self, now_dt=None, force=False):
        """生成当日常驻快照并写盘。

        一天只生成一次：若今天的快照已存在且未指定 force，则原样保留，保证当天提示词前缀稳定、
        不打断缓存；白天发生的变化次日才反映进来。返回 (是否写入, 快照文本)。
        """
        now_dt = now_dt or _mood.now()
        generated = self.snapshot_generated_at()
        if generated and generated.date() == now_dt.date() and not force:
            return False, self.snapshot_path.read_text(encoding="utf-8")

        entries = self.load()
        core = self.core_text()
        consolidations = latest_consolidations(entries)
        # 睡眠沉淀单独用紧凑小节展示，不重复混进「最近该记得的」列表。
        decay = sorted((e for e in entries if layer_of(e) == DECAY
                        and CONSOLIDATION_TAG not in e.get("tags", [])),
                       key=lambda e: (-weight(e, now_dt), e["last_seen_at"]))
        lines, used = [], 0
        for entry in decay:
            line = format_entry(entry)
            # 至少保留权重最高的一条，其余条目在字数预算内择优。
            if lines and used + len(line) > SNAPSHOT_CHAR_BUDGET:
                continue
            lines.append(line)
            used += len(line)

        out = [f"<!-- living-memory snapshot | generated_at: {_mood.iso(now_dt)} -->",
               f"# 十香的常驻记忆（{now_dt:%Y-%m-%d}）", ""]
        if core:
            out += ["## 一直要记住的", "", core, ""]
        if consolidations:
            c_lines = format_consolidation_lines(consolidations)
            if c_lines:
                out += ["## 睡前沉淀", ""] + c_lines + [""]
        out += ["## 最近该记得的（择要）", ""]
        out += lines if lines else ["（暂时没有）"]
        text = "\n".join(out) + "\n"
        with _mood.write_lock(self.lock_path):
            _mood.atomic_write_text(self.snapshot_path, text)
        return True, text


# ---------- 检索 ----------

_SPLIT_RE = re.compile(r"[\s,，。！？、；：;:!?\.\(\)（）\[\]【】\"'“”]+")


def tokenize(query: str):
    """把查询切成关键词：按空白与标点切分，丢掉过短的英文词，避免单个字母命中一大片。"""
    terms = [t.lower() for t in _SPLIT_RE.split(query or "") if t.strip()]
    return [t for t in terms if len(t) >= 2 or not t.isascii()]


def relevance_of(entry: dict, terms) -> float:
    """相关度 0–1：命中标签记满一分，命中正文记 0.6 分，再按关键词个数归一化。"""
    text = entry["text"].lower()
    tags = [t.lower() for t in entry.get("tags", [])]
    score = 0.0
    for term in terms:
        if any(term in tag or tag in term for tag in tags):
            score += 1.0
        elif term in text:
            score += 0.6
    return score / len(terms)


def format_entry(entry: dict) -> str:
    tags = "、".join(entry.get("tags", []))
    suffix = f"（{tags}）" if tags else ""
    return f"- 【{KIND_LABEL[entry['kind']]}】{entry['text']}{suffix}"


def latest_consolidations(entries):
    """返回最新一批活跃的 sleep-consolidation 沉淀条目（同一次夜间固化写入的共享时间戳）。

    没有时返回空列表；同一批可能有多条洞察，一起进快照小节更完整，也避免随机只挑中一条。
    """
    candidates = [e for e in entries
                  if layer_of(e) == DECAY and CONSOLIDATION_TAG in e.get("tags", [])]
    if not candidates:
        return []

    def stamp(entry):
        value = entry.get("created_at") or entry.get("last_seen_at") or ""
        try:
            return _mood.parse_iso(value).timestamp()
        except Exception:
            return 0.0

    latest = max(stamp(e) for e in candidates)
    return [e for e in candidates if stamp(e) == latest]


def format_consolidation_lines(source):
    """把最新一批睡眠沉淀压成最多 3 行、总字数受限的紧凑小节条目，保持每日快照精简。"""
    items = source if isinstance(source, list) else [source]
    raw = re.sub(r"\s+", " ", " ".join((e.get("text") or "").strip() for e in items)).strip()
    if not raw:
        return []
    pieces = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", raw) if p.strip()]
    lines, used = [], 0
    for piece in pieces:
        if len(lines) >= SNAPSHOT_CONSOLIDATION_MAX_LINES:
            break
        room = SNAPSHOT_CONSOLIDATION_MAX_CHARS - used - 2  # 给 "- " 前缀留位置
        if room <= 0:
            break
        lines.append("- " + piece[:room])
        used += len(piece[:room]) + 2
    return lines


# ---------- 命令行 ----------

def _print_entry(entry, now_dt):
    print(f"{entry['id']}  {layer_of(entry):7s}  w={weight(entry, now_dt):.3f}  "
          f"recall={entry.get('recall_count', 0)}  {entry['text']}")


def main(argv=None, data_dir_override=None) -> int:
    parser = argparse.ArgumentParser(description="十香的分权重记忆引擎")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="新增一条衰减层记忆")
    p_add.add_argument("text")
    p_add.add_argument("--kind", choices=KINDS, default="episode")
    p_add.add_argument("--importance", choices=sorted(IMPORTANCE_LEVELS), default="medium")
    p_add.add_argument("--emotion", choices=sorted(EMOTION_LEVELS), default="medium")
    p_add.add_argument("--tags", default="", help="逗号分隔的标签")
    p_add.add_argument("--source", action="append", default=[], help="出处，可重复")

    p_touch = sub.add_parser("touch", help="强化一次（被聊到 / 被提起）")
    p_touch.add_argument("key", help="条目 id 或内容片段")

    p_search = sub.add_parser("search", help="检索衰减层与归档层")
    p_search.add_argument("query")
    p_search.add_argument("--limit", type=int, default=5)
    p_search.add_argument("--no-strengthen", action="store_true", help="只查看，不强化、不浮回")

    p_maint = sub.add_parser("maintain", help="归档低权重条目")
    p_maint.add_argument("--dry-run", action="store_true")

    p_snap = sub.add_parser("snapshot", help="生成当日常驻快照")
    p_snap.add_argument("--force", action="store_true", help="忽略「每天一次」的限制，强制重算")

    p_list = sub.add_parser("list", help="内部视图（含权重，勿发给 Koishi）")
    p_list.add_argument("--layer", choices=[DECAY, ARCHIVE])

    p_core = sub.add_parser("core", help="Core 层：查看或追加")
    core_sub = p_core.add_subparsers(dest="core_command", required=True)
    core_sub.add_parser("list")
    p_core_add = core_sub.add_parser("add")
    p_core_add.add_argument("text")
    p_core_add.add_argument("--topic", default="未分类")
    p_core_add.add_argument("--confirm", action="store_true", help="确认这是要一直记住的")

    p_mood = sub.add_parser("mood", help="余韵子命令，参数原样转发给 mood.py")
    p_mood.add_argument("rest", nargs=argparse.REMAINDER)

    args = parser.parse_args(argv)
    store = MemoryStore(data_dir_override)
    now_dt = _mood.now()
    try:
        if args.command == "add":
            entry = store.add(args.text, args.kind, args.importance, args.emotion,
                              [t for t in args.tags.split(",") if t.strip()], args.source, now_dt)
            print(f"已记下 {entry['id']}（{KIND_LABEL[entry['kind']]}）")
        elif args.command == "touch":
            entry = store.touch(args.key, now_dt)
            print(f"已强化 {entry['id']}（被提起 {entry['recall_count']} 次）")
        elif args.command == "search":
            hits = store.search(args.query, args.limit, now_dt, strengthen=not args.no_strengthen)
            if not hits:
                print("没有相关的记忆")
            for entry in hits:
                _print_entry(entry, now_dt)
        elif args.command == "maintain":
            result = store.maintain(now_dt, dry_run=args.dry_run)
            verb = "将会归档" if args.dry_run else "已归档"
            print(f"{verb} {len(result['archived'])} 条，衰减层保留 {result['kept']} 条"
                  + ("：" + "、".join(result["archived"]) if result["archived"] else ""))
        elif args.command == "snapshot":
            written, _ = store.build_snapshot(now_dt, force=args.force)
            print("已生成今日快照" if written else "今日快照已存在，未改写（加 --force 可强制重算）")
        elif args.command == "list":
            entries = [e for e in store.load() if not args.layer or layer_of(e) == args.layer]
            if not entries:
                print("（空）")
            for entry in sorted(entries, key=lambda e: -weight(e, now_dt)):
                _print_entry(entry, now_dt)
        elif args.command == "core":
            if args.core_command == "list":
                print(store.core_text() or "（Core 层还是空的）")
            else:
                store.core_add(args.text, args.topic, confirm=args.confirm)
                print("已写入 Core 层")
        elif args.command == "mood":
            return _mood.main(args.rest, data_dir_override)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    # 按路径直接运行脚本时，把仓库根目录加进 import 路径，数据目录的默认值才能导入 hermes_constants。
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.exit(main())
