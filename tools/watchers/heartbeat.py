"""Zero-token heartbeat scheduler and resident daemon.

This module owns everything behind the ``heartbeat`` tool that needs no model call:

* the persisted schedule at ``<hermes home>/heartbeat/schedule.json`` (atomic writes, guarded by an
  advisory file lock so the tool and the daemon never lose each other's edits);
* relative / ISO-8601 time parsing in the fixed Asia/Shanghai (UTC+8) timezone;
* the quiet window 01:00-06:00 (local), where due items wait until 06:00 unless ``ignore_quiet``;
* due-item firing through the existing watcher spool (``<hermes home>/watchers/heartbeat/events.jsonl``),
  which the gateway already drains and injects into the main session as a wake line;
* one-shot removal, ``hourly`` / ``daily`` rolling, a mid-conversation ``chat-pause`` nudge
  (10-25 min after the assistant's last real reply, once per reply) and an ``idle-fallback``
  wake every ``HEARTBEAT_IDLE_FALLBACK_S`` seconds (default 2 h) regardless of pending items;
* the resident loop itself (``HeartbeatDaemon``), which only polls the schedule file and never
  calls a model or spends a token.

【中文说明】
职责：``heartbeat`` 工具的纯逻辑与常驻守护进程，本身零 LLM / 零 Token。
- 待办列表原子持久化在 ``<HERMES_HOME>/heartbeat/schedule.json``；读写都加 ``schedule.lock``
  文件锁，避免工具进程与 daemon 同时读-改-写时互相覆盖。
- 时间统一用 Asia/Shanghai（固定 UTC+8，不依赖系统 tzdata）：支持 ISO-8601 与 ``+30m`` / ``+2h``
  这类相对时间；``at`` 字段保存规范化后的 ISO 字符串，``at_ts`` 保存 epoch 秒用于比较。
- 静默段本地 01:00–06:00：到点事项不唤醒，保留在 pending 里，06:00 后的第一次检查再触发；
  ``ignore_quiet=true`` 的事项不受静默段限制。
- 到点唤醒复用 watcher spool：往 ``<HERMES_HOME>/watchers/heartbeat/events.jsonl`` 追加一条
  带 id/at/note 的事件，gateway 现有 drain 链路会把它渲染成 ``[HEARTBEAT] {...}`` 唤醒主会话。
- 一次性事项触发后移出 pending；``hourly`` / ``daily`` 自动滚动到严格晚于当前时间的下一次，
  不补发过去漏掉的多次。
- gateway 在每个真实回合开始/结束时写 ``<HERMES_HOME>/heartbeat/activity.json``（原子写）：
  ``last_user_at`` / ``last_assistant_at`` / ``working``；内部通知轮次（心跳、watcher、异步委派
  完成）不计入真实聊天时间。
- 新增 ``chat-pause``：非静默段、不在工作状态、``last_assistant_at >= last_user_at`` 且距
  ``last_assistant_at`` 达到按该时间戳确定性生成的 600–1500 秒阈值（可用
  ``HEARTBEAT_CHAT_PAUSE_MIN_S`` / ``HEARTBEAT_CHAT_PAUSE_MAX_S`` 覆盖）时触发一次；
  ``schedule.json`` 的 ``last_chat_pause_for`` 保证同一回复只轻拍一次。
- ``idle-fallback`` 不再要求 pending 为空：非静默段、不在工作状态、且距
  ``max(last_user_at, last_assistant_at, last_wake_at)`` 达到阈值（默认 7200 秒，可用
  ``HEARTBEAT_IDLE_FALLBACK_S`` 覆盖）时发一次轻量唤醒。
- daemon 每 10 秒（``HEARTBEAT_TICK_S`` 可覆盖）检查一次，只写状态文件与事件文件，不调用模型。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

# 以文件方式运行时（daemon 从仓库根目录启动）__package__ 为空，需要手动把仓库根目录加入导入路径。
if __package__ in (None, ""):  # run as a file by a daemon launched from the checkout root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.watchers import spool

# 固定 Asia/Shanghai（UTC+8，中国不实行夏令时），避免依赖系统 tzdata。
SHANGHAI_TZ = timezone(timedelta(hours=8))

HEARTBEAT_KIND = "heartbeat"
SCHEDULE_DIR = "heartbeat"
SCHEDULE_FILE = "schedule.json"
SCHEDULE_LOCK = "schedule.lock"
ACTIVITY_FILE = "activity.json"
ACTIVITY_LOCK = "activity.lock"

# 静默段：本地 [01:00, 06:00) 不唤醒。
QUIET_START_HOUR = 1
QUIET_END_HOUR = 6

# 轮询间隔默认 10 秒（任务要求 10–15 秒）；可用环境变量覆盖，测试里也可传 tick_s。
TICK_S = 10.0
TICK_ENV = "HEARTBEAT_TICK_S"

# 空闲兜底默认 2 小时；可用环境变量覆盖。不再要求 pending 为空（常驻 daily 条目会让列表永不为空）。
IDLE_FALLBACK_S = 7200.0
IDLE_FALLBACK_ENV = "HEARTBEAT_IDLE_FALLBACK_S"
IDLE_FALLBACK_ID = "idle-fallback"
IDLE_FALLBACK_NOTE = (
    "距离上次对话或唤醒已过一段时间，由你自主决定是否发消息、安排新计划或保持 [SILENT]"
)

# 聊到一半停顿轻拍：助手回复后 10–25 分钟（600–1500 秒）无新用户消息时触发一次。
# 阈值按 last_assistant_at 确定性生成，daemon 每轮 tick 结果一致；可用环境变量覆盖上下限。
CHAT_PAUSE_ID = "chat-pause"
CHAT_PAUSE_MIN_S = 600.0
CHAT_PAUSE_MAX_S = 1500.0
CHAT_PAUSE_MIN_ENV = "HEARTBEAT_CHAT_PAUSE_MIN_S"
CHAT_PAUSE_MAX_ENV = "HEARTBEAT_CHAT_PAUSE_MAX_S"
CHAT_PAUSE_NOTE = (
    "对方已经十多分钟没回消息了，看一眼上下文：如果话题正聊到一半可以自然问一句在干嘛/还在不在；"
    "如果是道别、上课或工作状态就保持 [SILENT]"
)

# 重复类型及对应秒数；none 表示一次性。
REPEAT_SECONDS = {"hourly": 3600.0, "daily": 86400.0}
REPEATS = ("none", "hourly", "daily")

_REL_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([smhd])", re.IGNORECASE)
_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}


def tick_s() -> float:
    """轮询间隔秒数（``HEARTBEAT_TICK_S``，默认 10；非法或非正数时回退默认值）。

    中文：每次启动/调用都重新读环境变量；解析失败或 <=0 时用默认 10 秒，绝不禁用守护循环。
    """
    raw = os.environ.get(TICK_ENV, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return TICK_S
    return value if value > 0 else TICK_S


def idle_fallback_s() -> float:
    """空闲兜底阈值秒数（``HEARTBEAT_IDLE_FALLBACK_S``，默认 7200；非法或非正数回退默认）。

    中文：允许测试或用户把兜底间隔调短/调长；配错时用 2 小时，不会变成 0 导致刷屏。
    """
    raw = os.environ.get(IDLE_FALLBACK_ENV, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return IDLE_FALLBACK_S
    return value if value > 0 else IDLE_FALLBACK_S


def _positive_env(name: str, default: float) -> float:
    """读取正数秒数环境变量；缺失、非法或 <=0 时回退 *default*。"""
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def chat_pause_min_s() -> float:
    """chat-pause 阈值下限秒数（``HEARTBEAT_CHAT_PAUSE_MIN_S``，默认 600）。"""
    return _positive_env(CHAT_PAUSE_MIN_ENV, CHAT_PAUSE_MIN_S)


def chat_pause_max_s() -> float:
    """chat-pause 阈值上限秒数（``HEARTBEAT_CHAT_PAUSE_MAX_S``，默认 1500）。"""
    return _positive_env(CHAT_PAUSE_MAX_ENV, CHAT_PAUSE_MAX_S)


def chat_pause_threshold(last_assistant_at: float) -> float:
    """Deterministic 600-1500 s threshold for one assistant reply timestamp.

    中文：按 ``last_assistant_at`` 做确定性哈希，映射到 ``[min, max]`` 秒，保证同一回复在
    daemon 的每轮 tick 得到同一个阈值（不会每轮重抽导致提前触发）。上下限由环境变量覆盖；
    若上限小于下限则按下限处理。
    """
    low = chat_pause_min_s()
    high = chat_pause_max_s()
    if high <= low:
        return low
    digest = hashlib.sha256(f"{float(last_assistant_at):.6f}".encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return low + fraction * (high - low)


# ── 时间解析 / 格式化 ─────────────────────────────────────────────────────────

def parse_at(value: Any, *, now: float | None = None) -> float:
    """Parse an ISO-8601 timestamp or a relative ``+30m`` / ``+2h`` / ``+1h30m`` into epoch seconds.

    中文：把 ``at`` 解析成 epoch 秒。支持：
    - 相对时间：以 ``+`` 开头，由 ``s/m/h/d`` 单位组成，可连写（如 ``+30m``、``+2h``、``+1h30m``），
      基准是 ``now``（缺省当前时间）；
    - ISO-8601：带时区按原时区换算；不带时区按 Asia/Shanghai 解释；结尾 ``Z`` 视为 UTC。
    空值、无法解析或相对时间未消耗完整字符串时抛 ``ValueError``，由工具转成拒绝结果。
    """
    text = str(value or "").strip()
    if not text:
        raise ValueError("at is required: an ISO-8601 time or a relative time like '+30m' or '+2h'")
    base = time.time() if now is None else float(now)
    if text.startswith("+"):
        body = text[1:].strip()
        tokens = _REL_TOKEN_RE.findall(body)
        leftover = _REL_TOKEN_RE.sub("", body).strip()
        if not tokens or leftover:
            raise ValueError(f"Bad relative time {value!r}; use forms like '+30m', '+2h', '+1h30m'.")
        seconds = sum(float(amount) * _UNIT_SECONDS[unit.lower()] for amount, unit in tokens)
        return base + seconds
    iso = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        moment = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise ValueError(f"Bad time {value!r}; use ISO-8601 or a relative time like '+30m'.") from exc
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=SHANGHAI_TZ)
    return moment.timestamp()


def format_at(ts: float) -> str:
    """Epoch seconds -> ISO-8601 string in Asia/Shanghai with second precision (``2026-12-28T10:00:00+08:00``).

    中文：统一输出带 +08:00 偏移的 ISO 字符串，模型和用户看到的都是本地时间。
    """
    return datetime.fromtimestamp(float(ts), SHANGHAI_TZ).isoformat(timespec="seconds")


def in_quiet_hours(ts: float) -> bool:
    """Whether *ts* falls in the local quiet window [01:00, 06:00) Asia/Shanghai.

    中文：静默段判定只看本地小时，01:00 起算、06:00 整点结束（06:00 可以唤醒）。
    """
    local = datetime.fromtimestamp(float(ts), SHANGHAI_TZ)
    return QUIET_START_HOUR <= local.hour < QUIET_END_HOUR


def quiet_end_ts(ts: float) -> float:
    """The next local 06:00 after *ts* (used by callers that want to display the deferral target).

    中文：``ts`` 所在静默段结束的 06:00 epoch 秒；不在静默段时也返回之后最近的 06:00。
    """
    local = datetime.fromtimestamp(float(ts), SHANGHAI_TZ)
    end = local.replace(hour=QUIET_END_HOUR, minute=0, second=0, microsecond=0)
    if end <= local:
        end += timedelta(days=1)
    return end.timestamp()


def next_occurrence(at_ts: float, repeat: str, now: float) -> float | None:
    """Next epoch time strictly after *now* for a repeating item; ``None`` for ``repeat='none'``.

    中文：重复事项的下一次时间。从原定 ``at_ts`` 起按固定秒数向前滚，直到严格大于 ``now``；
    这样在静默段顺延触发或机器休眠后，不会把过去漏掉的多次一次性补发出来。
    """
    step = REPEAT_SECONDS.get(str(repeat or "none").lower())
    if step is None:
        return None
    at_ts = float(at_ts)
    if at_ts > now:
        return at_ts
    steps = int((now - at_ts) // step) + 1
    return at_ts + steps * step


# ── 日程持久化 ────────────────────────────────────────────────────────────────

def schedule_path(home: Any) -> Path:
    """``<hermes home>/heartbeat/schedule.json``。"""
    return Path(home) / SCHEDULE_DIR / SCHEDULE_FILE


def activity_path(home: Any) -> Path:
    """``<hermes home>/heartbeat/activity.json``（主会话活跃状态，gateway 写、daemon 读）。"""
    return Path(home) / SCHEDULE_DIR / ACTIVITY_FILE


def watcher_dir(home: Any) -> Path:
    """Spool directory shared with the gateway's watcher drain: ``<home>/watchers/heartbeat``."""
    return spool.state_dir(home, HEARTBEAT_KIND)


@contextmanager
def _advisory_lock(lock_path: Path) -> Iterator[None]:
    """Exclusive advisory flock around one file read-modify-write.

    中文：在 *lock_path* 上加 flock 串行化多个写者；非 POSIX 平台没有 fcntl 时退化为不加锁。
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # non-POSIX: atomic replace still protects readers
        yield
        return
    with open(lock_path, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def schedule_lock(home: Any) -> Iterator[None]:
    """Exclusive advisory lock around one schedule read-modify-write.

    中文：用 ``<home>/heartbeat/schedule.lock`` 上的 flock 串行化工具与 daemon 的读-改-写。
    """
    with _advisory_lock(Path(home) / SCHEDULE_DIR / SCHEDULE_LOCK):
        yield


@contextmanager
def activity_lock(home: Any) -> Iterator[None]:
    """Exclusive advisory lock around one activity read-modify-write.

    中文：用 ``<home>/heartbeat/activity.lock`` 串行化 gateway 多个并发回合对 activity.json 的更新。
    """
    with _advisory_lock(Path(home) / SCHEDULE_DIR / ACTIVITY_LOCK):
        yield


def _normalize_item(raw: Any) -> dict[str, Any] | None:
    """Validate one stored item and fill derived fields; ``None`` when it cannot be used.

    中文：把 schedule.json 里的一条记录规范成固定结构。缺少 id 或时间无法解析的记录直接丢弃
    （手工改坏文件的容错），``at_ts`` 缺失时从 ``at`` 补算，重复类型不认识时退回 ``none``。
    """
    if not isinstance(raw, dict):
        return None
    item_id = str(raw.get("id") or "").strip()
    if not item_id:
        return None
    at_text = str(raw.get("at") or "").strip()
    raw_ts = raw.get("at_ts")
    try:
        at_ts = float(raw_ts) if raw_ts not in (None, "") else parse_at(at_text)
    except (TypeError, ValueError):
        if not at_text:
            return None
        try:
            at_ts = parse_at(at_text)
        except ValueError:
            return None
    repeat = str(raw.get("repeat") or "none").strip().lower()
    if repeat not in REPEATS:
        repeat = "none"
    return {
        "id": item_id,
        "at": at_text or format_at(at_ts),
        "at_ts": at_ts,
        "note": str(raw.get("note") or ""),
        "repeat": repeat,
        "ignore_quiet": bool(raw.get("ignore_quiet")),
        "created_at": float(raw.get("created_at") or 0.0),
    }


def load_schedule(home: Any) -> dict[str, Any]:
    """Read and normalize ``schedule.json``; missing/corrupt files yield an empty schedule.

    中文：读取待办文件。文件不存在或损坏时返回空日程，不让 daemon 崩溃；pending 统一按时间排序。
    """
    raw = spool.read_json(schedule_path(home))
    pending = []
    raw_pending = raw.get("pending")
    if isinstance(raw_pending, list):
        for entry in raw_pending:
            item = _normalize_item(entry)
            if item is not None:
                pending.append(item)
    pending.sort(key=lambda item: item["at_ts"])
    try:
        last_wake_at = float(raw.get("last_wake_at") or 0.0)
    except (TypeError, ValueError):
        last_wake_at = 0.0
    try:
        last_chat_pause_for = float(raw.get("last_chat_pause_for") or 0.0)
    except (TypeError, ValueError):
        last_chat_pause_for = 0.0
    return {
        "version": 1,
        "pending": pending,
        "last_wake_at": last_wake_at,
        "last_chat_pause_for": last_chat_pause_for,
    }


def save_schedule(home: Any, schedule: dict[str, Any]) -> None:
    """Atomically write the schedule (tmp file + ``os.replace``); caller holds ``schedule_lock``.

    中文：原子落盘，读方永远看不到写了一半的 JSON；调用方负责持有 ``schedule_lock``。
    """
    payload = {
        "version": int(schedule.get("version") or 1),
        "pending": sorted(schedule.get("pending") or [], key=lambda item: float(item.get("at_ts") or 0.0)),
        "last_wake_at": float(schedule.get("last_wake_at") or 0.0),
        "last_chat_pause_for": float(schedule.get("last_chat_pause_for") or 0.0),
    }
    spool.write_json(schedule_path(home), payload)


# ── 主会话活跃状态（gateway 写入，daemon 读取） ────────────────────────────────

def load_activity(home: Any) -> dict[str, Any]:
    """Read ``activity.json``; missing/corrupt files yield zeroed, non-working state.

    中文：读取主会话活跃状态。文件不存在或损坏时返回全 0 / working=False，保证 daemon 不崩溃，
    也不会因为缺文件误触发 chat-pause。
    """
    raw = spool.read_json(activity_path(home))

    def _ts(key: str) -> float:
        try:
            return float(raw.get(key) or 0.0)
        except (TypeError, ValueError):
            return 0.0

    return {
        "version": 1,
        "last_user_at": _ts("last_user_at"),
        "last_assistant_at": _ts("last_assistant_at"),
        "working": bool(raw.get("working")),
        "updated_at": _ts("updated_at"),
    }


def save_activity(home: Any, activity: dict[str, Any]) -> None:
    """Atomically write ``activity.json``; caller holds ``activity_lock``.

    中文：原子落盘主会话活跃状态；调用方负责持有 ``activity_lock``。
    """
    payload = {
        "version": 1,
        "last_user_at": float(activity.get("last_user_at") or 0.0),
        "last_assistant_at": float(activity.get("last_assistant_at") or 0.0),
        "working": bool(activity.get("working")),
        "updated_at": float(activity.get("updated_at") or 0.0),
    }
    spool.write_json(activity_path(home), payload)


def record_user_activity(home: Any, *, now: float | None = None,
                         working: bool | None = None) -> dict[str, Any]:
    """Record a real user message timestamp (optionally updating ``working``).

    中文：真实用户消息到达时调用，刷新 ``last_user_at``；传入 ``working`` 时一并更新工作状态。
    """
    moment = time.time() if now is None else float(now)
    with activity_lock(home):
        activity = load_activity(home)
        activity["last_user_at"] = moment
        if working is not None:
            activity["working"] = bool(working)
        activity["updated_at"] = moment
        save_activity(home, activity)
    return activity


def record_assistant_activity(home: Any, *, now: float | None = None,
                              working: bool | None = None) -> dict[str, Any]:
    """Record an assistant reply completion timestamp (optionally updating ``working``).

    中文：助手真实回复完成时调用，刷新 ``last_assistant_at``；传入 ``working`` 时一并更新工作状态。
    """
    moment = time.time() if now is None else float(now)
    with activity_lock(home):
        activity = load_activity(home)
        activity["last_assistant_at"] = moment
        if working is not None:
            activity["working"] = bool(working)
        activity["updated_at"] = moment
        save_activity(home, activity)
    return activity


def set_working(home: Any, working: bool, *, now: float | None = None) -> dict[str, Any]:
    """Update only the ``working`` flag (turn start/end, background delegation state).

    中文：只更新工作状态（回合开始/结束、后台委派是否仍在运行），不动聊天时间戳。
    """
    moment = time.time() if now is None else float(now)
    with activity_lock(home):
        activity = load_activity(home)
        activity["working"] = bool(working)
        activity["updated_at"] = moment
        save_activity(home, activity)
    return activity


def _new_id(pending: list[dict[str, Any]]) -> str:
    """A short unique pending id (``hb-<8 hex>``), retried if it collides with a live item.

    中文：生成 ``hb-`` 前缀的短 id；与现有 pending 冲突时重试，避免 remove/update 误伤。
    """
    taken = {item["id"] for item in pending}
    while True:
        candidate = "hb-" + uuid.uuid4().hex[:8]
        if candidate not in taken:
            return candidate


def _validate_repeat(repeat: Any) -> str:
    """Normalize and validate a repeat value; raises ``ValueError`` for unknown values.

    中文：重复类型只接受 none / hourly / daily，大小写不敏感；其它值直接报错而不是悄悄改成 none。
    """
    value = str(repeat if repeat is not None else "none").strip().lower() or "none"
    if value not in REPEATS:
        raise ValueError(f"Bad repeat {repeat!r}; use one of: {', '.join(REPEATS)}.")
    return value


def add_item(home: Any, *, at: Any, note: Any, repeat: Any = "none", ignore_quiet: Any = False,
             now: float | None = None) -> dict[str, Any]:
    """Add one pending item under the schedule lock and return it.

    中文：新增待办。``note`` 必填（到点提醒自己做什么）；``at`` 支持 ISO-8601 或相对时间；
    新事项按时间排序写回，返回规范化后的记录。
    """
    text = str(note or "").strip()
    if not text:
        raise ValueError("note is required: what you want to be reminded of at that time")
    repeat_value = _validate_repeat(repeat)
    at_ts = parse_at(at, now=now)
    with schedule_lock(home):
        schedule = load_schedule(home)
        item = {
            "id": _new_id(schedule["pending"]),
            "at": format_at(at_ts),
            "at_ts": at_ts,
            "note": text,
            "repeat": repeat_value,
            "ignore_quiet": bool(ignore_quiet),
            "created_at": time.time() if now is None else float(now),
        }
        schedule["pending"].append(item)
        save_schedule(home, schedule)
    return item


def update_item(home: Any, item_id: Any, *, at: Any = None, note: Any = None, repeat: Any = None,
                ignore_quiet: Any = None, now: float | None = None) -> dict[str, Any] | None:
    """Update fields of a pending item by id; ``None`` when no such id exists.

    中文：按 id 修改一条待办；只改传入的字段。改 ``at`` 会重算 ``at_ts`` 与规范化 ISO 字符串，
    改 ``repeat`` 会校验取值，最后重新按时间排序保存。
    """
    target = str(item_id or "").strip()
    if not target:
        raise ValueError("id is required for update")
    repeat_value = _validate_repeat(repeat) if repeat is not None else None
    with schedule_lock(home):
        schedule = load_schedule(home)
        updated: dict[str, Any] | None = None
        for item in schedule["pending"]:
            if item["id"] != target:
                continue
            if at is not None and str(at).strip():
                at_ts = parse_at(at, now=now)
                item["at_ts"] = at_ts
                item["at"] = format_at(at_ts)
            if note is not None:
                item["note"] = str(note).strip()
            if repeat_value is not None:
                item["repeat"] = repeat_value
            if ignore_quiet is not None:
                item["ignore_quiet"] = bool(ignore_quiet)
            updated = dict(item)
            break
        if updated is None:
            return None
        save_schedule(home, schedule)
    return updated


def remove_item(home: Any, item_id: Any) -> dict[str, Any] | None:
    """Remove a pending item by id; returns the removed item or ``None`` when absent.

    中文：按 id 删除一条待办；不存在返回 None，由工具转成拒绝结果。
    """
    target = str(item_id or "").strip()
    if not target:
        raise ValueError("id is required for remove")
    with schedule_lock(home):
        schedule = load_schedule(home)
        for index, item in enumerate(schedule["pending"]):
            if item["id"] == target:
                removed = schedule["pending"].pop(index)
                save_schedule(home, schedule)
                return removed
    return None


def list_items(home: Any) -> list[dict[str, Any]]:
    """The pending list sorted by time (read-only).

    中文：返回按 ``at_ts`` 排序的 pending 列表副本，供 list 动作展示。
    """
    return sorted(load_schedule(home)["pending"], key=lambda item: item["at_ts"])


# ── 到点触发 / 重复滚动 / chat-pause / 空闲兜底 ───────────────────────────────

def _default_emit(home: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Append one heartbeat event to the watcher spool (the gateway drains it as a wake).

    中文：默认发射器——把事件追加到 ``<home>/watchers/heartbeat/events.jsonl``，复用 gateway 的
    watcher spool drain；目录不存在时先创建，保证空 home 上也能写出事件。
    """
    directory = watcher_dir(home)

    def emit(record: dict[str, Any]) -> dict[str, Any]:
        directory.mkdir(parents=True, exist_ok=True)
        return spool.append_event(directory, record)

    return emit


def process_due(home: Any, *, now: float | None = None,
                emit: Callable[[dict[str, Any]], Any] | None = None) -> list[dict[str, Any]]:
    """One scheduler pass: fire due items, chat-pause, and the idle fallback.

    Returns the records that were emitted. The whole read-modify-write runs under
    ``schedule_lock``; an emit failure leaves that item pending so the next tick retries it.

    中文：daemon 的每次检查都调用这里。要点：
    - 到点（``at_ts <= now``）且在静默段（01:00–06:00）且未标记 ``ignore_quiet``：留在 pending，
      06:00 后第一次检查再触发；
    - 成功发出事件后：一次性事项删除，重复事项滚动到严格晚于 ``now`` 的下一次；
    - 每次成功唤醒都把 ``last_wake_at`` 更新为 ``now``；
    - ``chat-pause``：非静默段、不在工作状态、``last_assistant_at >= last_user_at``、距
      ``last_assistant_at`` 达到确定性阈值（600–1500 秒，env 可覆盖）且该时间戳未轻拍过时触发；
      触发后记录 ``last_chat_pause_for``，同一回复绝不重复；
    - ``idle-fallback``：不再要求 pending 为空；非静默段、不在工作状态、距
      ``max(last_user_at, last_assistant_at, last_wake_at)`` 达到阈值（默认 7200 秒）时触发一次；
      从未有任何记录（全 0）视为早已超过阈值，触发后把 ``last_wake_at`` 记为本次时间。
    发射失败（例如磁盘暂时不可写）只跳过该事项并保留，下一轮重试。
    """
    moment = time.time() if now is None else float(now)
    emitter = emit or _default_emit(home)
    fired: list[dict[str, Any]] = []
    quiet = in_quiet_hours(moment)
    with schedule_lock(home):
        schedule = load_schedule(home)
        activity = load_activity(home)
        working = bool(activity.get("working"))
        last_user_at = float(activity.get("last_user_at") or 0.0)
        last_assistant_at = float(activity.get("last_assistant_at") or 0.0)
        last_wake_at = float(schedule.get("last_wake_at") or 0.0)
        last_chat_pause_for = float(schedule.get("last_chat_pause_for") or 0.0)
        kept: list[dict[str, Any]] = []
        for item in schedule["pending"]:
            due = float(item["at_ts"]) <= moment
            if not due:
                kept.append(item)
                continue
            if quiet and not item.get("ignore_quiet"):
                kept.append(item)  # 静默段顺延：保持原 at_ts，06:00 后第一轮自然触发
                continue
            record = {"id": item["id"], "at": item["at"], "note": item["note"]}
            try:
                emitter(record)
            except Exception:
                kept.append(item)  # 发射失败：保留事项，下一轮重试
                continue
            fired.append(record)
            last_wake_at = moment
            following = next_occurrence(item["at_ts"], item.get("repeat") or "none", moment)
            if following is not None:
                item["at_ts"] = following
                item["at"] = format_at(following)
                kept.append(item)
        schedule["pending"] = kept

        # chat-pause：聊到一半停顿轻拍。工作状态（回合运行中/后台委派未完成）不打扰；
        # 只有助手刚回完且用户还没接话（last_assistant_at >= last_user_at）才考虑。
        if (not quiet and not working and last_assistant_at > 0
                and last_assistant_at >= last_user_at
                and last_chat_pause_for != last_assistant_at
                and moment - last_assistant_at >= chat_pause_threshold(last_assistant_at)):
            record = {"id": CHAT_PAUSE_ID, "note": CHAT_PAUSE_NOTE}
            try:
                emitter(record)
            except Exception:
                pass  # 发射失败：不记 last_chat_pause_for，下一轮重试
            else:
                fired.append(record)
                last_wake_at = moment
                last_chat_pause_for = last_assistant_at

        # idle-fallback：不再要求 pending 为空；以最近真实对话或任意唤醒中最新者为基线。
        baseline = max(last_user_at, last_assistant_at, last_wake_at)
        if not quiet and not working and moment - baseline >= idle_fallback_s():
            record = {"id": IDLE_FALLBACK_ID, "note": IDLE_FALLBACK_NOTE}
            try:
                emitter(record)
            except Exception:
                pass
            else:
                fired.append(record)
                last_wake_at = moment
        schedule["last_wake_at"] = last_wake_at
        schedule["last_chat_pause_for"] = last_chat_pause_for
        save_schedule(home, schedule)
    return fired


# ── 常驻守护进程 ──────────────────────────────────────────────────────────────

def _log(message: str) -> None:
    """One metadata-only line to stderr (appended to ``watchers/heartbeat/daemon.log``).

    中文：向 stderr 写一行日志（由工具重定向到 daemon.log）；只记元数据，不记 note 原文。
    """
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime())} {message}", file=sys.stderr, flush=True)


def write_status(home: Any, *, state: str, started_at: float, counters: dict[str, int],
                 last_wake_at: float, last_error: str | None, pending_count: int,
                 stop_reason: str | None = None) -> None:
    """Write the daemon status file (pid, state, heartbeat, counters); failures are ignored.

    中文：写 ``watchers/heartbeat/status.json``，供工具 status/stop 与 gateway 恢复逻辑判断存活；
    状态目录不可写时只丢状态行，不影响调度循环。
    """
    status: dict[str, Any] = {
        "kind": HEARTBEAT_KIND,
        "pid": os.getpid(),
        "pid_start": spool.process_start(os.getpid()),
        "state": state,
        "heartbeat_at": time.time(),
        "started_at": started_at,
        "counters": dict(counters),
        "last_wake_at": last_wake_at,
        "last_error": last_error,
        "pending_count": pending_count,
    }
    if stop_reason:
        status["stop_reason"] = stop_reason
    try:
        spool.write_status(watcher_dir(home), **status)
    except OSError:
        pass


class HeartbeatDaemon:
    """Resident zero-token loop: poll the schedule, emit due wakes, keep status fresh.

    中文：heartbeat 常驻循环。每次 ``run_once`` 只做一次 ``process_due``（读文件、比时间、写事件），
    然后写状态文件并等待下一个 tick；不调用模型、不消耗 Token。停止由 SIGTERM/SIGINT 调用
    ``request_stop`` 触发，退出时把状态写成 stopped。
    """

    def __init__(self, home: Any, *, tick: float | None = None,
                 clock: Callable[[], float] = time.time) -> None:
        self.home = Path(home)
        self._tick = float(tick) if tick is not None else tick_s()
        self._clock = clock
        self._stop = threading.Event()
        self.counters = {"fired": 0, "idle_fallback": 0, "chat_pause": 0, "errors": 0}
        self.last_error: str | None = None
        self.last_wake_at = 0.0
        self.pending_count = 0
        self.started_at = 0.0

    def request_stop(self) -> None:
        """Ask the loop to exit at its next wakeup (called from the signal handler).

        中文：请求停止；主循环的 ``Event.wait`` 会立即返回并退出。
        """
        self._stop.set()

    def run_once(self) -> list[dict[str, Any]]:
        """Run one scheduler pass and refresh cached counters from the schedule file.

        中文：执行一轮调度，统计本次触发数（区分普通到点、idle-fallback 与 chat-pause）并刷新缓存字段。
        """
        fired = process_due(self.home, now=self._clock())
        for record in fired:
            if record.get("id") == IDLE_FALLBACK_ID:
                self.counters["idle_fallback"] += 1
            elif record.get("id") == CHAT_PAUSE_ID:
                self.counters["chat_pause"] += 1
            else:
                self.counters["fired"] += 1
        schedule = load_schedule(self.home)
        self.last_wake_at = float(schedule.get("last_wake_at") or 0.0)
        self.pending_count = len(schedule["pending"])
        return fired

    def _beat(self, state: str, stop_reason: str | None = None) -> None:
        """Persist the current status line for this daemon process.

        中文：写一次状态行（state / heartbeat_at / 计数器 / pending 数）。
        """
        write_status(self.home, state=state, started_at=self.started_at, counters=self.counters,
                     last_wake_at=self.last_wake_at, last_error=self.last_error,
                     pending_count=self.pending_count, stop_reason=stop_reason)

    def run(self) -> None:
        """Main loop until stopped; each tick is one file-only scheduler pass.

        中文：主循环。启动先写 running 状态，之后每 tick 调 ``run_once``；单轮异常只计数并记
        ``last_error``（类型名），不让 daemon 退出；停止后写 stopped 状态并返回。
        """
        self.started_at = self._clock()
        self._beat("running")
        _log(f"started kind={HEARTBEAT_KIND} pid={os.getpid()} tick={self._tick:g}s")
        try:
            while not self._stop.is_set():
                try:
                    self.run_once()
                    self.last_error = None
                except Exception as exc:  # noqa: BLE001 -- 常驻进程必须吞掉单轮异常继续下一轮
                    self.counters["errors"] += 1
                    self.last_error = type(exc).__name__
                    _log(f"tick failed error={self.last_error}")
                self._beat("running")
                self._stop.wait(self._tick)
        finally:
            self._beat("stopped", stop_reason="heartbeat stop")
            _log("stopped")


def main(argv: list[str] | None = None) -> int:
    """Process entry: ``heartbeat.py --home <hermes home>``; SIGTERM/SIGINT stop cleanly.

    中文：daemon 进程入口。``--home`` 传 hermes home（不是 watcher 状态目录），内部自行推导
    ``heartbeat/schedule.json`` 与 ``watchers/heartbeat/``；信号处理器只请求停止，由主循环收尾。
    """
    parser = argparse.ArgumentParser(description="Run the zero-token heartbeat scheduler daemon.")
    parser.add_argument("--home", required=True, help="hermes home directory (holds heartbeat/ and watchers/)")
    args = parser.parse_args(argv)
    daemon = HeartbeatDaemon(args.home)

    def _handle_signal(*_: Any) -> None:
        daemon.request_stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(ValueError, OSError, RuntimeError):
            signal.signal(sig, _handle_signal)
    daemon.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
