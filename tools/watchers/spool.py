"""Where a watcher daemon and the gateway exchange events, with no IPC beyond files.

``<hermes home>/watchers/<kind>/`` holds:

    route.json     who to wake (written by ``watcher_tool`` at start; session ids only, no secrets)
    desired.json   what the user asked for: ``running`` (last action was ``start``) or ``stopped``.
                   Read by the gateway at boot to bring back a daemon a restart killed
                   (``restore_watcher_daemons``); it is the intent, ``status.json`` the fact
    status.json    the daemon's pid, state and heartbeat (rewritten in place)
    events.jsonl   one brain-layer event per line, appended by the daemon, read by the gateway
    daemon.log     the daemon's stderr (errors only; never holds a credential)

The gateway drains ``events.jsonl`` onto ``completion_queue`` (``drain_watcher_events``). It keeps
its read offset in memory, so each line is delivered once. After a gateway restart the file is read
again, but only lines younger than ``BOOT_REPLAY_WINDOW_S`` are delivered: a restart loses at most
that window and never replays a whole day of old events.

【中文说明】
职责：watcher daemon 与 gateway 之间仅靠文件交换事件的“缓冲区”，不使用其它 IPC。
目录 ``<hermes home>/watchers/<kind>/`` 下有这些文件：
    route.json     唤醒谁——启动时由 watcher_tool 写入，只含会话标识，不含密钥
    desired.json   用户的期望状态：``running``（最近一次是 start）或 ``stopped``（最近一次是 stop）。
                   gateway 启动时据此恢复被重启杀掉的 daemon；它记录“意图”，status.json 记录“事实”
    status.json    daemon 的 pid、状态与心跳（原地覆盖）
    events.jsonl   需要主会话处理的事件，daemon 逐行追加，gateway 读取
    daemon.log     daemon 的 stderr（只记错误，不含凭据）
gateway 用 ``drain_watcher_events`` 把 events.jsonl 读入 completion_queue，读取偏移量保存在内存里，
因此每行只投递一次。gateway 重启后会重读文件，但只投递时间落在 ``BOOT_REPLAY_WINDOW_S`` 窗口内的行：
最多丢失该窗口内之前的事件，不会重放一整天的旧事件。
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

# hermes home 下的状态目录名 / 重启后允许补投的时间窗口（秒）/ events.jsonl 超过该大小即轮转。
WATCHER_HOME = "watchers"
BOOT_REPLAY_WINDOW_S = 600.0
MAX_EVENTS_BYTES = 1_000_000
# Field caps: a wake is one line of model text, not a transcript. ``raw`` is different: it is the
# listener's own line, sent word for word next to the small model's summary, because a summary can
# blur or drop what was actually said. A spoken line is far shorter than RAW_LIMIT, so nothing of
# it is lost; the cap only bounds a runaway transcript.
# 中文：各字段上限。intent / context / cue 是小模型的转述；raw 是用户说出口的原文，原样附上，
# 防止转述走样或漏掉细节。一句话远短于 RAW_LIMIT，所以原话不会丢，上限只是防止超长转写撑爆一行。
# B 站陪看事件含 <bilibili> 子节点时可达 MAX_EVENT_CHARS_BILIBILI（1600），这里放宽到 2000
# 以容纳完整 XML，避免被截断成非法 XML。
RAW_LIMIT = 2000
LIMITS = {"intent": 300, "context": 300, "cue": 120, "raw": RAW_LIMIT}
# QQ 上报附带的最近原文（recent 数组）：最多 RECENT_LIMIT 条、每条 RECENT_ITEM_LIMIT 字，
# 格式 ``HH:MM 昵称: 内容``；没有时事件里不出现该键，旧事件格式不变。
RECENT_LIMIT = 5
RECENT_ITEM_LIMIT = 300
# Heartbeat wake payload: id / at / note are optional and only present on heartbeat spool lines.
# 中文：heartbeat 唤醒事件的三个可选字段（id / at / note）上限；普通 watcher 事件没有这些键，
# 因此不影响原有事件格式与长度上限。
HEARTBEAT_LIMITS = {"id": 80, "at": 40, "note": 600}


def _kind_dir_name(kind: str) -> str:
    """A kind names its own directory under the hermes home: letters, digits and ``_`` only.

    中文：kind 会直接成为 hermes home 下的目录名，所以只允许小写字母、数字和下划线，防止路径穿越。
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", kind or ""):
        raise ValueError(f"Bad watcher kind {kind!r}")
    return kind


def state_dir(home: Any, kind: str) -> Path:
    """返回某个 kind 的状态目录 <home>/watchers/<kind>。"""
    return Path(home) / WATCHER_HOME / _kind_dir_name(kind)


def all_kind_dirs(home: Any) -> list[Path]:
    """所有已存在的 kind 状态目录（按名称排序）；根目录不存在或不可读时返回空列表。"""
    root = Path(home) / WATCHER_HOME
    try:
        return sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return []


def read_json(path: Path) -> dict[str, Any]:
    """读取一个 JSON 对象文件；文件不存在、内容损坏或不是对象时返回空 dict。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Replace *path* atomically; a reader never sees a half-written status.

    中文：先写同目录下的临时文件，再用 os.replace 原子覆盖，读方不会读到写了一半的内容；
    临时文件名带 pid，避免多个写者互相覆盖。失败时清理临时文件并重新抛出。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _proc_stat(pid: int) -> tuple[float, bool] | None:
    """``(start time, is a zombie)`` of *pid* as Linux ``/proc`` reports it, or None where that
    cannot be read.

    中文：从 Linux 的 /proc/<pid>/stat 读取（进程启动时间，是否为僵尸进程）。
    进程名可能含空格和括号，所以从最后一个右括号之后再切分字段。
    """
    try:
        with open(f"/proc/{int(pid)}/stat", "r", encoding="utf-8", errors="replace") as f:
            fields = f.read().rpartition(")")[2].split()
        return float(fields[19]), fields[0] == "Z"  # field 22 overall: starttime, after "(comm)"
    except (OSError, ValueError, IndexError):
        return None


def process_start(pid: int) -> float | None:
    """When *pid* started, as a number that differs for a later process reusing the same pid
    (Linux ``/proc`` start time); None where that cannot be read.

    中文：进程的启动时间。pid 被新进程复用时该值会不同，用来确认状态文件里的 pid
    现在是否还是原来那个进程。
    """
    stat = _proc_stat(pid)
    return None if stat is None else stat[0]


def process_alive(pid: Any, pid_start: Any = None) -> bool:
    """Whether the daemon recorded in a status file is the process now running under that pid:
    the pid exists as a live process, and started when the status says it did. A zombie (it
    exited; its parent has not reaped it yet) is not running.

    中文：状态文件里记录的 pid 现在是否仍是那个 daemon。/proc 可读时：僵尸进程视为未运行，
    已知 pid_start 时必须与实际启动时间一致；/proc 不可读（非 Linux）时退回 os.kill(pid, 0) 探测。
    """
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    stat = _proc_stat(pid)
    if stat is not None and stat[1]:
        return False
    if stat is None:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True
    try:
        return pid_start is None or float(pid_start) == stat[0]
    except (TypeError, ValueError):
        return False


def read_status(directory: Path) -> dict[str, Any]:
    return read_json(directory / "status.json")


def write_status(directory: Path, **fields: Any) -> dict[str, Any]:
    """读出现有状态、合并新字段后原子写回，返回合并后的状态。"""
    status = read_status(directory)
    status.update(fields)
    write_json(directory / "status.json", status)
    return status


def read_route(directory: Path) -> dict[str, Any]:
    return read_json(directory / "route.json")


def write_route(directory: Path, route: dict[str, Any]) -> None:
    write_json(directory / "route.json", route)


# 期望状态的两种取值：running（用户要求运行）/ stopped（用户要求停止）。
DESIRED_RUNNING = "running"
DESIRED_STOPPED = "stopped"


def read_desired(directory: Path) -> str:
    """``"running"`` / ``"stopped"`` / ``""`` (no desired.json yet, or an unreadable one).

    中文：读某个 kind 的期望状态。文件不存在（这个版本之前启动的 watcher）或损坏时返回空串，
    调用方据此区分“用户没表达过”与“用户要求停止”。
    """
    return str(read_json(directory / "desired.json").get("desired") or "")


def write_desired(directory: Path, state: str, kind: str) -> None:
    """Record what the user asked for; ``at`` is when they asked.

    中文：记录用户的期望状态（running / stopped）及写入时刻。与 status.json 分开存放：
    daemon 只写 status，永远不碰这个文件，所以 daemon 崩溃退出不会抹掉“用户要它运行”这件事。
    """
    write_json(directory / "desired.json", {"kind": kind, "desired": state, "at": time.time()})


def new_event_id() -> str:
    return "w-" + uuid.uuid4().hex[:20]


def _clean_recent(value: Any) -> list[str]:
    """把上报里的 ``recent`` 数组清洗成最多 ``RECENT_LIMIT`` 条、每条限长的字符串列表。

    中文：不是列表时返回空列表；空串跳过；只保留最后 RECENT_LIMIT 条（越新越靠后），
    这样主会话拿到的总是最近的原文。
    """
    if not isinstance(value, list):
        return []
    items = [str(item).strip()[:RECENT_ITEM_LIMIT] for item in value if str(item or "").strip()]
    return items[-RECENT_LIMIT:]


def append_event(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Append one brain-layer event, capped per field, as its own line.

    中文：把一条需要主会话处理的事件（各字段按 LIMITS 截断）追加为独立的一行。
    文件超过 MAX_EVENTS_BYTES 时先轮转为 events.jsonl.1，只保留一份旧文件。
    """
    event = {"event_id": new_event_id(), "ts": time.time()}
    event.update({key: str(record.get(key) or "")[:limit] for key, limit in LIMITS.items()})
    # 中文：QQ 上报附带的最近原文数组（最多 5 条、每条限长）；为空时不写这个键。
    recent = _clean_recent(record.get("recent"))
    if recent:
        event["recent"] = recent
    # 中文：heartbeat 事件带 id/at/note 时原样（截断后）保留；普通 watcher 事件没有这些键，格式不变。
    for key, limit in HEARTBEAT_LIMITS.items():
        if record.get(key) is not None:
            event[key] = str(record.get(key) or "")[:limit]
    path = directory / "events.jsonl"
    try:
        if path.stat().st_size > MAX_EVENTS_BYTES:
            os.replace(path, path.with_name("events.jsonl.1"))
    except OSError:
        pass
    line = json.dumps(event, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
    return event


def read_events(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """The complete JSON lines from *offset* on, and the offset after them.

    A line without its newline is a write in progress: it is left for the next read.

    中文：从 offset 起读取完整的 JSON 行，返回（记录列表，新的偏移量）。
    没有换行符的行说明 daemon 还在写，留到下次读取；无法解析或缺少 event_id 的行
    跳过，但偏移量照常推进。
    
    """
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return [], offset
    records: list[dict[str, Any]] = []
    end = offset
    for raw in data.splitlines(keepends=True):
        if not raw.endswith(b"\n"):
            break
        try:
            record = json.loads(raw)
        except ValueError:
            record = None
        end += len(raw)
        if isinstance(record, dict) and record.get("event_id"):
            records.append(record)
    return records, end


def build_event(record: dict[str, Any], route: dict[str, Any], kind: str) -> dict[str, Any]:
    """A ``watcher_event`` shaped like a process watch event: the gateway's existing routing,
    profile scope, delivery identity and retry path all read these same fields.

    中文：把一条记录和路由信息组装成 watcher_event。字段结构与 ProcessRegistry._watch_event_base
    写出的一致，这样 gateway 现有的路由、profile 作用域、投递身份和重试逻辑可以直接复用。
    其中 raw 是用户说出口的原文（没有原话的事件为空串），与 intent / context 的转述一并送达。
    """
    parent_session_id = str(route.get("parent_session_id") or "")
    event = {
        "type": "watcher_event",
        "event_id": record["event_id"],
        "kind": kind,
        "intent": str(record.get("intent") or "")[:LIMITS["intent"]],
        "context": str(record.get("context") or "")[:LIMITS["context"]],
        "cue": str(record.get("cue") or "")[:LIMITS["cue"]],
        "raw": str(record.get("raw") or "")[:LIMITS["raw"]],  # what the listener said, word for word
        "completed_at": float(record.get("ts") or 0.0),
        # Identity and routing, as ``ProcessRegistry._watch_event_base`` writes them.
        "session_id": f"watcher-{kind}",
        "session_key": str(route.get("session_key") or ""),
        "parent_session_id": parent_session_id,
        "origin_session_id": parent_session_id,
        "started_at": route.get("started_at") or 0.0,
        "task_id": "",
        "owner_task_id": "",
        "command": f"watcher {kind}",
        "platform": str(route.get("platform") or ""),
        "chat_id": str(route.get("chat_id") or ""),
        "chat_type": str(route.get("chat_type") or ""),
        "user_id": str(route.get("user_id") or ""),
        "user_name": str(route.get("user_name") or ""),
        "thread_id": str(route.get("thread_id") or ""),
        "message_id": "",
    }
    # 中文：QQ 上报附带的最近原文数组（最多 5 条、每条限长）透传到 watcher_event；为空时不写这个键。
    recent = _clean_recent(record.get("recent"))
    if recent:
        event["recent"] = recent
    # 中文：heartbeat 唤醒事件把 id/at/note 透传到 gateway 事件里，渲染层据此输出 [HEARTBEAT] {...}。
    for key, limit in HEARTBEAT_LIMITS.items():
        if key in record:
            event[key] = str(record.get(key) or "")[:limit]
    return event


def drain_watcher_events(home: Any, offsets: dict[str, int], put: Callable[[dict[str, Any]], None],
                        *, boot_ts: float, now: float | None = None) -> int:
    """Move the events the daemons wrote since the last call onto the queue. Returns how many.

    ``offsets`` is the caller's memory, keyed by kind directory. On the first pass for a directory
    (a gateway that just started under a daemon that kept running) the whole file is read once and
    only the lines inside the boot window are delivered; the older ones are dropped, never
    replayed as if they had just happened. ``put`` is ``completion_queue.put``.

    中文：把各个 daemon 自上次调用以来新写入的事件移到队列，返回移动的条数。
    offsets 以 kind 目录为键；某个目录的 events.jsonl 不存在时（daemon 还没有上报过）
    会清掉该目录的偏移量。
    """
    now = time.time() if now is None else now
    moved = 0
    for directory in all_kind_dirs(home):
        path = directory / "events.jsonl"
        try:
            path.stat()  # absent until the daemon's first report
        except OSError:
            offsets.pop(str(directory), None)
            continue
        offset = offsets.setdefault(str(directory), 0)
        records, offset = read_events(path, offset)
        if not records:
            continue
        # Lines this gateway never saw and that are too old to act on are dropped, not replayed.
        fresh = [r for r in records if float(r.get("ts") or 0.0) >= boot_ts - BOOT_REPLAY_WINDOW_S
                 and float(r.get("ts") or 0.0) <= now + 60.0]
        route = read_route(directory)
        for record in fresh:
            put(build_event(record, route, directory.name))
            moved += 1
        offsets[str(directory)] = offset
    return moved
