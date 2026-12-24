"""Where a watcher daemon and the gateway exchange events, with no IPC beyond files.

``<hermes home>/watchers/<kind>/`` holds:

    route.json     who to wake (written by ``watcher_tool`` at start; session ids only, no secrets)
    status.json    the daemon's pid, state and heartbeat (rewritten in place)
    events.jsonl   one brain-layer event per line, appended by the daemon, read by the gateway
    daemon.log     the daemon's stderr (errors only; never holds a credential)

The gateway drains ``events.jsonl`` onto ``completion_queue`` (``drain_watcher_events``). It keeps
its read offset in memory, so each line is delivered once. After a gateway restart the file is read
again, but only lines younger than ``BOOT_REPLAY_WINDOW_S`` are delivered: a restart loses at most
that window and never replays a whole day of old events.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Callable

WATCHER_HOME = "watchers"
BOOT_REPLAY_WINDOW_S = 600.0
MAX_EVENTS_BYTES = 1_000_000
# Field caps: a wake is one line of model text, not a transcript.
LIMITS = {"intent": 300, "context": 300, "cue": 120}


def _kind_dir_name(kind: str) -> str:
    """A kind names its own directory under the hermes home: letters, digits and ``_`` only."""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", kind or ""):
        raise ValueError(f"Bad watcher kind {kind!r}")
    return kind


def state_dir(home: Any, kind: str) -> Path:
    return Path(home) / WATCHER_HOME / _kind_dir_name(kind)


def all_kind_dirs(home: Any) -> list[Path]:
    root = Path(home) / WATCHER_HOME
    try:
        return sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return []


def read_json(path: Path) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            value = json.load(f)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Replace *path* atomically; a reader never sees a half-written status."""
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
    cannot be read."""
    try:
        with open(f"/proc/{int(pid)}/stat", "r", encoding="utf-8", errors="replace") as f:
            fields = f.read().rpartition(")")[2].split()
        return float(fields[19]), fields[0] == "Z"  # field 22 overall: starttime, after "(comm)"
    except (OSError, ValueError, IndexError):
        return None


def process_start(pid: int) -> float | None:
    """When *pid* started, as a number that differs for a later process reusing the same pid
    (Linux ``/proc`` start time); None where that cannot be read."""
    stat = _proc_stat(pid)
    return None if stat is None else stat[0]


def process_alive(pid: Any, pid_start: Any = None) -> bool:
    """Whether the daemon recorded in a status file is the process now running under that pid:
    the pid exists as a live process, and started when the status says it did. A zombie (it
    exited; its parent has not reaped it yet) is not running."""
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
    status = read_status(directory)
    status.update(fields)
    write_json(directory / "status.json", status)
    return status


def read_route(directory: Path) -> dict[str, Any]:
    return read_json(directory / "route.json")


def write_route(directory: Path, route: dict[str, Any]) -> None:
    write_json(directory / "route.json", route)


def new_event_id() -> str:
    return "w-" + uuid.uuid4().hex[:20]


def append_event(directory: Path, record: dict[str, Any]) -> dict[str, Any]:
    """Append one brain-layer event, capped per field, as its own line."""
    event = {"event_id": new_event_id(), "ts": time.time()}
    event.update({key: str(record.get(key) or "")[:limit] for key, limit in LIMITS.items()})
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
    profile scope, delivery identity and retry path all read these same fields."""
    parent_session_id = str(route.get("parent_session_id") or "")
    return {
        "type": "watcher_event",
        "event_id": record["event_id"],
        "kind": kind,
        "intent": str(record.get("intent") or "")[:LIMITS["intent"]],
        "context": str(record.get("context") or "")[:LIMITS["context"]],
        "cue": str(record.get("cue") or "")[:LIMITS["cue"]],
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


def drain_watcher_events(home: Any, offsets: dict[str, int], put: Callable[[dict[str, Any]], None],
                        *, boot_ts: float, now: float | None = None) -> int:
    """Move the events the daemons wrote since the last call onto the queue. Returns how many.

    ``offsets`` is the caller's memory, keyed by kind directory. On the first pass for a directory
    (a gateway that just started under a daemon that kept running) the whole file is read once and
    only the lines inside the boot window are delivered; the older ones are dropped, never
    replayed as if they had just happened. ``put`` is ``completion_queue.put``.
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
