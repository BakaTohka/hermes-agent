"""The watcher daemon: one resident host process that never runs a conversation loop.

Started detached by ``watcher_tool`` (``python -m tools.watchers.daemon <kind> --home <dir>``),
it loops::

    event  = await adapter.next_event()        # blocks; zero tokens while it waits
    choice = reflex.decide(event, recent)       # at most one stateless small-model call
    reflex  -> await adapter.present(reply)     # answered on the channel, the main session stays asleep
    escalate-> spool.append_event(...)          # one line; the gateway wakes the main session with it

It has no turn budget to run out of and no subagent stall monitor to trip: nothing here calls a
model unless an event arrives, and a failing event is counted and skipped, never fatal. ``stop``
is a SIGTERM from ``watcher_tool``; the daemon then writes ``state: stopped`` and exits.

【中文说明】
职责：watcher 的常驻宿主机进程（daemon），本身不跑任何对话循环。由 ``watcher_tool`` 以脱离方式启动
（``python tools/watchers/daemon.py <kind> --home <dir>``），主循环只做三件事：
取事件（阻塞等待，零 token）-> 交给 ``reflex.decide`` 路由（至多一次无状态小模型调用）->
反射层应答直接在频道呈现，或把需要主会话记忆的事件写一行到 ``spool``，由 gateway 唤醒主会话；
每条上报都附上用户说出口的原文（``raw``）。本地应答过的回合只留在频道上，不攒摘要、不周期补报。
例外：tohka 频道的用户语音/说话事件（``source == "user"``）跳过 ``reflex.decide``，直接把原文写
spool 唤醒主会话（省掉小模型延迟与超时）；摸头/戳一戳等 ``source == "pet"`` 互动仍走反射层。
近期对话历史按会话隔离（``qq_group:<群号>`` / ``qq_private:<QQ号>`` / ``tohka``），每个会话各留最近几条。
QQ 群会话改用独立的多轮 ``messages`` 列表（``self._messages``，最近 ``GROUP_MESSAGES_LIMIT`` 条消息以内）：
每条群消息是一条精简 JSON 的 ``user`` 消息，十香自己发出的话是 ``{"type":"self_sent",...}`` 的 ``user`` 消息
（只入历史、不触发模型调用），小模型返回的原始 JSON 判定作为紧随其后的 ``assistant`` 消息续接；超过上限时
一次裁掉最早的若干完整轮次，保持前缀尽量稳定以便 prompt cache 命中。某个 ``qq_group:<群号>`` 首次收到群消息
且它的 ``messages`` 还是空的时候，懒加载一次只读的 ``get_group_msg_history``（最近 ``GROUP_HISTORY_COUNT`` 条，
默认 12）作为初始上下文：每条按精简 OneBot JSON（带固定 ``"time":"HH:MM"``）写成 ``user`` 消息，排除当前
这条新消息防重；每群只尝试一次（失败静默跳过），绝不阻塞启动或影响当前消息。QQ 私信与 tohka 频道仍用旧的近期对话
记录格式（``self._history``），行为不变；不同群和私信之间不会串台。
QQ 群消息按群攒批防抖（``self._pending``，每个 ``qq_group:<群号>`` 一个队列）：新消息先进该群队列并重置
该群的最后消息时间（等一段静默期、没人再接新消息时才统一冲刷，不半截抢话）；静默超过
``HERMES_QQ_BATCH_WAIT_S`` 秒（默认 20，由主循环定时唤醒冲刷）或攒满 ``HERMES_QQ_BATCH_SIZE`` 条
（默认 10，防止一直刷屏永远等不到静默）时，把整批打包成一条消息（单条按 group_msg JSON，多条按
``{"type":"group_batch","group_id":...,"messages":[...]}``）交给小模型，整批只花一次调用；当前批里
包含 @ 十香（``mentions_bot``）时不再 0 秒立刻冲刷，而是改用短静默等待（``HERMES_QQ_MENTION_WAIT_S``，
默认 5 秒），等对方把连发的下一两句说完再一起处理。QQ 私聊和 tohka 频道不攒批，保持实时响应。
只进队还没冲刷的群消息，``handle`` 返回 ``"pending"``。
每条群消息（十香自己的发言除外）另追加一行到 ``<HERMES_HOME>/watchers/qq/group_logs/<群号>-YYYY-MM-DD.log``
（``HH:MM <昵称>：<正文>``，Asia/Shanghai 日期），供每日总结脚本读取；写失败静默跳过，绝不阻塞主循环。
stderr 上的 daemon.log 只记录每个事件的来源、结果与耗时，不记事件原文。
设计边界：没有回合预算，也没有子代理停滞监控——没有事件就不调模型；单个事件处理失败只计数并跳过，
不会让 daemon 退出。``stop`` 即来自 ``watcher_tool`` 的 SIGTERM，daemon 随后写出 ``state: stopped`` 并退出。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

# 历史按会话隔离时最多保留的会话数（私聊对象可能很多，常驻进程不能无限增长）/ 心跳间隔（秒）/
# 取事件失败后的退避（秒）/ 频道 token 所在的环境变量名（token 不走命令行参数）。
HISTORY_SESSIONS = 64
HEARTBEAT_S = 15.0
FAILURE_SLEEP_S = 1.0
_TOKEN_ENV = "TOHKA_MCP_TOKEN"

# QQ 群会话的 messages 上限与裁剪水位：超过 LIMIT 条消息时一次性裁掉最早的若干完整轮次，降到 KEEP 条以下。
# 批量裁剪（而不是每来一条裁一条）让剩余消息的前缀在多次调用间保持稳定，prompt cache 才能持续命中。
# 40 条 ≈ 20 轮 user/assistant（每轮一个群消息批次 + 一条判定），比旧上限 20 条多留一倍上下文。
GROUP_MESSAGES_LIMIT = 40
GROUP_MESSAGES_KEEP = 28

# 群会话首次收到消息时懒加载的最近历史条数（10–15 条区间，默认 12）；只读调用失败静默跳过。
GROUP_HISTORY_COUNT = 12
# 懒加载整体最多等这么久（秒）：历史接口再慢也不能拖住第一条群消息，超时就当没有历史。
GROUP_HISTORY_TIMEOUT_S = 8.0
# 上报 JSON 里附带的最近原文条数：从该会话内存历史取最近 5 条，格式 ``HH:MM 昵称: 内容``（含图片描述），
# 让主会话直接看到前文，不必靠小模型转述。
RECENT_REPORT_LIMIT = 5

# QQ 群攒批防抖：每个群一个 pending 队列，攒满 QQ_BATCH_SIZE 条（硬上限）或静默超过等待时间时
# 冲刷成一条消息交给小模型。普通群聊等 QQ_BATCH_WAIT_S 秒；批里含 @ 十香 时改用短静默等待
# QQ_MENTION_WAIT_S 秒（等对方把连发的下一两句说完再一起处理）。三个值都可用环境变量覆盖。
QQ_BATCH_SIZE = 10
QQ_BATCH_WAIT_S = 20.0
QQ_MENTION_WAIT_S = 5.0
QQ_BATCH_SIZE_ENV = "HERMES_QQ_BATCH_SIZE"
QQ_BATCH_WAIT_ENV = "HERMES_QQ_BATCH_WAIT_S"
QQ_MENTION_WAIT_ENV = "HERMES_QQ_MENTION_WAIT_S"


def qq_batch_size() -> int:
    """每次冲刷前攒够多少条群消息（``HERMES_QQ_BATCH_SIZE``，默认 10）。

    中文：每次调用都重新读环境变量；没配、不是整数或不是正数时用默认值 10，绝不因为配错就禁用攒批。
    """
    raw = os.environ.get(QQ_BATCH_SIZE_ENV, "").strip()
    try:
        value = int(raw)
    except ValueError:
        return QQ_BATCH_SIZE
    return value if value > 0 else QQ_BATCH_SIZE


def qq_batch_wait_s() -> float:
    """最后一条新消息之后静默多久就冲刷该群队列（``HERMES_QQ_BATCH_WAIT_S``，默认 20 秒）。

    中文：每次调用都重新读环境变量；没配、不是数字或为负数时用默认值 20.0；允许 0（到期立刻冲刷）。
    """
    raw = os.environ.get(QQ_BATCH_WAIT_ENV, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return QQ_BATCH_WAIT_S
    return value if value >= 0 else QQ_BATCH_WAIT_S


def qq_mention_wait_s() -> float:
    """当前批含 @ 十香 时的短静默等待（``HERMES_QQ_MENTION_WAIT_S``，默认 5 秒）。

    中文：@ 十香 不再 0 秒立刻冲刷，而是等对方把连发的下一两句打完再一起处理；每次调用都重新读
    环境变量，没配、不是数字或为负数时用默认值 5.0，允许 0（到期立刻冲刷）。
    """
    raw = os.environ.get(QQ_MENTION_WAIT_ENV, "").strip()
    try:
        value = float(raw)
    except ValueError:
        return QQ_MENTION_WAIT_S
    return value if value >= 0 else QQ_MENTION_WAIT_S

# QQ 群聊日志目录：<HERMES_HOME>/watchers/qq/group_logs/<群号>-YYYY-MM-DD.log，每行 ``HH:MM <昵称>：<正文>``。
# daemon 收到群消息时顺手追加一行，供每日总结脚本（<HERMES_HOME>/scripts/qq_group_daily_summary.py）读取；
# HERMES_HOME 未设置时与 qq.py 的 LAST_SENT_PATH 一致，退回 /root/.hermes。
QQ_GROUP_LOG_DIR = Path(os.environ.get("HERMES_HOME") or "/root/.hermes") / "watchers" / "qq" / "group_logs"
# 日志里单条正文的长度上限：只用于每日总结，长文 / 转发截断即可。
GROUP_LOG_TEXT_LIMIT = 500
# 日志文件名与时间戳用的时区：中国不实行夏令时，固定 UTC+8 即 Asia/Shanghai，不依赖系统的 tzdata。
SHANGHAI_TZ = timezone(timedelta(hours=8))


def group_log_path(group_id: Any, now: float | None = None, directory: Path | None = None) -> Path | None:
    """``<directory>/<群号>-<YYYY-MM-DD>.log`` for the Shanghai day of ``now``; ``None`` without a group id.

    中文：某群在某一天（Asia/Shanghai 日期，``now`` 为收到消息的 epoch 秒，缺省取当前时间）的群聊日志
    路径。群号只保留数字，防止把别的字符带进文件名；没有群号时返回 None，调用方跳过。
    """
    digits = re.sub(r"\D", "", str(group_id or ""))
    if not digits:
        return None
    moment = datetime.fromtimestamp(time.time() if now is None else now, SHANGHAI_TZ)
    base = QQ_GROUP_LOG_DIR if directory is None else Path(directory)
    return base / f"{digits}-{moment:%Y-%m-%d}.log"


def append_group_log(group_id: Any, text: Any, *, sender: Any = "", now: float | None = None,
                     directory: Path | None = None) -> bool:
    """Append ``HH:MM <昵称>：<正文>`` to the group's log for the Shanghai day of ``now``; ``True`` when written.

    中文：把一条 QQ 群消息追加成一行群聊日志（供每日总结脚本读取），成功返回 True。要点：
    - 正文折叠成单行并截断到 GROUP_LOG_TEXT_LIMIT（换行会破坏“一行一条”的格式），空正文不写；
    - 昵称同样折叠、限长；时间戳取收到消息的时刻，按 Asia/Shanghai 日期分文件，目录不存在就创建；
    - 任何异常（没有群号、磁盘不可写等）都在这里吞掉并返回 False——日志只是附属品，绝不影响主循环。
    """
    try:
        path = group_log_path(group_id, now, directory)
        if path is None:
            return False
        body = " ".join(str(text or "").split())
        if not body:
            return False
        body = body[:GROUP_LOG_TEXT_LIMIT] + ("…" if len(body) > GROUP_LOG_TEXT_LIMIT else "")
        name = " ".join(str(sender or "").split())[:40]
        moment = datetime.fromtimestamp(time.time() if now is None else now, SHANGHAI_TZ)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{moment:%H:%M} {name}：{body}\n")
        return True
    except Exception:
        return False

# 以文件方式运行时（daemon 从仓库根目录启动）__package__ 为空，需要手动把仓库根目录加入导入路径。
if __package__ in (None, ""):  # run as a file by a daemon launched from the checkout root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_adapter(kind: str, server_url: str = "") -> Any:
    """The kind's adapter with what the tool may pass on the command line (no credential:
    the channel token, when there is one, is read from the environment).

    中文：按 kind 构造适配器。命令行只传 server_url 这类非凭据参数，token 统一从环境变量读取。
    """
    from tools.watchers import load_adapter
    return load_adapter(kind)(server_url=server_url, token=os.environ.get(_TOKEN_ENV, ""))


def _log(message: str) -> None:
    """One line to stderr, which ``watcher_tool`` appends to daemon.log.

    中文：向 stderr（即 daemon.log）写一行日志。调用方只传来源、结果、耗时这类元数据，
    绝不传事件文本或台词——用户说的话里可能有任何内容，日志不保留原文。
    """
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime())} {message}", file=sys.stderr, flush=True)


class WatcherDaemon:
    """一个 watcher 的常驻循环：持有适配器，按事件调用路由判定并分发结果，同时维护心跳与状态文件。"""

    def __init__(self, *, kind: str, directory: Path, adapter: Any,
                 decide: Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]] | None = None,
                 heartbeat_s: float = HEARTBEAT_S, sleep: Callable[[float], Any] = asyncio.sleep,
                 clock: Callable[[], float] = time.time, mono: Callable[[], float] = time.monotonic) -> None:
        # reflex / spool / qq / watch 延迟导入，避免模块加载期的循环依赖；decide、sleep、clock、mono 均可注入，便于测试替换。
        from tools.watchers import qq, reflex, spool, watch
        self._spool = spool
        self._reflex = reflex
        self._qq = qq
        self._watch_module = watch
        self.kind = kind
        self.directory = Path(directory)
        self.adapter = adapter
        self._decide_fn = decide if decide is not None else reflex.decide
        self._heartbeat_s = heartbeat_s
        self._sleep = sleep
        self._clock = clock
        self._mono = mono
        self._stopping = asyncio.Event()
        # 近期对话历史，按会话键隔离：{"tohka": [...], "qq_private:7": [...]}（QQ 群改用下面的 _messages）。
        self._history: dict[str, list[dict[str, Any]]] = {}
        # QQ 群会话的多轮 messages（role/content），按 qq_group:<群号> 隔离，保持 system 之后的 user/assistant 续接。
        self._messages: dict[str, list[dict[str, str]]] = {}
        # 已经尝试过懒加载群历史的会话键（qq_group:<群号>）：每群只拉一次，失败也不反复重试。
        self._group_history_loaded: set[str] = set()
        # QQ 群攒批防抖：每个 qq_group:<群号> 一个待判定消息队列（self._pending），以及该队列最后一条新消息
        # 到达时的单调时钟（self._pending_at，用来算静默时长、决定主循环下次唤醒的时刻）。
        # self._pending_mention 记录当前批里含 @ 十香 的群：它们的静默等待改用较短的 mention 等待。
        self._pending: dict[str, list[dict[str, Any]]] = {}
        self._pending_at: dict[str, float] = {}
        self._pending_mention: set[str] = set()
        # last_sent.json 同步状态：每个会话键已同步到的发送时间戳，以及不再回放的时间下限。
        self._self_synced: dict[str, float] = {}
        self._self_sync_floor = clock() - qq.SELF_ACTIVE_WINDOW_S
        self.counters = {"reflex": 0, "escalate": 0, "failed": 0, "ignored": 0}
        self.last_event_at: float | None = None
        self.last_error: str | None = None
        self.handled: list[dict[str, Any]] = []  # what ``handle`` did, for tests and diagnostics

    def request_stop(self) -> None:
        """请求停止（SIGTERM / SIGINT 处理器调用）；主循环在下一次等待时立即察觉。"""
        self._stopping.set()

    def _session_key(self, event: dict[str, Any]) -> str:
        """The conversation this event belongs to: ``qq_group:<id>`` / ``qq_private:<id>`` / ``tohka``.

        中文：事件所属的会话键。QQ 群聊按群号、私信按对方 QQ 号各自成一条会话，其余（本地语音、
        宠物、闲置等）都归到 ``tohka``。缺群号 / QQ 号时退回 ``tohka``，不猜会话。
        """
        meta = event.get("meta") if isinstance(event.get("meta"), dict) else {}
        channel = meta.get("channel")
        if channel == self._reflex.QQ_CHANNEL and meta.get("group_id"):
            return f"qq_group:{meta['group_id']}"
        if channel == self._reflex.QQ_PRIVATE_CHANNEL and meta.get("user_id"):
            return f"qq_private:{meta['user_id']}"
        return "tohka"

    def _history_line(self, event: dict[str, Any]) -> str:
        """The text kept in the history: ``[<昵称>(<QQ号>)] <text>`` for QQ (Koishi himself as
        ``[Koishi(<昵称>,<QQ号>)]``), ``[十香] <text>`` for what Tohka herself sent, the plain text
        otherwise.

        中文：记进历史的文本。QQ 群聊 / 私信的每条记录前加发送者昵称和 QQ 号，小模型才能分清谁在说话；
        Koishi 本人明确标成 Koishi（昵称 + QQ 号），十香自己发的话标成 [十香]；其它频道没有多人对话，保持原文。
        """
        text = str(event.get("text") or "")
        raw_meta = event.get("meta")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        if event.get("source") == self._qq.SELF_SOURCE:
            return f"[{self._qq.SELF_NAME}] {text}" if text else ""
        if meta.get("channel") in (self._reflex.QQ_CHANNEL, self._reflex.QQ_PRIVATE_CHANNEL):
            speaker = self._reflex.qq_speaker(meta, "")
            if speaker:
                return f"[{speaker}] {text}"
        return text

    def _history_push(self, key: str, entry: dict[str, Any]) -> None:
        """向某个会话的历史追加一条，只保留该会话最近 reflex.RECENT_LINES 条；会话数超过上限时
        丢掉最久没用到的那个（把刚用到的会话移到末尾，保持 LRU 顺序）。"""
        lines = self._history.pop(key, None)
        if lines is None:
            if len(self._history) >= HISTORY_SESSIONS:
                self._history.pop(next(iter(self._history)), None)
            lines = []
        self._history[key] = lines  # re-insert: most recently used goes last
        lines.append(entry)
        del lines[:-self._reflex.RECENT_LINES]

    def _history_push_self(self, key: str, text: Any, timestamp: Any = None) -> None:
        """把十香自己发的一句话记进该会话的历史（``[十香] <正文>``），绝不触发 decide。

        中文：回显和 last_sent 同步可能各报一次同一句话，所以末尾那条已经是一模一样的 [十香] 记录时
        跳过；空文本也跳过。只写 history，不计数、不写 spool。timestamp 用来给该条记录写上
        固定的 HH:MM（私聊上报附带的 recent 需要它；没有时间戳时 time 留空）。
        """
        text = " ".join(str(text or "").split())[:200]
        if not text:
            return
        lines = self._history.get(key) or []
        if lines and lines[-1].get("source") == self._qq.SELF_SOURCE \
                and lines[-1].get("text") == f"[{self._qq.SELF_NAME}] {text}":
            return
        when = self._reflex.message_time({"timestamp": timestamp}) if timestamp is not None else ""
        self._history_push(key, {"source": self._qq.SELF_SOURCE,
                                 "text": f"[{self._qq.SELF_NAME}] {text}", "zh": "", "time": when})

    def _is_group_key(self, key: str) -> bool:
        """该会话键是不是 QQ 群会话（``qq_group:<群号>``）。"""
        return key.startswith(f"{self._reflex.QQ_CHANNEL}:")

    def _trim_group_messages(self, messages: list[dict[str, str]]) -> None:
        """超过上限时一次性裁掉最早的若干完整轮次，降到 GROUP_MESSAGES_KEEP 以下。

        中文：每次从队首删到下一个 user 消息（一轮的起点）之前，保证裁剪后仍以 user 开头；
        批量裁剪让剩余消息的前缀在多次调用间保持稳定，prompt cache 不必每轮整段重算。
        """
        while len(messages) > GROUP_MESSAGES_KEEP:
            cut = 1
            while cut < len(messages) and messages[cut].get("role") != "user":
                cut += 1
            if cut >= len(messages):
                messages.clear()
                break
            del messages[:cut]

    def _messages_append(self, key: str, role: str, content: str) -> None:
        """向 QQ 群会话的 messages 列表追加一条 user/assistant 消息，并按上限裁剪最早的轮次。

        中文：会话数超过 HISTORY_SESSIONS 时丢掉最久没用到的那个（LRU 顺序，把刚用到的移到末尾）。
        """
        messages = self._messages.pop(key, None)
        if messages is None:
            if len(self._messages) >= HISTORY_SESSIONS:
                self._messages.pop(next(iter(self._messages)), None)
            messages = []
        self._messages[key] = messages
        messages.append({"role": role, "content": content})
        if len(messages) > GROUP_MESSAGES_LIMIT:
            self._trim_group_messages(messages)

    def _append_group_self(self, key: str, text: Any, timestamp: Any = None) -> None:
        """把十香自己在群里说的一句话以 ``{"type":"self_sent",...}`` 的 user JSON 追加进该群 messages。

        中文：回显和 last_sent 同步可能各报一次同一句话（两者时间戳可能略有差异），末尾已经是一条
        同文本的 self_sent 时跳过（按解析后的 type/text 比较，不因 time 字段不同而重复）；空文本跳过。
        timestamp 用来生成固定的 time=HH:MM；只写 messages，不触发 decide、不计数、不写 spool。
        """
        text = " ".join(str(text or "").split())[:200]
        if not text:
            return
        group_id = key.split(":", 1)[1] if ":" in key else ""
        content = self._reflex.self_sent_json(group_id, text, sender=self._qq.SELF_NAME, timestamp=timestamp)
        messages = self._messages.get(key) or []
        if messages and messages[-1].get("role") == "user":
            try:
                last = json.loads(messages[-1].get("content") or "")
            except (TypeError, ValueError):
                last = None
            if isinstance(last, dict) and last.get("type") == "self_sent" and last.get("text") == text:
                return
        self._messages_append(key, "user", content)

    def _append_self_message(self, session: str, text: Any, timestamp: Any = None) -> None:
        """按会话类型记录十香自己的发言：群聊进多轮 messages，私聊/其它频道保持旧的 [十香] 历史。"""
        if self._is_group_key(session):
            self._append_group_self(session, text, timestamp=timestamp)
        else:
            self._history_push_self(session, text, timestamp=timestamp)

    def _is_qq_key(self, key: str) -> bool:
        """该会话键是不是 QQ 会话（群聊 ``qq_group:<群号>`` 或私聊 ``qq_private:<QQ号>``）。"""
        return key.startswith(f"{self._reflex.QQ_CHANNEL}:") or key.startswith(f"{self._reflex.QQ_PRIVATE_CHANNEL}:")

    @staticmethod
    def _recent_line(time_text: Any, sender: Any, text: Any) -> str:
        """把一条原始消息拼成 ``HH:MM 昵称: 内容``；空正文返回空串，缺时间/昵称时省略相应部分。

        中文：正文折叠空白成一行；时间取消息固定的 HH:MM（缺失时不写前缀）；昵称缺失时只写正文。
        """
        body = " ".join(str(text or "").split())
        if not body:
            return ""
        when = " ".join(str(time_text or "").split())
        who = " ".join(str(sender or "").split())
        if who:
            return f"{when} {who}: {body}" if when else f"{who}: {body}"
        return f"{when}: {body}" if when else body

    def _recent_lines(self, key: str, *, current: dict[str, Any] | None = None,
                      limit: int = RECENT_REPORT_LIMIT) -> list[str]:
        """该会话内存历史里最近 ``limit`` 条原始消息，格式 ``HH:MM 昵称: 内容``（含图片描述）。

        中文：供上报 JSON 的 ``recent`` 数组字段，主会话不必靠小模型转述猜前文。
        - 群聊：解析 ``self._messages[key]`` 里 role=user 的 JSON（group_msg / group_batch / self_sent，
          跳过 assistant 判定），按入栈顺序展开成原始消息行；当前这批消息在冲刷前已入栈，所以自然包含在内。
        - 私聊：解析旧的 ``self._history[key]`` 条目（``[昵称(QQ号)] 正文`` + 写入时记下的 time）；
          ``current`` 是尚未写进历史的当前事件（私聊在判定后才入历史），会补在最后。
        - 空正文跳过，只保留最后 ``limit`` 条；没有历史时返回空列表。
        """
        lines: list[str] = []
        if self._is_group_key(key):
            for message in self._messages.get(key, []):
                if message.get("role") != "user":
                    continue
                try:
                    payload = json.loads(message.get("content") or "")
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict):
                    continue
                kind = payload.get("type")
                if kind == "group_batch":
                    items = payload.get("messages") if isinstance(payload.get("messages"), list) else []
                elif kind in ("group_msg", "self_sent"):
                    items = [payload]
                else:
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    line = self._recent_line(item.get("time"), item.get("sender"), item.get("text"))
                    if line:
                        lines.append(line)
        else:
            for record in self._history.get(key, []):
                if not isinstance(record, dict):
                    continue
                raw = " ".join(str(record.get("text") or "").split())
                if not raw:
                    continue
                match = re.match(r"^\[([^\]]+)\]\s*(.*)$", raw)
                sender, body = (match.group(1), match.group(2)) if match else ("", raw)
                line = self._recent_line(record.get("time"), sender, body)
                if line:
                    lines.append(line)
            if current is not None:
                raw = " ".join(str(self._history_line(current) or "").split())
                if raw:
                    match = re.match(r"^\[([^\]]+)\]\s*(.*)$", raw)
                    sender, body = (match.group(1), match.group(2)) if match else ("", raw)
                    raw_meta = current.get("meta")
                    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
                    line = self._recent_line(self._reflex.message_time(meta), sender, body)
                    if line:
                        lines.append(line)
        return lines[-limit:]

    def _append_group_assistant(self, key: str, choice: dict[str, Any]) -> None:
        """把这一轮小模型的原始 JSON 判定作为 assistant 消息紧跟在该轮 user 后面入栈。

        中文：优先用 reflex 返回的 ``model_answer``（模型原始 JSON 对象）；注入的 decide 没有这个字段时，
        按 route 还原成 ``{"act":"ignore"}`` 或 ``{"act":"escalate",...}``，保证续接格式统一。
        """
        if not isinstance(choice, dict):
            return
        answer = choice.get("model_answer")
        if not isinstance(answer, dict):
            route = choice.get("route")
            if route == "ignore":
                answer = {"act": "ignore"}
            elif route == "escalate":
                answer = {"act": "escalate", "intent": str(choice.get("intent") or ""),
                          "context": str(choice.get("context") or ""), "cue": str(choice.get("cue") or "")}
            else:
                return
        self._messages_append(key, "assistant", json.dumps(answer, ensure_ascii=False, separators=(",", ":")))

    async def _load_group_history(self, key: str, group_id: Any, current_event: dict[str, Any]) -> None:
        """首次收到某个群的消息时，懒加载一次该群最近历史作为初始上下文。

        中文：只在 ``qq_group:<群号>`` 第一次收到群消息时尝试（记在 ``_group_history_loaded``，之后不再
        拉取）；如果该群 messages 已经非空（例如十香先发过话）则跳过。通过适配器的只读方法
        ``fetch_recent_group_history``（没有则用 qq 模块函数）拉最近 ``GROUP_HISTORY_COUNT`` 条，经
        ``qq.history_event`` 转成事件后用 reflex 的精简 JSON（带固定 time=HH:MM）逐条追加为 user 消息；
        当前这条新消息按 message_id（以及时间戳+发送者+文本）排除，避免与随后入栈的当前消息重复。
        任何拉取或转换失败都静默跳过，绝不影响当前消息的处理。
        """
        if key in self._group_history_loaded:
            return
        self._group_history_loaded.add(key)
        if self._messages.get(key):
            return
        try:
            group = int(group_id)
        except (TypeError, ValueError):
            return
        fetcher = getattr(self.adapter, "fetch_recent_group_history", None)
        if not callable(fetcher):
            fetcher = self._qq.fetch_recent_group_history
        try:
            frames = await asyncio.wait_for(asyncio.to_thread(fetcher, group, GROUP_HISTORY_COUNT),
                                            timeout=GROUP_HISTORY_TIMEOUT_S)
        except Exception:
            return
        if not isinstance(frames, list) or not frames:
            return
        self_id = int(getattr(self.adapter, "_self_id", 0) or 0)
        raw_meta = current_event.get("meta")
        current_meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        current_id = current_meta.get("message_id")
        current_ts = current_meta.get("timestamp")
        current_user = current_meta.get("user_id")
        current_text = str(current_event.get("text") or "")
        for frame in frames:
            # 兼容直接返回已归一化事件（source/text/meta）的替身实现；默认按原始 OneBot 消息转换。
            if (isinstance(frame, dict) and frame.get("source") in ("chat", self._qq.SELF_SOURCE)
                    and isinstance(frame.get("meta"), dict) and "text" in frame):
                item = frame
            else:
                try:
                    item = self._qq.history_event(frame, group, self_id)
                except Exception:
                    continue
            if not isinstance(item, dict):
                continue
            item_meta = item.get("meta")
            meta: dict[str, Any] = item_meta if isinstance(item_meta, dict) else {}
            if current_id is not None and meta.get("message_id") == current_id:
                continue
            if (current_ts is not None and meta.get("timestamp") == current_ts
                    and meta.get("user_id") == current_user and str(item.get("text") or "") == current_text):
                continue
            if item.get("source") == self._qq.SELF_SOURCE:
                content = self._reflex.self_sent_json(group, item.get("text"), sender=self._qq.SELF_NAME,
                                                      timestamp=meta.get("timestamp"))
            else:
                content = self._reflex.group_message_json(item)
            self._messages_append(key, "user", content)

    def _sync_self_messages(self, now: float | None = None) -> None:
        """把 ``last_sent.json`` 里十香刚发出去的话补进对应会话的历史。

        中文：主会话通过 watcher 工具发言时，OneBot 不一定把机器人自己的回显推回来；这里读 qq 的
        ``last_sent.json``，把发送时间晚于该会话上次同步的记录写进 ``qq_group:<群号>``（self_sent
        JSON 的 user 消息）/ ``qq_private:<QQ号>``（旧的 [十香] 历史），小模型才能看到十香刚才说了什么、
        群友又在回什么。只写历史，绝不触发 decide；文件读不到、写坏了、记录不完整都静默跳过，
        不影响任何一条消息。
        """
        now = self._clock() if now is None else now
        try:
            data = json.loads(self._qq.LAST_SENT_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        for key, record in data.items():
            try:
                ts = float(record.get("ts"))  # type: ignore[union-attr]
                text = str(record.get("text") or "")  # type: ignore[union-attr]
            except (AttributeError, TypeError, ValueError):
                continue
            # 早于 15 分钟窗口的旧记录不回放；同一个时间戳只同步一次。
            if ts < self._self_sync_floor or ts <= self._self_synced.get(str(key), 0.0):
                continue
            self._self_synced[str(key)] = ts
            session = f"qq_private:{str(key).split(':', 1)[1]}" if str(key).startswith("private:") \
                else f"qq_group:{key}"
            self._append_self_message(session, text, timestamp=ts)

    def _batch_event(self, key: str, events: list[dict[str, Any]]) -> dict[str, Any]:
        """把一批群消息折成交给 decide 的一个事件：单条就是原事件，多条合成带 ``meta.batch`` 的事件。

        中文：单条时原样返回，reflex 仍按旧的单条 group_msg JSON 交给小模型（行为不变）；多条时合成一个
        事件，``text`` 是 ``昵称: 正文`` 按行拼接的简洁原文（上报主会话的 raw 就用它），``meta.batch``
        原样带着这批事件，reflex 据此打包成 group_batch JSON，并从这批里列出所有发言人写进 intent 前缀。
        """
        if len(events) == 1:
            return events[0]
        group_id = key.split(":", 1)[1] if ":" in key else ""
        priorities: list[int] = []
        for item in events:
            try:
                priorities.append(int(item.get("priority") or 0))
            except (TypeError, ValueError):
                priorities.append(0)
        return {"source": "chat", "text": self._reflex.group_batch_raw(events),
                "priority": max(priorities, default=0),
                "meta": {"channel": self._reflex.QQ_CHANNEL, "group_id": group_id, "batch": list(events)}}

    async def _flush_group(self, key: str, *, trigger: str = "") -> str:
        """把该群 pending 队列打包成一条消息交给小模型判定并清空队列；返回 outcome（队列为空时返回 ``"pending"``）。

        中文：攒批防抖的唯一冲刷点（满批硬上限、防抖到期、十香自己发言前都走这里）。要点：
        - 整批只花一次小模型调用：单条按单条 group_msg JSON，多条打包成一条 group_batch JSON；
        - 这批消息作为一条 user 消息追加进该群多轮 messages，判定结果作为 assistant 续接（历史不含当前批）；
        - 结果分派与 ``handle`` 一致：ignore 丢弃、escalate 写 spool（``raw`` 是拼接好的原文）、
          万一 decide 给了 reflex 应答也在频道呈现；
        - 任何异常只计 failed 并记异常类型名，绝不抛出，也不影响后续事件。
        """
        events = self._pending.pop(key, None) or []
        self._pending_at.pop(key, None)
        self._pending_mention.discard(key)
        if not events:
            return "pending"
        started = self._mono()
        event = self._batch_event(key, events)
        source = str(event.get("source") or "chat")
        try:
            # 十香刚通过主会话发出去的话先补进历史（回显没到也不会缺上下文），再交给小模型判定。
            self._sync_self_messages()
            self._messages_append(key, "user", self._reflex.group_turn_json(event))
            history = list(self._messages.get(key, [])[:-1])
            choice = await asyncio.to_thread(self._decide_fn, event, history)
            self._append_group_assistant(key, choice)
            if choice.get("route") == "reflex" and isinstance(choice.get("reply"), dict):
                await self.adapter.present(choice["reply"], pet=False)
                self.counters["reflex"] += 1
                outcome = "reflex"
            elif choice.get("route") == "ignore":
                self.counters["ignored"] += 1
                outcome = "ignored"
            else:
                report = {
                    "intent": choice.get("intent") or f"{source} event",
                    "context": choice.get("context") or "",
                    "cue": choice.get("cue") or "",
                    "raw": str(event.get("text") or "")}
                # QQ 群上报附带最近 5 条原始消息（当前这批已入 _messages，所以也包含在内），供主会话直接看前文。
                recent = self._recent_lines(key)
                if recent:
                    report["recent"] = recent
                self._spool.append_event(self.directory, report)
                self.counters["escalate"] += 1
                outcome = "escalate"
            self.last_error = None
        except Exception as exc:
            self.counters["failed"] += 1
            self.last_error = type(exc).__name__
            outcome = "failed"
        self.handled.append({"source": source, "outcome": outcome, "count": len(events)})
        del self.handled[:-50]
        # 脱敏日志：只有来源、结果、批大小、触发原因、耗时和计数，没有事件文本。
        _log(f"event source={source} outcome={outcome} batch={len(events)} trigger={trigger or 'auto'} "
             f"in {self._mono() - started:.2f}s "
             + " ".join(f"{name}={count}" for name, count in self.counters.items())
             + (f" error={self.last_error}" if outcome == "failed" else ""))
        return outcome

    def _group_wait_s(self, key: str) -> float:
        """该群当前这批消息适用的静默等待：含 @ 十香 用短等待，普通群聊用常规等待。

        中文：每次调用都重新读环境变量（便于测试 / 调试即时生效）；判定依据是这一批里有没有 @ 十香，
        不是最后一条消息有没有 @——先 @ 后补话仍按短静默处理。
        """
        return qq_mention_wait_s() if key in self._pending_mention else qq_batch_wait_s()

    async def _flush_due(self) -> None:
        """冲刷所有静默超过各自防抖时间的群队列（主循环定时唤醒、以及新群消息到来前都会调用）。

        中文：静默时长从该群最后一条新消息算起（每条新消息都会重置计时器）；含 @ 十香 的批用 5 秒
        短等待，普通群聊用 20 秒常规等待，两者分别判断是否到期。
        """
        now = self._mono()
        due = [key for key, touched in list(self._pending_at.items())
               if now - touched >= self._group_wait_s(key)]
        for key in due:
            await self._flush_group(key, trigger="timeout")

    def _wait_timeout(self) -> float:
        """主循环下一轮 asyncio.wait 的等待上限：心跳周期与最早的防抖到期时刻取较小者。

        中文：没有攒着的群消息时就是心跳间隔；有攒着的消息时最多等到最早那个群的防抖到期
        （每个群按自己是否含 @ 十香 取对应等待），这样群里不再有新消息时，主循环也能按时醒来
        把批次冲刷掉，不必等下一条消息或下一个心跳。
        """
        timeout = self._heartbeat_s
        if self._pending_at:
            earliest = min(touched + self._group_wait_s(key) for key, touched in self._pending_at.items())
            timeout = min(timeout, max(0.0, earliest - self._mono()))
        return timeout

    async def _handle_watch(self, event: dict[str, Any], started: float) -> str:
        """处理陪看模式（``source="watch"``）事件：透传/包装本地 XML 并唤醒主会话。

        中文：画面描述、平淡过滤与冷却已在桌宠端本地 VLM 完成，这里不再拉图或调用视觉模型：
        - ``watch.build_report`` 把上游 ``<watch_event>`` XML 解析/规范化（非 XML 则安全包装成
          合法 XML），写入 spool 唤醒主会话，并附带按需拉原图与桌宠搭话的 XML 提示；
        - 最近一条陪看摘要留在 ``tohka`` 会话历史里，供后续对话的反射层参考；
        - 任何异常只计 failed 并记异常类型名，同时尽量撤掉思考姿势，绝不抛出。
        """
        watch = self._watch_module
        source = watch.WATCH_SOURCE
        try:
            # 把 tohka 后端地址传给 watch，用于把 <inspect_api> 补全为完整可访问 URL
            base_url = str(getattr(self.adapter, "server_url", "") or "")
            report = watch.build_report(event, base_url=base_url)
            self._spool.append_event(self.directory, report)
            self.counters["escalate"] += 1
            outcome = "escalate"
            # 背景上下文：最近一次陪看的画面摘要留在 tohka 会话历史里，后续对话的反射层能看到。
            # 外层 payload 已精简为 intent + raw，摘要直接从 raw XML 的 <scene>/<cue> 提取。
            summary = watch.summarize_xml(str(report.get("raw") or "")) or str(report.get("intent") or "")
            self._history_push("tohka", {"source": source, "text": f"[陪看] {summary}"[:200],
                                         "zh": outcome, "time": ""})
            self.last_error = None
        except Exception as exc:
            self.counters["failed"] += 1
            self.last_error = type(exc).__name__
            outcome = "failed"
            hold = getattr(self.adapter, "hold", None)
            if callable(hold):
                try:
                    await hold(False)
                except Exception:
                    pass
        self.handled.append({"source": source, "outcome": outcome})
        del self.handled[:-50]
        # 脱敏日志：只有来源、结果、耗时与计数，不含帧内容或描述文本。
        _log(f"event source={source} outcome={outcome} in {self._mono() - started:.2f}s "
             + " ".join(f"{name}={count}" for name, count in self.counters.items())
             + (f" error={self.last_error}" if outcome == "failed" else ""))
        return outcome

    async def handle(self, event: dict[str, Any]) -> str:
        """Route one event. ``"reflex"``, ``"escalate"``, ``"ignored"``, ``"pending"``, ``"self"`` or ``"failed"``:
        never raises.

        中文：处理单个事件并返回结果类型，绝不抛异常。要点：
        - decide 是同步的小模型调用，所以放到工作线程里执行，避免阻塞事件循环；
        - QQ 群消息（user/chat）不立刻判定，而是先写进该群 pending 队列并重置该群最后消息时间：
          静默超过 ``HERMES_QQ_BATCH_WAIT_S`` 秒（默认 20；批里含 @ 十香 时改用
          ``HERMES_QQ_MENTION_WAIT_S`` 秒的短静默等待，默认 5）或攒满 ``HERMES_QQ_BATCH_SIZE`` 条
          （默认 10）时，由 ``_flush_group`` 整批交给小模型；只进队、还没冲刷的消息返回 ``"pending"``；
          QQ 私聊与 tohka 频道不攒批，保持实时；
        - 仅当 route == "reflex" 且 reply 是 dict 时才在频道呈现（来源为 pet 时附带宠物视角），
          route == "ignore" 时静默丢弃（如 QQ 群友之间的闲聊），其余一律写入 spool 上报主会话；
        - tohka 频道的用户语音/说话事件（source == "user"）直接跳过 decide，原文写 spool 唤醒主会话，
          intent 留空以便渲染为干净的 ``<tohka_event><raw>...</raw></tohka_event>``；pet 仍走反射层；
        - 来源为 self（十香自己发出的消息）时只记进历史，绝不调用 decide，免得自己回复自己；群里还有攒着
          的消息时先冲刷它们，保证十香的话排在这些群消息之后；
        - 来源为 error 的上报要撤下“思考中”姿势，因为频道上没有人会去应答一条错误；
        - 一条事件处理完后写一行脱敏日志。
        """

        source = str(event.get("source") or "system")
        started = self._mono()
        self.last_event_at = self._clock()
        key = self._session_key(event)  # 该事件所属会话的历史键，决定带哪一段近期对话给小模型
        is_group = self._is_group_key(key)  # QQ 群会话走多轮 messages 续接，其它频道保持旧历史
        raw_meta = event.get("meta")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        if source == self._watch_module.WATCH_SOURCE:
            # 陪看模式：直接透传/包装本地 VLM 发来的 <watch_event> XML，写 spool 唤醒主会话。
            return await self._handle_watch(event, started)
        if source == self._qq.SELF_SOURCE:
            # 十香自己发的消息（回显）：只进该会话的历史，不判定、不上报、不在频道应答。
            # 群里还有攒着的消息时先冲刷，保证时间顺序：群友的话在前、十香的话在后。
            if is_group and self._pending.get(key):
                await self._flush_group(key, trigger="self")
            self._append_self_message(key, event.get("text"), timestamp=meta.get("timestamp"))
            self.handled.append({"source": source, "outcome": "self"})
            del self.handled[:-50]
            _log(f"event source=self outcome=self in {self._mono() - started:.2f}s "
                 + " ".join(f"{name}={count}" for name, count in self.counters.items()))
            return "self"
        if is_group and source in ("user", "chat"):
            # 首次收到这个群的消息且 messages 还空：懒加载最近群历史作为初始上下文（每群只试一次，失败静默）。
            await self._load_group_history(key, meta.get("group_id"), event)
            # 群消息先记一行群聊日志（与是否上报无关，被忽略的闲聊也要进每日总结）；写失败在函数内静默吞掉。
            append_group_log(meta.get("group_id"), event.get("text"),
                             sender=meta.get("sender_name") or meta.get("user_id"), now=self._clock())
            # 先把已经静默超过防抖时间的队列冲刷掉（这条新消息不并入过期的批次）。
            await self._flush_due()
            self._pending.setdefault(key, []).append(event)
            # 每来一条新群消息都重置该群的最后消息时间：静默期从最新一条重新算，不半截抢话。
            self._pending_at[key] = self._mono()
            if bool(meta.get("mentions_bot")):
                # 批里含 @ 十香：不 0 秒立刻冲刷，改记下来让这批用短静默等待，等对方连发的下一两句。
                self._pending_mention.add(key)
            if len(self._pending[key]) >= qq_batch_size():
                # 满批硬上限：立刻连同当前队列一起冲刷，防止一直刷屏永远等不到静默。
                return await self._flush_group(key, trigger="size")
            self.handled.append({"source": source, "outcome": "pending"})
            del self.handled[:-50]
            _log(f"event source={source} outcome=pending queued={len(self._pending[key])} "
                 f"in {self._mono() - started:.2f}s "
                 + " ".join(f"{name}={count}" for name, count in self.counters.items()))
            return "pending"
        try:
            # 十香刚通过主会话发出去的话先补进历史（回显没到也不会缺上下文），再交给小模型判定。
            self._sync_self_messages()
            if self.kind == "tohka" and source == "user":
                # 用户语音/说话事件直通主会话：跳过 reflex 小模型（省 4~9 秒延迟与 8 秒超时），
                # 原文写 spool 唤醒主会话。intent 留空，渲染为干净的 <tohka_event><raw>...</raw></tohka_event>。
                # pet（摸头/戳一戳等）不进此分支，仍走下面的反射层即时应答，不占主会话 token。
                report = {"intent": "", "context": "", "cue": "",
                          "raw": str(event.get("text") or "")}
                self._spool.append_event(self.directory, report)
                self.counters["escalate"] += 1
                outcome = "escalate"
            else:
                if is_group:
                    # 非 user/chat 的群会话事件（异常兜底）：照旧作为一条 user JSON 入栈再判定。
                    self._messages_append(key, "user", self._reflex.group_turn_json(event))
                    history = list(self._messages.get(key, [])[:-1])
                    choice = await asyncio.to_thread(self._decide_fn, event, history)
                    self._append_group_assistant(key, choice)
                else:
                    choice = await asyncio.to_thread(self._decide_fn, event, list(self._history.get(key, [])))
                if choice.get("route") == "reflex" and isinstance(choice.get("reply"), dict):
                    reply = choice["reply"]
                    await self.adapter.present(reply, pet=source == "pet")
                    self.counters["reflex"] += 1
                    outcome = "reflex"
                elif choice.get("route") == "ignore":
                    # 反射层判定这条事件无需任何人处理（如 QQ 群友之间的闲聊）：不在频道应答，也不唤醒主会话。
                    self.counters["ignored"] += 1
                    outcome = "ignored"
                else:
                    # raw：用户说出口的原文，原样随上报送达。pet / idle / error / system 这类没有“用户原话”的事件留空。
                    # 长度上限由 spool 的 LIMITS 把关（远高于一句话的长度）。
                    raw = str(event.get("text") or "") if source in ("user", "chat") else ""
                    # 精简载荷：有 raw 原文时不再带 context 复述（原话只在 raw 出现一次），
                    # 只保留极短 intent（情绪/意图）与可选 cue；没有 raw 的事件才保留模型给的提示。
                    report = {
                        "intent": choice.get("intent") or f"{source} event",
                        "context": "" if raw else str(choice.get("context") or ""),
                        "cue": choice.get("cue") or "",
                        "raw": raw}
                    # QQ 群聊/私聊上报附带该会话最近 5 条原始消息（私聊把当前这条尚未入历史的消息补在最后）。
                    if self._is_qq_key(key):
                        recent = self._recent_lines(key, current=event if source in ("user", "chat") else None)
                        if recent:
                            report["recent"] = recent
                    self._spool.append_event(self.directory, report)
                    self.counters["escalate"] += 1
                    if source == "error":  # nobody answers an error on the channel: no thinking pose
                        await self.adapter.hold(False)
                    outcome = "escalate"
            self.last_error = None
        except Exception as exc:
            self.counters["failed"] += 1
            self.last_error = type(exc).__name__
            outcome = "failed"
        # 只把用户/聊天来源的事件（以及被反射层应答时的十香台词）记入该会话的最近窗口，供下一次判定参考。
        # QQ 群会话已经在上面以 user/assistant messages 续接，不再写旧的 _history 记录。
        if not is_group:
            if source in ("user", "chat"):
                when = (self._reflex.message_time(meta)
                        if meta.get("channel") in (self._reflex.QQ_CHANNEL, self._reflex.QQ_PRIVATE_CHANNEL) else "")
                self._history_push(key, {"source": source, "text": self._history_line(event)[:200],
                                         "zh": outcome, "time": when})
            if outcome == "reflex" and source in ("user", "chat"):
                self._history_push("tohka", {"source": "tohka", "text": reply.get("ja"), "zh": reply.get("zh")})
        self.handled.append({"source": source, "outcome": outcome})
        del self.handled[:-50]
        # 脱敏日志：只有来源、结果、耗时和计数，没有事件文本。
        _log(f"event source={source} outcome={outcome} in {self._mono() - started:.2f}s "
             + " ".join(f"{name}={count}" for name, count in self.counters.items())
             + (f" error={self.last_error}" if outcome == "failed" else ""))
        return outcome

    def _beat(self, state: str = "running") -> None:
        """写一次心跳（pid、状态、计数器、连接情况等）到 status.json；写失败只影响状态行，不影响 daemon。"""
        status = {"kind": self.kind, "pid": os.getpid(), "pid_start": self._spool.process_start(os.getpid()),
                  "state": state, "heartbeat_at": self._clock(), "counters": dict(self.counters),
                  "last_event_at": self.last_event_at, "last_error": self.last_error,
                  "connected": bool(getattr(self.adapter, "connected", False)),
                  "reconnects": int(getattr(self.adapter, "reconnects", 0))}
        try:
            self._spool.write_status(self.directory, **status)
        except OSError:
            pass  # an unwritable state directory costs the status line, not the daemon

    async def run(self) -> None:
        """主循环：反复“等事件或停止信号，最多等到心跳或最早的防抖到期”。

        取事件的任务 pending 只创建一次，并跨心跳周期一直保留：每轮用 asyncio.wait 让它和
        “停止标志”赛跑，停止立即生效；到了心跳时间仍没有事件，只写一次心跳并继续等，
        不取消 pending——以前每个心跳周期都会取消并重建这个任务，取消若恰好落在适配器
        “已经取到一帧、还没来得及返回”的间隙，这一帧就丢了。
        等待上限取心跳周期与最早的群消息防抖到期时刻的较小值：群里静默到点即使没有新事件，
        主循环也会醒来冲刷该群的 pending 批次。
        取事件抛异常则计数、写心跳、退避 FAILURE_SLEEP_S 后重新取；停止时才取消 pending。
        无论正常结束还是异常退出，都会关闭适配器并写出 state: stopped。
        """
        self._beat()
        pending: asyncio.Task | None = None  # the fetch in flight, kept across heartbeat intervals
        try:
            try:
                endpoint = self._reflex.endpoint_summary()
            except Exception:
                endpoint = {}
            self._spool.write_status(self.directory, started_at=self._clock(), endpoint=endpoint)
            if hasattr(self.adapter, "start"):
                self.adapter.start()
            _log(f"started kind={self.kind} pid={os.getpid()}")
            while not self._stopping.is_set():
                if pending is None:
                    pending = asyncio.ensure_future(self.adapter.next_event())
                stopping = asyncio.ensure_future(self._stopping.wait())
                try:
                    done, _ = await asyncio.wait({pending, stopping}, timeout=self._wait_timeout(),
                                                return_when=asyncio.FIRST_COMPLETED)
                    # 这一轮没有拿到事件：要么该停止了，要么到了心跳/防抖时间（pending 原样保留）。
                    if pending not in done:
                        if stopping in done:
                            break
                        await self._flush_due()  # 群消息静默到点：主循环定时唤醒把批次冲刷掉
                        self._beat()  # nothing arrived for a heartbeat interval: still alive
                        continue
                finally:
                    stopping.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stopping
                fetching, pending = pending, None  # consumed below, whatever it returns
                try:
                    event = fetching.result()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.counters["failed"] += 1
                    self.last_error = type(exc).__name__
                    _log(f"next_event failed error={self.last_error}")
                    self._beat()
                    await self._sleep(FAILURE_SLEEP_S)
                    continue
                await self.handle(event)
                self._beat()
        finally:
            if pending is not None:  # only a stop ends a fetch that is still waiting
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending
            try:
                await self.adapter.close()
            finally:
                self._beat("stopped")
                _log("stopped")


def _parser() -> argparse.ArgumentParser:
    """命令行参数：kind 与状态目录必填，server_url 可选（不接受任何凭据）。"""
    parser = argparse.ArgumentParser(description="Run one watcher daemon (started by the watcher tool).")
    parser.add_argument("kind", help="watcher kind (tohka, ...)")
    parser.add_argument("--home", required=True, help="the watcher's state directory")
    parser.add_argument("--server-url", default="", help="the channel's server URL (never a credential)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """进程入口：构造适配器与 daemon，把 SIGTERM/SIGINT 注册为“请求停止”，然后运行事件循环。"""
    args = _parser().parse_args(argv)
    directory = Path(args.home)
    adapter = build_adapter(args.kind, args.server_url)
    daemon = WatcherDaemon(kind=args.kind, directory=directory, adapter=adapter)

    async def _run() -> None:
        """把停止信号接到 request_stop，再运行 daemon。"""
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError, RuntimeError):  # not every platform has these signals
                loop.add_signal_handler(sig, daemon.request_stop)
        await daemon.run()

    asyncio.run(_run())
    return 0


if __name__ == "__main__":
    sys.exit(main())
