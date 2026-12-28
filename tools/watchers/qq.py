"""The QQ channel: group and private messages over an OneBot 11 WebSocket (``QQ_ONEBOT_URL``).

One long-lived connection to the OneBot server (NapCat / Lagrange / go-cqhttp). The bearer
token goes in the ``Authorization`` header and comes from ``QQ_ONEBOT_TOKEN``; the group
whitelist comes from ``QQ_ALLOWED_GROUPS`` (comma separated; empty or ``*`` allows every group).
Nothing about this channel is ever passed on a command line.

Group messages inside the whitelist and every private message become events. Everything else
an OneBot server pushes — heartbeats and other ``meta_event`` frames, groups outside the
whitelist — is dropped at the door; the bot's own messages become ``{"source": "self"}`` events
instead (history only, see below). An event is ``{"source": "chat",
"text", ...}``: a group message carries ``meta.channel == "qq_group"`` plus ``group_id`` /
``user_id`` / ``sender_name`` / ``message_id`` / ``mentions_bot`` / ``is_owner``, a private one
``meta.channel == "qq_private"`` plus ``user_id`` / ``sender_name`` / ``message_id`` / ``is_owner``.
``reflex.decide`` reads the channel marker: a group message ends only two ways, ignored (ordinary
chatter between other members) or escalated with the speaker's name; a private message is always
escalated as it was said. When Tohka herself posted in the group within ``SELF_ACTIVE_WINDOW_S``
(noted in ``last_sent.json``), the event also carries ``meta.recent_self_msg``, and a member's
reply to her is escalated without asking the small model.

Only the reflex layer is mute. The adapter's own ``present`` is a silent no-op, so whatever
``reflex.decide`` answers, nothing reaches QQ from the daemon. The main session alone decides
to speak, through ``send_message`` (the ``watcher`` tool's ``action="send"``): it opens a
short-lived connection, checks the group whitelist first, posts one ``send_group_msg`` or
``send_private_msg`` and records the line in ``last_sent.json`` to open the 15-minute window.

What Tohka herself sends is not lost either: the echo of her own message (``user_id == self_id``
or a ``message_sent`` frame) becomes a ``{"source": "self"}`` event that the daemon only writes
into the conversation's history as ``[十香] <text>`` — it never reaches ``reflex.decide``, so
Tohka cannot answer herself. ``last_sent.json`` is read the same way by the daemon, so a line
sent while no echo arrived is still visible to the small model as context.

Koishi is a known member: ``QQ_OWNER_ID`` (default ``3296434703``) marks his messages with
``meta.is_owner``, so the history writes them as ``[Koishi(<昵称>,<QQ号>)]`` and the reflex
layer escalates them without asking the small model.

【中文说明】
职责：QQ 频道适配器，通过一条 OneBot 11 WebSocket 长连接（``QQ_ONEBOT_URL``）接收群消息和私信，
并提供主会话专用的 ``send_message`` / ``send_group_message`` 向群或私聊发一条消息。
- 鉴权 token 取自 ``QQ_ONEBOT_TOKEN``，放在 Authorization 头里；群白名单取自 ``QQ_ALLOWED_GROUPS``
  （逗号分隔；为空或 ``*`` 时不限制群号，所有群都放行）。命令行上不传任何凭据。
- 白名单内的群消息和所有私聊消息会成为事件；其余帧（心跳等 meta_event、白名单外的群、机器人
  自己发的消息）在入口处直接丢弃。
- 事件格式：``{"source": "chat", "text": 纯文本, "priority", "meta": {...}}``。群消息的 meta 带
  ``channel="qq_group"`` 以及 group_id / user_id / sender_name / message_id / mentions_bot；私信的 meta 带
  ``channel="qq_private"`` 以及 user_id / sender_name / message_id；两者都在 meta 里带 ``is_owner``
  （发送者是不是 Koishi 本人）。
- 十香自己发出的消息（``user_id == self_id`` 或 ``message_sent`` 回显）成为 ``{"source": "self"}`` 事件：
  daemon 只把它记进该会话的历史（``[十香] <正文>``），绝不交给小模型判定，也就不会自己回复自己。
  ``reflex.decide`` 按 channel 识别：群聊只允许两种结果——忽略（群友之间的闲聊）或上报主会话（附
  发送者名字）；私信一律原样上报主会话，绝不静默吞掉。
- 十香 15 分钟内刚在这个群主动发过言时（``send_message`` 或 ``scripts/qq_send.py`` 记在
  ``watchers/qq/last_sent.json``），meta 里再带 ``recent_self_msg``（那句话和距今几分钟），
  反射层据此把群友的接话上报而不是忽略。
- 反射层绝不发言：daemon 里的 ``present`` 是静默 no-op，无论反射层给出什么应答都不会发进 QQ。
  发消息只有一条路——主会话调用 ``send_message``：目标写成群号 / ``group:<id>`` 走 send_group_msg，
  ``private:<qq>`` / ``user:<qq>`` 走 send_private_msg。发群消息前先过白名单（白名单为空或 ``*``
  时不拦截），再用一条短连接发送，成功后把这句话原子写入 ``last_sent.json``，开启 15 分钟活跃窗口。
- 连接后先调用一次只读的 ``get_login_info``：既确认鉴权通过，也拿到机器人自己的账号号
  （用来过滤自己发的消息）。被拒绝时退避 60 秒再试，并向 daemon 送一条 error 事件，只送一次。
- 只读接口 ``fetch_recent_group_history(group_id, count=12)`` 通过短连接调用
  ``get_group_msg_history`` 拉取某群最近若干条消息，供 daemon 在首次收到群消息时懒加载为初始
  上下文；服务端不支持、超时或任何报错都静默返回空列表，绝不阻塞启动或影响当前消息。
- 独立看图：收到带 ``image`` 段（有 URL）的聊天消息时，在事件进入历史 / 防抖 / 反射层之前，用
  无上下文的小模型视觉请求（复用反射层配置，``QQ_VISION_ENABLED`` 默认开启，``QQ_VISION_MODEL``
  可覆盖模型）把 ``[图片]`` 占位替换成 ``[图片: ≤40字描述]``；超时 8 秒、总预算 10 秒、单条最多
  2 张，失败或超时静默保留 ``[图片]``。事件文本仍是纯文本。图片缓存按稳定分级 key（``file_unique``
  > ``file`` 的 32 位 MD5 > 去 query 的 URL）复用，并持久化到
  ``<HERMES_HOME>/watchers/qq/vision_cache.json``（最多 500 条，无 HERMES_HOME 时仅内存）。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from tools.watchers import vision

# 有适配器了：watcher(kind="qq") 可以启动。
AVAILABLE = True

# 事件 meta 里的频道标记（群聊 / 私聊）/ 三个环境变量名。
CHANNEL = "qq_group"
PRIVATE_CHANNEL = "qq_private"
URL_ENV = "QQ_ONEBOT_URL"
TOKEN_ENV = "QQ_ONEBOT_TOKEN"
GROUPS_ENV = "QQ_ALLOWED_GROUPS"

# QQ_ALLOWED_GROUPS 写成这些值时不限制群号：所有群都放行。
ALL_GROUPS_VALUES = ("", "*")

# 十香最近主动发到各个群 / 私聊的那句话（send_message / scripts/qq_send.py 发送成功时写入，
# 格式 {群号 或 "private:<qq>": {"ts", "text"}}）。发送后这么久之内，同一个群里的发言都按
# “可能是在回应十香”来判定（只有群消息用到这个窗口）。
LAST_SENT_PATH = Path(os.environ.get("HERMES_HOME") or "/root/.hermes") / "watchers" / "qq" / "last_sent.json"
SELF_ACTIVE_WINDOW_S = 15 * 60
LAST_SENT_TEXT_LIMIT = 120

# Koishi 的 QQ 号：他的消息在历史和小模型提示里都明确标为 Koishi，并且群里的发言必上报。
# 环境变量 QQ_OWNER_ID 可覆盖（留空则用默认值），命令行不传。
OWNER_ID_ENV = "QQ_OWNER_ID"
QQ_OWNER_ID = "3296434703"

# 十香自己发消息时在事件里用的发送者名字 / 自己发出的消息的事件来源名。
SELF_NAME = "十香"
SELF_SOURCE = "self"


def owner_id() -> str:
    """Koishi 的 QQ 号：环境变量 ``QQ_OWNER_ID``，没配或配成空白时用 ``QQ_OWNER_ID``（3296434703）。

    中文：每次调用都重新读环境变量，配置改了能立刻生效，测试也能临时覆盖。
    """
    return os.environ.get(OWNER_ID_ENV, "").strip() or QQ_OWNER_ID

# 发消息用的短连接：请求帧的 echo / 等应答的超时 / 建连超时。
SEND_ECHO = "watcher-send"
SEND_TIMEOUT_S = 15.0
SEND_OPEN_TIMEOUT_S = 10.0

# 群历史懒加载：只读调用 get_group_msg_history 的默认条数 / echo / 等应答超时（秒）。
# 超时取得比发送短：历史只是初始上下文，服务端不支持或卡住时宁可静默放弃，也不能拖住当前消息。
HISTORY_ACTION = "get_group_msg_history"
HISTORY_ECHO = "watcher-history"
HISTORY_COUNT = 12
HISTORY_TIMEOUT_S = 5.0
# 群历史纯文本记录的时间戳固定用北京时间（UTC+8，不依赖系统 tzdata），与 reflex 的 HH:MM 口径一致。
SHANGHAI_TZ = timezone(timedelta(hours=8))

# 断线重连退避序列（秒）/ 鉴权被拒后的重试间隔 / 握手（get_login_info 应答）超时 / 事件文本上限。
BACKOFF_S = (1, 2, 5, 10, 30)
AUTH_RETRY_S = 60.0
HANDSHAKE_TIMEOUT_S = 10.0
TEXT_LIMIT = 1500

# 常见 CQ 码 / 消息段在纯文本里的替身；表里没有的类型原样保留类型名。
_SEGMENT_LABELS = {"face": "表情", "image": "图片", "record": "语音", "video": "视频", "file": "文件",
                   "mface": "表情", "share": "链接分享", "json": "卡片", "xml": "卡片"}
_CQ_CODE = re.compile(r"\[CQ:(\w+)((?:,[^\[\]]*)?)\]")
_CQ_PARAM = re.compile(r",([\w-]+)=([^,\]]*)")
_WS = re.compile(r"\s+")


def parse_groups(raw: Any) -> set[int]:
    """The group whitelist: ``QQ_ALLOWED_GROUPS`` as comma-separated integers (in any order, anything
    else dropped), or an iterable of numbers.

    中文：解析群白名单——逗号分隔的整数串（顺序不限，无法转成整数的项忽略），或一组数字。
    """
    groups: set[int] = set()
    if isinstance(raw, str) or raw is None:
        parts = re.split(r"[,\s]+", str(raw or ""))
    else:
        parts = list(raw)
    for part in parts:
        if str(part).strip():
            try:
                groups.add(int(str(part).strip()))
            except ValueError:
                continue
    return groups


def _cq_unescape(text: str) -> str:
    """CQ 码文本里的转义还原（按 CQ 码规范，&amp; 最后还原）。"""
    return text.replace("&#91;", "[").replace("&#93;", "]").replace("&#44;", ",").replace("&amp;", "&")


def _at(qq: str, self_id: int) -> tuple[str, bool]:
    """An @ segment as text: ``@我`` when it is the bot (and a mention), else ``@<qq>``.

    中文：@ 段的文本形式。@ 的是机器人自己时写成“@我”并标记为点名；否则写成 @<QQ号>。
    """
    if self_id and str(qq) == str(self_id):
        return "@我", True
    return f"@{qq}", False


def _segment(kind: str, data: dict[str, Any], self_id: int) -> tuple[str, bool]:
    """One message segment -> ``(text, mentions the bot)``. ``reply`` carries no text of its own.

    中文：单个消息段 -> （文本，是否 @ 了机器人）。reply 段本身没有可读文本，跳过。
    """
    if kind == "text":
        return str(data.get("text") or ""), False
    if kind == "at":
        return _at(str(data.get("qq") or ""), self_id)
    if kind == "reply":
        return "", False
    return f"[{_SEGMENT_LABELS.get(kind, kind)}]", False


def simple_text(message: Any, self_id: int = 0) -> tuple[str, bool]:
    """Plain text of an OneBot message — a CQ-code string or an array of segments — and whether it
    mentions the bot. Whitespace is collapsed and the result capped at ``TEXT_LIMIT``.

    中文：把 OneBot 消息（CQ 码字符串或消息段数组）简化成纯文本，并判断是否 @ 了机器人。
    图片、表情等非文本内容用方括号占位；空白折叠，长度不超过 TEXT_LIMIT。
    """
    parts: list[str] = []
    mentions = False
    if isinstance(message, str):
        # CQ 码必须在还原转义之前切分：正文里的方括号以 &#91; / &#93; 出现，还原后不能再被当成码的边界。
        cursor = 0
        for match in _CQ_CODE.finditer(message):
            parts.append(_cq_unescape(message[cursor:match.start()]))
            params = dict(_CQ_PARAM.findall(_cq_unescape(match.group(2))))
            text, hit = _segment(match.group(1), params, self_id)
            mentions = mentions or hit
            parts.append(text)
            cursor = match.end()
        parts.append(_cq_unescape(message[cursor:]))
    elif isinstance(message, list):
        for item in message:
            if isinstance(item, dict):
                text, hit = _segment(str(item.get("type") or ""), item.get("data") if isinstance(item.get("data"), dict) else {},
                                     self_id)
                parts.append(text)
                mentions = mentions or hit
    text = _WS.sub(" ", "".join(parts)).strip()
    return text[:TEXT_LIMIT], mentions


def image_segments(message: Any) -> list[dict[str, str]]:
    """OneBot 消息里的 ``image`` 段信息列表：每项含 ``url`` / ``file`` / ``file_unique``（缺失为空串）。

    中文：CQ 码字符串和消息段数组都支持，按消息段顺序返回（与 ``simple_text`` 生成的 ``[图片]``
    占位一一对应）；只负责提取，不发起任何网络请求。分级缓存 key 由 ``vision.image_cache_key``
    基于这三项生成。
    """
    items: list[dict[str, str]] = []
    if isinstance(message, str):
        for match in _CQ_CODE.finditer(message):
            if match.group(1) != "image":
                continue
            params = dict(_CQ_PARAM.findall(_cq_unescape(match.group(2))))
            items.append({key: str(params.get(key) or "").strip() for key in ("url", "file", "file_unique")})
    elif isinstance(message, list):
        for item in message:
            if not isinstance(item, dict) or str(item.get("type") or "") != "image":
                continue
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            items.append({key: str(data.get(key) or "").strip() for key in ("url", "file", "file_unique")})
    return items


def image_urls(message: Any) -> list[str | None]:
    """OneBot 消息里的图片 URL 列表（按消息段顺序，与 ``simple_text`` 生成的 ``[图片]`` 占位一一对应）。

    中文：CQ 码字符串和消息段数组都支持；``image`` 段的 ``data.url`` / CQ 参数 ``url`` 为空或不是
    字符串时记 None（仍占一个位置，保证顺序不错位）。只负责提取，不发起任何网络请求。
    """
    return [item["url"] or None for item in image_segments(message)]


def image_cache_key(url: Any = "", file: Any = "", file_unique: Any = "") -> str:
    """生成图片的稳定缓存 key（优先级规则见 ``vision.image_cache_key``）。"""
    return vision.image_cache_key(url, file, file_unique)


def group_whitelist(raw: str | None) -> set[int] | None:
    """``QQ_ALLOWED_GROUPS`` as the set of groups that may be listened to and written to, or None
    when every group is allowed (the value is empty or ``*``).

    中文：解析群白名单。值是空串或 ``*`` 时返回 None，表示不限制群号；否则返回群号集合。
    环境变量完全没有配置（None）时报错——那不是“不限制”，而是没配置；写了值却解析不出
    任何一个群号也同样报错。这样漏配时是明确失败，而不是悄悄放开所有群。
    """
    if raw is None:
        raise ValueError(f"the qq watcher needs {GROUPS_ENV} in its environment: a comma-separated list of "
                         "groups, or empty / '*' to allow every group")
    if raw.strip() in ALL_GROUPS_VALUES:
        return None
    groups = parse_groups(raw)
    if not groups:
        raise ValueError(f"{GROUPS_ENV} lists no group number: give a comma-separated list, or empty / '*' "
                         "to allow every group")
    return groups


def record_sent(path: Path, key: Any, text: str, now: float | None = None) -> None:
    """把“十香刚在这个群发了这句话”记进 ``last_sent.json``（同目录临时文件 + 原子替换）。

    中文：读出已有记录，只更新这一个群，再整文件原子写回，读它的 watcher 不会读到写了一半的内容。
    正文折叠空白并截断到 120 字。任何读写失败只静默忽略：消息已经发出，记录失败不算发送失败
    （最坏情况是这 15 分钟里群友的接话按平常规则判定）。
    """
    record = {"ts": time.time() if now is None else now, "text": " ".join(text.split())[:LAST_SENT_TEXT_LIMIT]}
    try:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        data[str(key)] = record
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def recent_self_message(group_id: int, now: float | None = None, path: Path | None = None) -> dict[str, Any] | None:
    """What Tohka herself just posted in this group, if it was within ``SELF_ACTIVE_WINDOW_S``:
    ``{"text", "minutes_ago"}``, else None.

    中文：十香在最近 15 分钟内主动在这个群发过言时，返回那句话（已截断）和距今的整分钟数；
    没记录、记录过期、文件损坏或读不到，都返回 None——读不到就按“十香没刚发言”的平常规则判定，
    绝不因为一个辅助文件而丢掉群消息。时间戳略超前于当前时间（时钟误差）按“刚发出”处理。
    """
    now = time.time() if now is None else now
    try:
        data = json.loads((path or LAST_SENT_PATH).read_text(encoding="utf-8"))
        record = data.get(str(group_id)) if isinstance(data, dict) else None
        if not isinstance(record, dict):
            return None
        ts = float(record.get("ts"))
        text = str(record.get("text") or "")
    except (OSError, ValueError, TypeError):
        return None
    elapsed = now - ts
    if not -60.0 <= elapsed < SELF_ACTIVE_WINDOW_S or not text:
        return None
    return {"text": text[:120], "minutes_ago": max(0, int(elapsed // 60))}


def _self_peer_id(frame: dict[str, Any], bot_id: int) -> int:
    """Who a private message of Tohka's own was sent to: ``target_id`` / ``peer_id`` / the frame's
    ``user_id`` when it is not the bot, else 0 (the conversation cannot be named).

    中文：十香自己发出的私信是发给谁的——依次看 target_id / peer_id / 不是机器人自己的 user_id；
    都看不出时返回 0，调用方不猜会话。
    """
    for field in ("target_id", "peer_id", "user_id"):
        try:
            value = int(frame.get(field) or 0)
        except (TypeError, ValueError):
            value = 0
        if value and value != bot_id:
            return value
    return 0


def event_timestamp(frame: Any, now: float | None = None) -> float:
    """The event's epoch timestamp: OneBot's ``time`` field when valid, else ``now`` / the wall clock.

    中文：事件时间戳（epoch 秒）。OneBot 消息帧自带 ``time``（Unix 秒），优先用它，这样历史消息和
    实时消息的 HH:MM 都以服务端记录的时间为准；字段缺失或非法时退回传入的 now 或当前时间。
    """
    fallback = time.time() if now is None else now
    if isinstance(frame, dict):
        try:
            value = float(frame.get("time"))
        except (TypeError, ValueError):
            return fallback
        if value > 0:
            return value
    return fallback


def _attach_images(meta: dict[str, Any], image_items: list[dict[str, str]]) -> None:
    """把图片 URL 与分级缓存 key 按消息段顺序写进 meta（``image_keys`` 与 ``images`` 等长）。"""
    images = [item["url"] or None for item in image_items]
    if not images:
        return
    meta["images"] = images
    keys = [image_cache_key(item["url"], item["file"], item["file_unique"]) or None for item in image_items]
    if any(keys):
        meta["image_keys"] = keys


def normalize_event(frame: Any, self_id: int, allowed: set[int] | None, *, now: float | None = None) -> dict[str, Any] | None:
    """One OneBot frame as an event for the daemon, or None when the channel must stay silent about
    it: not a group or private message, a group outside the whitelist (``None`` allows every
    group), or nothing readable in it.

    中文：把一帧 OneBot 数据转成事件字典；以下情况返回 None（静默忽略）：
    不是群消息也不是私聊（含心跳等 meta_event）、群不在白名单（allowed 为 None 时不限制群号）、
    拿不到机器人账号、没有可读文本。
    - 群消息：meta 带 ``channel="qq_group"``、group_id、user_id、sender_name、message_id、mentions_bot。
      发送者昵称取群名片（card），没有则取昵称，再没有就用 QQ 号。十香 15 分钟内在在这个群主动发过言时，
      meta 里多一个 ``recent_self_msg``（那句话和距今几分钟），reflex 据此把群友的接话上报而不是忽略。
    - 私聊：meta 带 ``channel="qq_private"``、user_id、sender_name、message_id；私信一律上报主会话。
    - 两者都在 meta 里带 ``is_owner``：发送者是不是 Koishi 本人（``QQ_OWNER_ID``）。
    - 带图片的消息额外在 meta.images 里按顺序记录每张图片的 URL（没有 url 的记 None），并尽量
      在 meta.image_keys 里记录等长的分级缓存 key（file_unique / MD5 / 去 query URL），供独立看图
      模块把 ``[图片]`` 占位替换成 ``[图片: 描述]`` 并稳定复用缓存。
    - 十香自己发出的消息（``user_id == self_id``，或 ``post_type == "message_sent"`` 的回显）不是被丢掉，
      而是成为 ``{"source": "self"}`` 事件：daemon 只把它记进该会话的历史，绝不交给小模型判定。
      私信回显看不出是发给谁的（没有 target_id / peer_id）时返回 None，不猜会话。
    """
    if not isinstance(frame, dict) or frame.get("post_type") not in ("message", "message_sent") \
            or frame.get("message_type") not in ("group", "private"):
        return None
    is_group = frame.get("message_type") == "group"
    try:
        group_id = int(frame.get("group_id")) if is_group else 0
        user_id = int(frame.get("user_id") or 0)
    except (TypeError, ValueError):
        return None
    if is_group and allowed is not None and group_id not in allowed:
        return None
    bot_id = int(self_id or frame.get("self_id") or 0)
    if not bot_id:
        return None  # 拿不到机器人账号时不猜：既不知道谁是自己，也不知道 @ 的是谁
    timestamp = event_timestamp(frame, now)
    text, mentions = simple_text(frame.get("message"), bot_id)
    if not text:
        return None
    if frame.get("post_type") == "message_sent" or user_id == bot_id:
        # 十香自己发的消息：只进历史，不判定。群消息记在这个群，私信记在对方那个会话。
        peer = group_id if is_group else _self_peer_id(frame, bot_id)
        if not peer:
            return None
        meta: dict[str, Any] = {"channel": CHANNEL if is_group else PRIVATE_CHANNEL,
                                "user_id": user_id if is_group else peer,
                                "sender_name": SELF_NAME, "message_id": frame.get("message_id")}
        if is_group:
            meta["group_id"] = group_id
            meta["timestamp"] = timestamp  # 群历史 JSON 的 time 字段由它生成（固定 HH:MM）
        return {"source": SELF_SOURCE, "text": text, "priority": 0, "meta": meta}
    sender = frame.get("sender") if isinstance(frame.get("sender"), dict) else {}
    name = str(sender.get("card") or sender.get("nickname") or "").strip() or (str(user_id) if user_id else "群友")
    is_owner = str(user_id) == owner_id()
    image_items = image_segments(frame.get("message"))
    if not is_group:
        # 私信没有群号，也不套用 15 分钟窗口：每一条私信都会原样上报主会话。
        meta: dict[str, Any] = {"channel": PRIVATE_CHANNEL, "user_id": user_id, "sender_name": name[:64],
                                "message_id": frame.get("message_id"), "is_owner": is_owner}
        _attach_images(meta, image_items)
        return {"source": "chat", "text": text, "priority": 100, "meta": meta}
    meta = {"channel": CHANNEL, "group_id": group_id, "user_id": user_id, "sender_name": name[:64],
            "message_id": frame.get("message_id"), "mentions_bot": mentions, "is_owner": is_owner,
            "timestamp": timestamp}
    _attach_images(meta, image_items)
    recent_self = recent_self_message(group_id, now)
    if recent_self is not None:
        meta["recent_self_msg"] = recent_self
    return {"source": "chat", "text": text, "priority": 100, "meta": meta}


def history_event(frame: Any, group_id: Any, self_id: int = 0) -> dict[str, Any] | None:
    """One ``get_group_msg_history`` message as the event shape ``normalize_event`` builds.

    中文：把 get_group_msg_history 返回的一条原始 OneBot 消息转成与 normalize_event 相同结构的事件，
    供 daemon 写入群会话的初始上下文。只处理群消息；不是字典或没有可读文本时返回 None。
    - 时间戳取消息自带的 ``time``（缺失时用当前时间）放进 meta.timestamp，reflex 据此生成固定 HH:MM；
    - user_id 等于机器人自己（或 post_type 为 message_sent）时视为十香的话，返回 source="self"；
    - 其余消息带 is_owner / mentions_bot，字段与实时群消息保持一致。
    """
    if not isinstance(frame, dict):
        return None
    try:
        group = int(frame.get("group_id") or group_id)
        user_id = int(frame.get("user_id") or 0)
    except (TypeError, ValueError):
        return None
    if not group:
        return None
    raw_message = frame.get("message")
    if raw_message is None:
        raw_message = frame.get("raw_message")
    text, mentions = simple_text(raw_message, self_id)
    if not text:
        return None
    timestamp = event_timestamp(frame)
    sender = frame.get("sender") if isinstance(frame.get("sender"), dict) else {}
    name = str(sender.get("card") or sender.get("nickname") or "").strip() or (str(user_id) if user_id else "群友")
    if frame.get("post_type") == "message_sent" or (self_id and user_id == self_id):
        return {"source": SELF_SOURCE, "text": text, "priority": 0,
                "meta": {"channel": CHANNEL, "group_id": group, "user_id": user_id,
                         "sender_name": SELF_NAME, "message_id": frame.get("message_id"),
                         "timestamp": timestamp}}
    meta = {"channel": CHANNEL, "group_id": group, "user_id": user_id, "sender_name": name[:64],
            "message_id": frame.get("message_id"), "mentions_bot": mentions,
            "is_owner": str(user_id) == owner_id(), "timestamp": timestamp}
    return {"source": "chat", "text": text, "priority": 100, "meta": meta}


def history_record(frame: Any, group_id: Any = 0, self_id: int = 0) -> dict[str, str] | None:
    """一条 ``get_group_msg_history`` 原始消息 -> 纯文本记录 ``{"time": "HH:MM", "sender": 昵称, "text": 正文}``；
    没有可读文本时返回 None。

    中文：供 ``watcher(action="history")`` 返回给主会话的纯文本群聊记录。时间按北京时间（Asia/Shanghai）
    格式化成 HH:MM（取自消息自带的 ``time``，缺失时用当前时间）；发送者取群名片 -> 昵称 -> QQ 号，
    十香自己的消息（``user_id == self_id`` 或 ``post_type == "message_sent"``）写成“十香”；
    正文用 ``simple_text`` 简化（图片等非文本段保留 ``[图片]`` 之类占位）。``group_id`` 参数只为兼容调用，
    记录里不带群号。
    """
    del group_id
    if not isinstance(frame, dict):
        return None
    try:
        user_id = int(frame.get("user_id") or 0)
    except (TypeError, ValueError):
        user_id = 0
    raw_message = frame.get("message")
    if raw_message is None:
        raw_message = frame.get("raw_message")
    text, _ = simple_text(raw_message, self_id)
    if not text:
        return None
    sender = frame.get("sender") if isinstance(frame.get("sender"), dict) else {}
    name = str(sender.get("card") or sender.get("nickname") or "").strip() or (str(user_id) if user_id else "群友")
    if frame.get("post_type") == "message_sent" or (self_id and user_id == self_id):
        name = SELF_NAME
    timestamp = event_timestamp(frame)
    return {"time": datetime.fromtimestamp(timestamp, SHANGHAI_TZ).strftime("%H:%M"),
            "sender": name[:64], "text": text}


def _json_frame(raw: Any) -> dict[str, Any] | None:
    """A parsed JSON object frame, or None for anything else (binary frames, broken JSON, arrays)."""
    if not isinstance(raw, (str, bytes, bytearray)):
        return None
    try:
        frame = json.loads(raw)
    except ValueError:
        return None
    return frame if isinstance(frame, dict) else None


# ── sending: the main session's one way to speak on QQ (a group, or a private chat) ──
class SendError(Exception):
    """The OneBot server was reached (or could not be) but the message was not confirmed sent.
    Its text is built here and never carries the token or the URL.

    中文：发送失败——连接出错、超时无应答，或应答 status 不是 ok。错误文本只在这里拼，
    不带 token，也不带可能含地址的异常原文。
    """


def build_message(text: Any = None, segments: Any = None) -> str | list[dict[str, Any]]:
    """The ``message`` field of ``send_group_msg`` / ``send_private_msg`` for a call: a CQ-escaped
    string when only ``text`` is given, else the OneBot 11 segment array with ``text`` appended as a
    last text segment. A blank ``text`` counts as not given; nothing at all is a ValueError.

    中文：组装要发送的 message。只给 text 时发纯文本字符串，并把其中的 CQ 码保留字符转义，
    这样群名或引用里带方括号的内容不会被当成 @ / 图片等指令执行；给了 segments 就按
    OneBot 11 消息段数组原样发送（at / reply / image / face 等），text 追加为末尾一个 text 段。
    空白 text 视同没给；两者都没有则拒绝，绝不发空消息。
    """
    body = str(text) if text is not None else ""
    if not body.strip():
        body = ""
    if segments is None:
        if not body:
            raise ValueError("the message is empty: give text or segments")
        # CQ 码转义（顺序固定：& 必须最先），方括号内容只会按字面显示。
        return body.replace("&", "&amp;").replace("[", "&#91;").replace("]", "&#93;")
    if not isinstance(segments, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("type"), str) or not item.get("type")
            or not isinstance(item.get("data"), dict) for item in segments):
        raise ValueError("segments must be a list of OneBot 11 segments: [{\"type\": ..., \"data\": {...}}]")
    message: list[dict[str, Any]] = [{"type": item["type"], "data": item.get("data") or {}} for item in segments]
    if body:
        message.append({"type": "text", "data": {"text": body}})
    if not message:
        raise ValueError("the message is empty: give text or segments")
    return message


def resolve_target(target: Any) -> tuple[str, int]:
    """Where a message goes: ``("group", id)`` for a bare number or ``group:<id>``, ``("private", id)``
    for ``private:<qq>`` / ``user:<qq>``. Anything else is a ValueError.

    中文：解析发送目标。纯数字或 ``group:<群号>`` 是群聊；``private:<QQ号>`` / ``user:<QQ号>`` 是私信。
    写成别的样子一律拒绝（ValueError），不猜目标。
    """
    raw = str(target or "").strip().lower()
    kind = "group"
    if ":" in raw:
        prefix, _, raw = raw.partition(":")
        if prefix not in ("group", "private", "user"):
            raise ValueError(f"unknown target kind '{prefix[:20]}': use a group number, 'group:<id>', "
                             "'private:<qq>' or 'user:<qq>'")
        kind = "private" if prefix in ("private", "user") else "group"
        raw = raw.strip()
    if not re.fullmatch(r"\d+", raw):
        raise ValueError("the target must be a QQ group number or 'private:<qq>' / 'user:<qq>'")
    return kind, int(raw)


def run_blocking(coro: Any) -> Any:
    """``asyncio.run`` that also works when the caller already sits on a running event loop.

    中文：同步的发送函数要跑一个协程。平时没有事件循环，直接 asyncio.run；若同步工具恰好被
    放在事件循环线程里调用，asyncio.run 会报错，这时交给独立线程去跑，当前线程等结果
    （与仓库里 ``tools.context.run_async`` 的做法一致）。
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _send_frame(url: str, token: str, action: str, params: dict[str, Any], *,
                      echo: str = SEND_ECHO, timeout: float = SEND_TIMEOUT_S) -> dict[str, Any]:
    """One short-lived connection, one API call (``send_group_msg`` / ``send_private_msg`` /
    ``get_group_msg_history``), then close.

    中文：一次连接只发一帧并等带同一个 echo 的应答。服务端在这条短连接上顺带推来的事件帧
    直接跳过（daemon 的长连接同样会收到它们，不会漏）。不走代理，``timeout`` 秒无应答算失败。
    任何异常都转成 SendError，只保留异常类型名——websockets 的异常文本里可能带着地址。
    关闭连接时的异常被吞掉，发送本身的失败原因不会被它盖住。
    """
    try:
        import websockets  # 延迟导入：只有真正要连接时才需要

        ws = await websockets.connect(url, additional_headers={"Authorization": f"Bearer {token}"},
                                      open_timeout=min(SEND_OPEN_TIMEOUT_S, timeout), close_timeout=3.0, proxy=None)
    except SendError:
        raise
    except ImportError:
        raise SendError("websockets is not installed") from None
    except Exception as exc:
        raise SendError(f"{type(exc).__name__}: could not deliver the message") from None
    try:
        await ws.send(json.dumps({"action": action, "params": params, "echo": echo}, ensure_ascii=False))
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=timeout)
            except asyncio.TimeoutError:
                raise SendError(f"the OneBot server did not answer {action} in time") from None
            frame = _json_frame(raw)
            if frame is not None and frame.get("echo") == echo:
                return frame
    except (SendError, asyncio.CancelledError):
        raise
    except Exception as exc:
        raise SendError(f"{type(exc).__name__}: could not deliver the message") from None
    finally:
        try:
            await ws.close()
        except Exception:
            pass


def fetch_group_history(group_id: Any, count: int = HISTORY_COUNT, *, url: str | None = None,
                        token: str | None = None, timeout: float = HISTORY_TIMEOUT_S) -> list[dict[str, Any]]:
    """Read-only: a group's recent messages from ``get_group_msg_history``; raises ``SendError`` on failure.

    中文：严格版只读拉取某个群最近 ``count`` 条消息（OneBot 11 ``get_group_msg_history``，参数
    ``group_id``、``count``），成功返回按时间从早到晚排好、最多 ``count`` 条的原始消息字典列表。
    与 ``fetch_recent_group_history`` 的区别是失败不再静默：缺少配置、连接失败、超时、应答 status
    不是 ok 或消息列表格式不对都抛 ``SendError``（文本只带状态码 / 异常类型，不含凭据与地址），
    供 ``watcher(action="history")`` 明确告诉主会话为什么没拿到记录。
    """
    url = (os.environ.get(URL_ENV, "") if url is None else url).strip()
    token = (os.environ.get(TOKEN_ENV, "") if token is None else token).strip()
    if not url or not token:
        raise SendError(f"cannot read QQ history: {URL_ENV} and {TOKEN_ENV} must both be set")
    try:
        group = int(group_id)
        limit = max(1, min(int(count), 50))
    except (TypeError, ValueError):
        raise ValueError("the target must be a QQ group number") from None
    frame = run_blocking(_send_frame(url, token, HISTORY_ACTION, {"group_id": group, "count": limit},
                                     echo=HISTORY_ECHO, timeout=timeout))
    if not isinstance(frame, dict) or frame.get("status") != "ok":
        status = frame.get("status") if isinstance(frame, dict) else None
        retcode = frame.get("retcode") if isinstance(frame, dict) else None
        wording = str(frame.get("wording") or "")[:200] if isinstance(frame, dict) else ""
        raise SendError(f"{HISTORY_ACTION} failed: status={status} retcode={retcode} wording={wording}")
    data = frame.get("data")
    messages = data.get("messages") if isinstance(data, dict) else data
    if not isinstance(messages, list):
        raise SendError(f"{HISTORY_ACTION} returned no message list")
    items = [item for item in messages if isinstance(item, dict)]
    # 有些 OneBot 实现会忽略 count：按 time 升序排好（从早到晚），只留最近的 limit 条；时间缺失时保持原序。
    try:
        items.sort(key=lambda item: float(item.get("time")))
    except (TypeError, ValueError):
        pass
    return items[-limit:]


def fetch_recent_group_history(group_id: Any, count: int = HISTORY_COUNT, *, url: str | None = None,
                               token: str | None = None, timeout: float = HISTORY_TIMEOUT_S) -> list[dict[str, Any]]:
    """Read-only: a group's recent messages from ``get_group_msg_history``; ``[]`` on any failure.

    中文：只读拉取某个群最近 ``count`` 条消息（默认 12 条，落在 10–15 条区间）。走一条短连接调用
    OneBot 11 的 ``get_group_msg_history``（参数 ``group_id``、``count``）；服务端不支持、超时、
    鉴权失败、应答格式不对等任何异常都静默返回空列表——历史只是给群会话补初始上下文的附属品，
    绝不阻塞启动，也不影响当前消息。返回原始 OneBot 消息字典列表（按时间从早到晚，最多 ``count`` 条）；
    调用方用 ``history_event`` 转成事件。内部委托给严格版 ``fetch_group_history``，只是把异常吞掉。
    """
    try:
        return fetch_group_history(group_id, count, url=url, token=token, timeout=timeout)
    except Exception:
        return []


def send_message(target: Any, text: Any = None, *, segments: Any = None, path: Path | None = None) -> dict[str, Any]:
    """Post one message to a QQ group or a private chat and note it in ``last_sent.json``.

    中文：主会话向 QQ 发一条消息（同步函数）。``target`` 见 ``resolve_target``；群消息返回
    ``{"ok": True, "group_id", "message_id"}``，私信返回 ``{"ok": True, "user_id", "message_id"}``。
    配置只取自环境变量 ``QQ_ONEBOT_URL`` / ``QQ_ONEBOT_TOKEN`` / ``QQ_ALLOWED_GROUPS``。
    校验顺序固定，任何一项不过都在建立连接之前拒绝（ValueError）：目标写得不对 -> 群不在白名单
    （白名单为空或 ``*`` 时不拦截；私信不看群白名单）-> 正文为空；缺少配置同样拒绝。
    服务端未确认送达时抛 SendError，此时不写 last_sent.json。发送成功后把这条消息的可读摘要
    原子写入 ``<path or LAST_SENT_PATH>``：群消息以群号为键（15 分钟活跃窗口据此生效），
    私信以 ``private:<QQ号>`` 为键。
    """
    url = os.environ.get(URL_ENV, "").strip()
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not url or not token:
        raise ValueError(f"cannot send to QQ: {URL_ENV} and {TOKEN_ENV} must both be set")
    kind, target_id = resolve_target(target)
    if kind == "group":
        allowed = group_whitelist(os.environ.get(GROUPS_ENV))
        if allowed is not None and target_id not in allowed:
            raise ValueError(f"group {target_id} is not in {GROUPS_ENV}: only whitelisted groups may be written")
    message = build_message(text, segments)
    action, key = ("send_group_msg", "group_id") if kind == "group" else ("send_private_msg", "user_id")
    frame = run_blocking(_send_frame(url, token, action, {key: target_id, "message": message}))
    if frame.get("status") != "ok":
        # 只带状态码和服务端的 wording（截断），应答里不会有凭据。
        raise SendError(f"{action} failed: status={frame.get('status')} retcode={frame.get('retcode')} "
                        f"wording={str(frame.get('wording') or '')[:200]}")
    data = frame.get("data") if isinstance(frame.get("data"), dict) else {}
    # 记录的是这条消息的可读摘要（@ -> @<qq>，图片等 -> [图片]），与 watcher 读取的格式一致。
    record_sent(LAST_SENT_PATH if path is None else path, str(target_id) if kind == "group" else f"private:{target_id}",
                simple_text(message)[0])
    return {"ok": True, key: target_id, "message_id": data.get("message_id")}


def send_group_message(group_id: str, text: Any = None, *, segments: Any = None,
                       path: Path | None = None) -> dict[str, Any]:
    """Post one message to a whitelisted QQ group (``send_message`` with a group target).

    中文：向白名单内的 QQ 群发一条消息——即目标为群的 ``send_message``，发送成功后开启该群的
    15 分钟活跃窗口。
    """
    return send_message(f"group:{str(group_id).strip()}", text, segments=segments, path=path)


def send_private_message(user_id: str, text: Any = None, *, segments: Any = None,
                         path: Path | None = None) -> dict[str, Any]:
    """Post one message to a QQ private chat (``send_message`` with a private target).

    中文：向某个 QQ 号发一条私信——即目标为私聊的 ``send_message``。
    """
    return send_message(f"private:{str(user_id).strip()}", text, segments=segments, path=path)


class _Refused(Exception):
    """The server did not confirm ``get_login_info`` (closed the socket, never answered, or answered
    with a failure): the token is most likely wrong. Its text never carries the credential.

    中文：握手失败——连接被关、超时无应答或 status 不是 ok，多半是 token 不对；错误文本不含凭据。
    """


class _RefusedNotice:
    """A queue marker (not an OneBot frame): one ``error`` event telling the main session the QQ
    connection is refused. Queued once per daemon run, not once per retry.

    中文：队列里的标记项（不是 OneBot 帧）：一条 error 事件，告知主会话 QQ 连接被拒。
    每次 daemon 运行只送一次，而不是每重试一次送一次。
    """

    event = {"source": "error", "text": "qq_onebot_refused", "priority": 0, "meta": {"channel": CHANNEL}}


class QQAdapter:
    """``next_event`` / ``present`` / ``close`` as ``tools.watchers`` documents them.

    中文：按 ``tools.watchers`` 约定实现 next_event / present / close 的 QQ 适配器。
    ``server_url`` / ``token`` 是 daemon 统一传入的 tohka 频道参数（后端地址和 MCP token），
    与 QQ 无关，这里故意不用：QQ 的地址和 token 只从环境变量（或下面带默认值的显式参数）取。
    ``connect`` / ``sleep`` 仅供测试注入。
    """

    kind = "qq"

    def __init__(self, server_url: str = "", token: str = "", *, url: str | None = None,
                 access_token: str | None = None, allowed_groups: Any = None,
                 connect: Any = None, sleep: Any = asyncio.sleep,
                 describe: Callable[[str], str | None] | None = None) -> None:
        del server_url, token  # another channel's URL and credential: never used here
        self.url = str(url if url is not None else os.environ.get(URL_ENV, "")).strip()
        self._token = str(access_token if access_token is not None else os.environ.get(TOKEN_ENV, "")).strip()
        if not self.url:
            raise ValueError(f"the qq watcher needs {URL_ENV} in its environment")
        if not self._token:
            raise ValueError(f"the qq watcher needs {TOKEN_ENV} in its environment")
        # 白名单为空或 * 表示不限制群号（_groups 为 None）；只有显式传入空的群列表才算配错。
        self._groups: set[int] | None = (group_whitelist(os.environ.get(GROUPS_ENV)) if allowed_groups is None
                                         else parse_groups(allowed_groups))
        if self._groups is not None and not self._groups:
            raise ValueError(f"the qq watcher needs at least one group in {GROUPS_ENV}: an empty list listens to nothing")
        self._connect = connect
        self._sleep = sleep
        # 独立看图：describe 可注入（测试替换）；None 时第一次需要看图才按环境配置懒加载 VisionClient。
        self._describe = describe
        self._vision: vision.VisionClient | None = None
        self._queue: asyncio.Queue = asyncio.Queue()
        self._ws = None
        self._task: asyncio.Task | None = None
        self._closed = False
        self._refused_reported = False
        self._self_id = 0
        self.bot_name = ""
        self.connected = False
        self.reconnects = 0

    # ── connection ─────────────────────────────────────────────────────────────
    def start(self) -> None:
        """启动后台读循环（重复调用无效果）。"""
        if self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._read_loop())

    async def _connect_once(self) -> Any:
        """建立一条连接（10 秒握手超时、20 秒 ping 保活、不走代理：OneBot 服务端在本地网络）。
        websockets 延迟导入，缺依赖时才在这里报错。"""
        if self._connect is not None:
            return await self._connect()
        import websockets
        return await websockets.connect(self.url, additional_headers={"Authorization": f"Bearer {self._token}"},
                                        open_timeout=10.0, ping_interval=20.0, ping_timeout=20.0,
                                        close_timeout=3.0, proxy=None)

    async def _handshake(self, ws: Any) -> None:
        """Ask ``get_login_info`` and wait for its answer: that confirms the token and gives the bot's
        own account number. Frames that arrive ahead of the answer are kept, not lost.

        中文：连接后调用 get_login_info 并等它的应答——既确认鉴权，也拿到机器人自己的账号。
        应答之前到达的事件帧先放进队列，不丢。连接在握手完成前被关（服务端拒绝 token 时常见）、
        超时无应答、或应答 status 不是 ok，都算 _Refused。
        """
        echo = "watcher-login"
        try:
            await ws.send(json.dumps({"action": "get_login_info", "echo": echo}))
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=HANDSHAKE_TIMEOUT_S)
                frame = _json_frame(raw)
                if frame is None:
                    continue
                if frame.get("echo") != echo:
                    self._queue.put_nowait(frame)
                    continue
                data = frame.get("data")
                if frame.get("status") != "ok" or not isinstance(data, dict):
                    raise _Refused("login info refused")
                self._self_id = int(data.get("user_id") or 0)
                self.bot_name = str(data.get("nickname") or "")
                return
        except TimeoutError:
            raise _Refused("handshake timeout") from None
        except asyncio.CancelledError:
            raise
        except _Refused:
            raise
        except Exception as exc:
            raise _Refused(type(exc).__name__) from None

    async def _read_loop(self) -> None:
        """后台读循环：连接、握手、把收到的帧放进队列；断线后按退避重连，直到 close()。

        握手成功才算已连接（connected = True，退避计数归零）。握手被拒（token 多半不对）时
        等 AUTH_RETRY_S 再试，避免拿着错误的 token 高频重连，并向队列送一条 error 事件（只送一次）。
        """
        retry = 0
        while not self._closed:
            refused = False
            try:
                ws_context = await self._connect_once()
                async with ws_context as ws:
                    self._ws = ws
                    # 握手失败统一转成 _Refused：读循环据此走“鉴权被拒”的长退避，而不是普通的断线重连。
                    try:
                        await self._handshake(ws)
                    except _Refused:
                        refused = True
                        raise
                    self.connected = True
                    retry = 0
                    async for raw in ws:  # ends by itself when the server closes the socket
                        frame = _json_frame(raw)
                        if frame is not None:
                            self._queue.put_nowait(frame)
            except asyncio.CancelledError:
                raise
            except Exception:
                pass  # counted below like a clean close: which error does not matter, the reconnect does
            if self._closed:
                break
            # 无论断线还是出错都先退避再重连：服务端反复立刻断开时，这里不会变成高频重连。
            self._ws = None
            self.connected = False
            self.reconnects += 1
            if refused:
                if not self._refused_reported:
                    self._refused_reported = True
                    self._queue.put_nowait(_RefusedNotice())
                await self._sleep(AUTH_RETRY_S)
            else:
                await self._sleep(BACKOFF_S[min(retry, len(BACKOFF_S) - 1)])
                retry += 1
        self._ws = None
        self.connected = False

    async def close(self) -> None:
        """停止读循环并等待其结束；之后不再重连。"""
        self._closed = True
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    def fetch_recent_group_history(self, group_id: Any, count: int = HISTORY_COUNT) -> list[dict[str, Any]]:
        """只读拉取该群最近消息（用本适配器的 url / token）；任何失败静默返回空列表，绝不抛出。"""
        return fetch_recent_group_history(group_id, count, url=self.url, token=self._token)

    # ── events ─────────────────────────────────────────────────────────────────
    def _vision_describe(self) -> Callable[[str], str | None] | None:
        """返回独立看图的 describe 函数；未启用或配置不齐时返回 None（保留 ``[图片]``）。

        中文：优先用构造时注入的 describe（测试替换）；否则第一次需要看图时按环境变量
        （``QQ_VISION_ENABLED`` 默认开启、复用反射层端点、``QQ_VISION_MODEL`` 可覆盖）构造
        ``VisionClient`` 并缓存，LRU 缓存随之跨消息复用（默认持久化到
        ``<HERMES_HOME>/watchers/qq/vision_cache.json``，跨重启仍可命中）；配置不齐返回 None，
        下次图片消息再试。
        """
        if self._describe is not None:
            return self._describe
        if self._vision is None:
            self._vision = vision.client_from_env()
        return self._vision.describe if self._vision is not None else None

    async def _enrich_images(self, event: dict[str, Any]) -> dict[str, Any]:
        """在事件进入历史 / 防抖 / 反射层之前，把 ``[图片]`` 替换为 ``[图片: 描述]``（仍是纯文本）。

        中文：只处理 source="chat" 且 meta.images 非空的事件；在工作线程里发独立无上下文视觉请求，
        总预算 ``ENRICH_TIMEOUT_S``（10 秒）；超时、异常、描述为空都静默返回原事件（保留 ``[图片]``），
        绝不阻塞或打断消息主流程。
        """
        raw_meta = event.get("meta")
        meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
        images = meta.get("images")
        if event.get("source") != "chat" or not isinstance(images, list) or not images:
            return event
        describe = self._vision_describe()
        if describe is None:
            return event
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(vision.enrich_event, event, describe),
                timeout=vision.ENRICH_TIMEOUT_S,
            )
        except Exception:  # noqa: BLE001 —— 看图只是增强项，任何失败都按原消息继续
            return event

    async def next_event(self) -> dict[str, Any]:
        """The next whitelisted group message as ``{"source", "text", "priority", "meta"}``, or the
        one ``error`` event when the server refuses the connection.

        中文：阻塞到队列里有可上报的事件再返回。白名单外、非群消息、自己发的帧在这里被
        normalize_event 过滤掉并跳过，继续等下一帧；带图片的聊天消息在返回前补看图描述，
        事件文本仍是纯文本。
        """
        while True:
            item = await self._queue.get()
            if isinstance(item, _RefusedNotice):
                return dict(item.event)
            event = normalize_event(item, self._self_id, self._groups)
            if event is not None:
                return await self._enrich_images(event)

    # ── speaking ────────────────────────────────────────────────────────────────
    async def present(self, reply: dict[str, Any], *, pet: bool = False) -> bool:
        """Never speaks: a silent no-op that answers False, whatever the reflex layer produced.

        中文：QQ 群里反射层绝不发言。无论反射层给出什么应答，这里都不发送任何东西，恒返回 False。
        群里发消息只有主会话通过 ``send_group_message``（watcher 工具的 action="send"）发起。
        """
        return False

    async def hold(self, active: bool) -> bool:
        """QQ 频道没有“思考中”姿势：接受调用，什么都不做。"""
        return True


Adapter = QQAdapter
