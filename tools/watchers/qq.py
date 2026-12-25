"""The QQ channel: group messages over an OneBot 11 WebSocket (``QQ_ONEBOT_URL``).

One long-lived connection to the OneBot server (NapCat / Lagrange / go-cqhttp). The bearer
token goes in the ``Authorization`` header and comes from ``QQ_ONEBOT_TOKEN``; the group
whitelist comes from ``QQ_ALLOWED_GROUPS`` (comma separated). Nothing about this channel is
ever passed on a command line.

Only whitelisted group messages become events. Everything else a OneBot server pushes —
heartbeats and other ``meta_event`` frames, private messages, the group's own noise, the
bot's own messages — is dropped at the door. An event is ``{"source": "chat", "text", ...}``
with ``meta.channel == "qq_group"`` plus ``group_id`` / ``user_id`` / ``sender_name`` /
``message_id`` / ``mentions_bot``; ``reflex.decide`` reads that channel marker and lets a group
message end only two ways: ignored (ordinary chatter between other members) or escalated to
the main session with the speaker's name. When Tohka herself posted in the group within
``SELF_ACTIVE_WINDOW_S`` (``scripts/qq_send.py`` notes it in ``last_sent.json``), the event also
carries ``meta.recent_self_msg``, so a member's reply to her is escalated instead of dropped as chatter.

This adapter never speaks. It has no code that sends a group message: ``present`` is a silent
no-op, so whatever the reflex layer answers, nothing reaches the QQ group from here. Whether
and what Tohka says in the group is the main session's decision alone.

【中文说明】
职责：QQ 频道适配器，通过一条 OneBot 11 WebSocket 长连接（``QQ_ONEBOT_URL``）接收群消息。
- 鉴权 token 取自 ``QQ_ONEBOT_TOKEN``，放在 Authorization 头里；群白名单取自 ``QQ_ALLOWED_GROUPS``
  （逗号分隔）。命令行上不传任何凭据。
- 只有白名单内群的消息会成为事件；其余帧（心跳等 meta_event、私聊、白名单外的群、机器人
  自己发的消息）在入口处直接丢弃。
- 事件格式：``{"source": "chat", "text": 纯文本, "priority", "meta": {...}}``，meta 里带
  ``channel="qq_group"`` 以及 group_id / user_id / sender_name / message_id / mentions_bot。
  ``reflex.decide`` 按 channel 识别群聊，只允许两种结果：忽略（群友之间的闲聊）或上报主会话
  （附发送者名字）。
- 十香 15 分钟内刚在这个群主动发过言时（``scripts/qq_send.py`` 记在 ``watchers/qq/last_sent.json``），
  meta 里再带 ``recent_self_msg``（那句话和距今几分钟），反射层据此把群友的接话上报而不是忽略。
- 本适配器绝不发言：没有任何向 QQ 群发送消息的代码，``present`` 是静默 no-op。反射层即使给出
  应答，也不会经这里发进群；发不发、发什么，完全由主会话决定。
- 连接后先调用一次只读的 ``get_login_info``：既确认鉴权通过，也拿到机器人自己的账号号
  （用来过滤自己发的消息）。被拒绝时退避 60 秒再试，并向 daemon 送一条 error 事件，只送一次。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

# 有适配器了：watcher(kind="qq") 可以启动。
AVAILABLE = True

# 事件 meta 里的频道标记 / 三个环境变量名。
CHANNEL = "qq_group"
URL_ENV = "QQ_ONEBOT_URL"
TOKEN_ENV = "QQ_ONEBOT_TOKEN"
GROUPS_ENV = "QQ_ALLOWED_GROUPS"

# 十香最近主动发到各个群的那句话（scripts/qq_send.py 发送成功时写入，格式 {群号: {"ts", "text"}}）。
# 发送后这么久之内，同一个群里的发言都按“可能是在回应十香”来判定。
LAST_SENT_PATH = Path(os.environ.get("HERMES_HOME") or "/root/.hermes") / "watchers" / "qq" / "last_sent.json"
SELF_ACTIVE_WINDOW_S = 15 * 60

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


def normalize_event(frame: Any, self_id: int, allowed: set[int], *, now: float | None = None) -> dict[str, Any] | None:
    """One OneBot frame as an event for the daemon, or None when the channel must stay silent about
    it: not a group message, a group outside the whitelist, the bot's own message, or nothing
    readable in it.

    中文：把一帧 OneBot 数据转成 daemon 期望的事件字典；以下情况返回 None（静默忽略）：
    不是群消息（含心跳等 meta_event、私聊）、群不在白名单、机器人自己发的消息、没有可读文本。
    发送者昵称取群名片（card），没有则取昵称，再没有就用 QQ 号。
    十香 15 分钟内在这个群主动发过言时，meta 里多一个 ``recent_self_msg``（那句话和距今几分钟），
    reflex 据此把群友的接话上报而不是忽略；没有时 meta 保持原样。
    """
    if not isinstance(frame, dict) or frame.get("post_type") != "message" or frame.get("message_type") != "group":
        return None
    try:
        group_id = int(frame.get("group_id"))
        user_id = int(frame.get("user_id") or 0)
    except (TypeError, ValueError):
        return None
    if group_id not in allowed:
        return None
    bot_id = int(self_id or frame.get("self_id") or 0)
    if not bot_id or user_id == bot_id:
        return None  # 自己发的消息（含框架回显）不处理；拿不到机器人账号时宁可放过也不猜
    text, mentions = simple_text(frame.get("message"), bot_id)
    if not text:
        return None
    sender = frame.get("sender") if isinstance(frame.get("sender"), dict) else {}
    name = str(sender.get("card") or sender.get("nickname") or "").strip() or (str(user_id) if user_id else "群友")
    meta: dict[str, Any] = {"channel": CHANNEL, "group_id": group_id, "user_id": user_id, "sender_name": name[:64],
                            "message_id": frame.get("message_id"), "mentions_bot": mentions}
    recent_self = recent_self_message(group_id, now)
    if recent_self is not None:
        meta["recent_self_msg"] = recent_self
    return {"source": "chat", "text": text, "priority": 100, "meta": meta}


def _json_frame(raw: Any) -> dict[str, Any] | None:
    """A parsed JSON object frame, or None for anything else (binary frames, broken JSON, arrays)."""
    if not isinstance(raw, (str, bytes, bytearray)):
        return None
    try:
        frame = json.loads(raw)
    except ValueError:
        return None
    return frame if isinstance(frame, dict) else None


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
                 connect: Any = None, sleep: Any = asyncio.sleep) -> None:
        del server_url, token  # another channel's URL and credential: never used here
        self.url = str(url if url is not None else os.environ.get(URL_ENV, "")).strip()
        self._token = str(access_token if access_token is not None else os.environ.get(TOKEN_ENV, "")).strip()
        self._groups = parse_groups(os.environ.get(GROUPS_ENV, "")) if allowed_groups is None else parse_groups(allowed_groups)
        if not self.url:
            raise ValueError(f"the qq watcher needs {URL_ENV} in its environment")
        if not self._token:
            raise ValueError(f"the qq watcher needs {TOKEN_ENV} in its environment")
        if not self._groups:
            raise ValueError(f"the qq watcher needs at least one group in {GROUPS_ENV}: an empty whitelist listens to nothing")
        self._connect = connect
        self._sleep = sleep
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

    # ── events ─────────────────────────────────────────────────────────────────
    async def next_event(self) -> dict[str, Any]:
        """The next whitelisted group message as ``{"source", "text", "priority", "meta"}``, or the
        one ``error`` event when the server refuses the connection.

        中文：阻塞到队列里有可上报的事件再返回。白名单外、非群消息、自己发的帧在这里被
        normalize_event 过滤掉并跳过，继续等下一帧。
        """
        while True:
            item = await self._queue.get()
            if isinstance(item, _RefusedNotice):
                return dict(item.event)
            event = normalize_event(item, self._self_id, self._groups)
            if event is not None:
                return event

    # ── speaking ────────────────────────────────────────────────────────────────
    async def present(self, reply: dict[str, Any], *, pet: bool = False) -> bool:
        """Never speaks: a silent no-op that answers False, whatever the reflex layer produced.

        中文：QQ 群里反射层绝不发言。无论反射层给出什么应答，这里都不发送任何东西，恒返回 False；
        是否在群里说话、说什么，只由主会话决定。
        """
        return False

    async def hold(self, active: bool) -> bool:
        """QQ 频道没有“思考中”姿势：接受调用，什么都不做。"""
        return True


Adapter = QQAdapter
