"""The QQ channel of the watchers (``tools/watchers/qq.py``) and how the reflex layer routes a group
message.

The OneBot server here is a stand-in on loopback: it checks the ``Authorization`` header, answers
``get_login_info``, pushes whatever the test injects and records every API frame a client sends,
so "the watcher never speaks in the group" is checked against the socket, not a mock.
"""

import asyncio
import json
from typing import Any

import pytest

from tools.watchers import qq, reflex
from tools.watchers.daemon import WatcherDaemon
from tools.watchers.spool import read_events

_TOKEN = "qq-test-token-0000"
_BOT = 10001
_GROUP = 20001
_OTHER_GROUP = 20002


async def _until(predicate, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached in time"
        await asyncio.sleep(0.02)


class FakeOneBot:
    """An OneBot 11 WebSocket server: one bearer token, ``get_login_info`` answered, events pushed on
    request, every other API frame only recorded (nothing is ever sent to a group)."""

    def __init__(self, token: str = "") -> None:
        self.token = token
        self.api: list[dict] = []
        self.clients: set = set()
        self.headers: list[str] = []
        self.refusals = 0
        self.port = 0
        self._stopping = asyncio.Event()
        self._server = None

    async def _handler(self, websocket) -> None:
        supplied = websocket.request.headers.get("Authorization", "")
        if self.token and supplied != f"Bearer {self.token}":
            self.refusals += 1
            await websocket.close(code=1002, reason="Unauthorized")
            return
        self.headers.append(supplied)
        self.clients.add(websocket)
        try:
            async for raw in websocket:
                frame = json.loads(raw)
                self.api.append(frame)
                if frame.get("action") == "get_login_info":
                    await websocket.send(json.dumps({"status": "ok", "retcode": 0, "echo": frame.get("echo"),
                                                     "data": {"user_id": _BOT, "nickname": "TohkaBot"}}))
        except Exception:
            pass
        finally:
            self.clients.discard(websocket)

    async def start(self) -> None:
        """Serve until ``stop``; the port is set as soon as the socket is open."""
        from websockets.asyncio.server import serve

        async with serve(self._handler, "127.0.0.1", 0) as server:
            self._server = server
            self.port = next(iter(server.sockets)).getsockname()[1]
            await self._stopping.wait()

    async def up(self) -> "FakeOneBot":
        """Serve in the background of the test's own loop."""
        self._task = asyncio.get_running_loop().create_task(self.start())
        while not self.port:
            await asyncio.sleep(0.01)
        return self

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}"

    async def push(self, **frame) -> None:
        """One OneBot event frame to every connected client."""
        for websocket in list(self.clients):
            await websocket.send(json.dumps(frame, ensure_ascii=False))

    async def drop(self) -> None:
        """Close every client the way a restarting server does."""
        for websocket in list(self.clients):
            await websocket.close(code=1012, reason="restart")

    async def stop(self) -> None:
        self._stopping.set()
        await self._task


def _group_frame(text: Any = "在吗", *, group: int = _GROUP, user: int = 7, card: str = "", nickname: str = "小明",
                 self_id: int = _BOT, **extra) -> dict:
    """A group message frame in the segment-array format."""
    return {"post_type": "message", "message_type": "group", "sub_type": "normal", "self_id": self_id,
            "group_id": group, "user_id": user, "message_id": 5000 + user,
            "message": [{"type": "text", "data": {"text": text}}],
            "sender": {"user_id": user, "nickname": nickname, "card": card}, **extra}


# ── pure functions ─────────────────────────────────────────────────────────────
def test_the_whitelist_reads_comma_separated_numbers_and_skips_the_rest():
    assert qq.parse_groups("123456789") == {123456789}
    assert qq.parse_groups(" 1, 2,3 ,abc, 4 ") == {1, 2, 3, 4}
    assert qq.parse_groups("") == set() and qq.parse_groups(None) == set()


def test_the_text_comes_from_cq_codes_or_segments_and_a_mention_of_the_bot_is_marked():
    text, mentions = qq.simple_text("你好[CQ:at,qq=123] 看&#91;这个&#93;[CQ:image,file=a.jpg]", self_id=_BOT)
    assert (text, mentions) == ("你好@123 看[这个][图片]", False)
    text, mentions = qq.simple_text("[CQ:at,qq=10001,subType=all] 出来", self_id=_BOT)
    assert (text, mentions) == ("@我 出来", True)
    text, mentions = qq.simple_text([{"type": "at", "data": {"qq": "10001"}}, {"type": "reply", "data": {"id": "9"}},
                                     {"type": "text", "data": {"text": "  多少\n钱 "}}, {"type": "face", "data": {"id": "1"}}],
                                    self_id=_BOT)
    assert (text, mentions) == ("@我 多少 钱 [表情]", True)
    assert qq.simple_text("x" * 5000)[0] == "x" * qq.TEXT_LIMIT


def test_only_whitelisted_group_messages_from_other_people_become_events():
    allowed = {_GROUP}
    event = qq.normalize_event(_group_frame("十香在吗", card="群名片"), _BOT, allowed)
    assert event["source"] == "chat" and event["text"] == "十香在吗" and event["priority"] == 100
    assert event["meta"] == {"channel": "qq_group", "group_id": _GROUP, "user_id": 7, "sender_name": "群名片",
                             "message_id": 5007, "mentions_bot": False}
    assert qq.normalize_event(_group_frame(nickname="昵称"), _BOT, allowed)["meta"]["sender_name"] == "昵称"
    assert qq.normalize_event(_group_frame(user=7, nickname="", card=""), _BOT, allowed)["meta"]["sender_name"] == "7"
    assert qq.normalize_event(_group_frame("x", group=_OTHER_GROUP), _BOT, allowed) is None, "another group"
    assert qq.normalize_event(_group_frame("x", user=_BOT), _BOT, allowed) is None, "the bot's own message"
    assert qq.normalize_event({"post_type": "meta_event", "meta_event_type": "heartbeat", "status": {}}, _BOT, allowed) is None
    assert qq.normalize_event({"post_type": "message", "message_type": "private", "user_id": 7, "message": "hi",
                               "sender": {"nickname": "n"}}, _BOT, allowed) is None, "a private message"
    assert qq.normalize_event({"post_type": "message_sent", "message_type": "group", "group_id": _GROUP,
                               "user_id": _BOT, "message": "me"}, _BOT, allowed) is None, "an echo of the bot"
    picture = {**_group_frame(), "message": [{"type": "image", "data": {}}]}
    assert qq.normalize_event(picture, _BOT, allowed)["text"] == "[图片]"
    assert qq.normalize_event("not a frame", _BOT, allowed) is None


def test_the_adapter_needs_its_own_url_token_and_whitelist(monkeypatch):
    for name in ("QQ_ONEBOT_URL", "QQ_ONEBOT_TOKEN", "QQ_ALLOWED_GROUPS"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="QQ_ONEBOT_URL"):
        qq.QQAdapter()
    monkeypatch.setenv("QQ_ONEBOT_URL", "ws://127.0.0.1:1")
    with pytest.raises(ValueError, match="QQ_ONEBOT_TOKEN"):
        qq.QQAdapter()
    monkeypatch.setenv("QQ_ONEBOT_TOKEN", _TOKEN)
    with pytest.raises(ValueError, match="QQ_ALLOWED_GROUPS"):
        qq.QQAdapter()  # an empty whitelist listens to nothing: refuse rather than connect for no events
    monkeypatch.setenv("QQ_ALLOWED_GROUPS", "1,2")
    adapter = qq.QQAdapter("http://the-tohka-backend:8000", token="the-tohka-mcp-token")
    assert (adapter.url, adapter._groups) == ("ws://127.0.0.1:1", {1, 2})
    assert adapter._token == _TOKEN, "the daemon's tohka token is never borrowed as the QQ token"
    assert qq.Adapter is qq.QQAdapter and qq.AVAILABLE is True


# ── the adapter over a real socket ─────────────────────────────────────────────
@pytest.mark.asyncio
async def test_the_adapter_listens_with_the_bearer_token_and_never_speaks():
    bot = await FakeOneBot(token=_TOKEN).up()
    adapter = qq.QQAdapter(url=bot.url, access_token=_TOKEN, allowed_groups={_GROUP})
    try:
        adapter.start()
        await _until(lambda: adapter.connected)
        assert bot.headers == [f"Bearer {_TOKEN}"] and (adapter._self_id, adapter.bot_name) == (_BOT, "TohkaBot")
        # 心跳、白名单外的群、机器人自己的消息都不会成为事件；白名单内的群消息带着发送者信息返回。
        await bot.push(post_type="meta_event", meta_event_type="heartbeat", self_id=_BOT, status={})
        await bot.push(**_group_frame("别的群", group=_OTHER_GROUP))
        await bot.push(**_group_frame("我自己", user=_BOT))
        await bot.push(**_group_frame("@我 在吗", user=8, card="小红"))
        event = await asyncio.wait_for(adapter.next_event(), 5)
        assert (event["text"], event["meta"]["sender_name"], event["meta"]["user_id"]) == ("@我 在吗", "小红", 8)
        assert event["meta"]["mentions_bot"] is False, "only an @ of the bot itself counts as a mention"

        # 反射层的应答交到这里什么也不会发生：不发送任何帧，返回 False。
        assert await adapter.present({"ja": "なんだ？", "zh": "怎么了？", "expr": "にこ"}) is False
        assert await adapter.present({"ja": "なんだ？"}, pet=True) is False
        assert await adapter.hold(False) is True
        await asyncio.sleep(0.1)
        assert [frame.get("action") for frame in bot.api] == ["get_login_info"], "the socket only ever carried the login check"
    finally:
        await adapter.close()
        await bot.stop()


@pytest.mark.asyncio
async def test_a_refused_token_is_reported_once_and_not_retried_in_a_tight_loop():
    delays = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    bot = await FakeOneBot(token=_TOKEN).up()
    adapter = qq.QQAdapter(url=bot.url, access_token="wrong-token", allowed_groups={_GROUP}, sleep=fake_sleep)
    try:
        adapter.start()
        event = await asyncio.wait_for(adapter.next_event(), 10)
        assert (event["source"], event["text"]) == ("error", "qq_onebot_refused")
        await _until(lambda: adapter.reconnects >= 3 and len(delays) >= 3)
        assert delays[:3] == [qq.AUTH_RETRY_S] * 3, "a refused token waits a minute between attempts"
        assert adapter.connected is False and _TOKEN not in json.dumps(bot.api)
        assert adapter._refused_reported is True, "the main session is told once, not once per retry"
    finally:
        await adapter.close()
        await bot.stop()


@pytest.mark.asyncio
async def test_the_adapter_reconnects_after_the_server_drops_it():
    delays = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    bot = await FakeOneBot(token=_TOKEN).up()
    adapter = qq.QQAdapter(url=bot.url, access_token=_TOKEN, allowed_groups={_GROUP}, sleep=fake_sleep)
    try:
        adapter.start()
        await _until(lambda: adapter.connected)
        await bot.drop()
        await _until(lambda: adapter.reconnects == 1 and adapter.connected)
        assert delays == [qq.BACKOFF_S[0]] and len(bot.headers) == 2, "a drop costs one backoff step and a new handshake"
        await bot.push(**_group_frame("重连之后", user=9))
        event = await asyncio.wait_for(adapter.next_event(), 5)
        assert event["text"] == "重连之后"
    finally:
        await adapter.close()
        await bot.stop()


# ── the reflex layer: a group message is ignored or escalated, never answered ───
def _group_event(text="有人打游戏吗", **meta):
    return {"source": "chat", "text": text, "priority": 100,
            "meta": {"channel": "qq_group", "group_id": _GROUP, "user_id": 7, "sender_name": "小明",
                     "message_id": 5007, "mentions_bot": False, **meta}}


class _Calls:
    def __init__(self, *answers: object, error: Exception | None = None) -> None:
        self.answers = list(answers)
        self.error = error
        self.requests: list[list[dict]] = []

    def __call__(self, messages: list[dict], **_: object) -> dict:
        self.requests.append(messages)
        if self.error is not None:
            raise self.error
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        assert isinstance(answer, dict)
        return answer


def test_group_chatter_between_other_members_is_ignored():
    calls = _Calls({"act": "ignore"})
    assert reflex.decide(_group_event("哈哈哈哈"), [], complete=calls) == {"route": "ignore"}
    assert len(calls.requests) == 1
    sent = calls.requests[0][-1]["content"]
    assert "哈哈哈哈" in sent and "小明" in sent and "绝不替十香在群里发言" in sent
    assert "特别注意" not in sent, "十香没有刚发言时，不提“她发起了对话”的规则"
    assert "简体中文" in sent, "上报的 intent 和 context 被要求用简体中文"


def test_a_group_message_worth_attention_escalates_with_the_speaker_and_the_raw_line():
    calls = _Calls({"act": "escalate", "intent": "有人问十香今晚播不播", "context": "群里在聊直播", "cue": ""})
    choice = reflex.decide(_group_event("十香今晚播吗"), [], complete=calls)
    assert choice["route"] == "escalate" and choice["intent"] == "QQ群 小明：有人问十香今晚播不播"
    assert choice["context"] == "群里在聊直播"


def test_a_mention_of_the_bot_escalates_without_a_model_call():
    calls = _Calls()
    choice = reflex.decide(_group_event("@我 在吗", mentions_bot=True), [], complete=calls)
    assert choice["route"] == "escalate" and choice["intent"] == "QQ群里 小明 @了十香：@我 在吗"
    assert calls.requests == [], "being addressed is never a question for the small model"


@pytest.mark.parametrize("answer", [{"ja": "なんだ？", "zh": "怎么了？"}, {"act": "reflex", "ja": "x"}, {}, {"act": "escalate"}])
def test_whatever_the_model_answers_a_group_message_never_becomes_a_reflex_reply(answer):
    choice = reflex.decide(_group_event("随便聊聊"), [], complete=_Calls(answer))
    assert choice["route"] == "escalate" and "小明" in choice["intent"] and "随便聊聊" in choice["intent"]


def test_a_failed_call_escalates_the_line_as_it_was_said():
    # 调用失败时一律上报：群里有人说话而没人处理，比多报一条更糟。
    choice = reflex.decide(_group_event("十香在吗"), [], complete=_Calls(error=reflex.ReflexError("HTTP 500")))
    assert choice["route"] == "escalate" and choice["intent"] == "QQ群 小明 说：十香在吗"
    assert "未经小模型判定" in choice["context"]


def test_a_chat_event_from_another_channel_keeps_the_usual_routing():
    calls = _Calls({"ja": "おや？", "zh": "哦呀？", "expr": "にこ"})
    choice = reflex.decide({"source": "chat", "text": "嗯", "priority": 100, "meta": {}}, [], complete=calls)
    assert choice["route"] == "reflex", "the QQ rule is keyed on the channel marker, not on the source name"


# ── a conversation Tohka herself started: replies to her go up, off-topic chatter still does not ──
def _write_last_sent(path, records: dict) -> None:
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")


def test_a_group_message_carries_tohkas_own_recent_line_inside_the_fifteen_minute_window(tmp_path, monkeypatch):
    # 十香 2 分钟前在群里发过言：同一群的消息带上 recent_self_msg；别的群、超过 15 分钟、文件损坏都不带。
    path = tmp_path / "last_sent.json"
    monkeypatch.setattr(qq, "LAST_SENT_PATH", path)
    now = 1_800_000_000.0
    _write_last_sent(path, {str(_GROUP): {"ts": now - 150, "text": "还没睡，有人在吗"}, "99": {"ts": now - 5, "text": "x"}})
    meta = qq.normalize_event(_group_frame("在的在的", user=8), _BOT, {_GROUP}, now=now)["meta"]
    assert meta["recent_self_msg"] == {"text": "还没睡，有人在吗", "minutes_ago": 2}
    assert "recent_self_msg" not in qq.normalize_event(_group_frame("在的", group=_OTHER_GROUP), _BOT, {_OTHER_GROUP}, now=now)["meta"]
    assert "recent_self_msg" not in qq.normalize_event(_group_frame("在的"), _BOT, {_GROUP}, now=now + qq.SELF_ACTIVE_WINDOW_S)["meta"]
    assert "recent_self_msg" in qq.normalize_event(_group_frame("在的"), _BOT, {_GROUP}, now=now - 60 + 1)["meta"], "a small clock skew counts as just sent"
    for broken in (None, "{not json", json.dumps([1, 2]), json.dumps({str(_GROUP): "oops"}), json.dumps({str(_GROUP): {"ts": "x"}})):
        if broken is None:
            path.unlink()
        else:
            path.write_text(broken, encoding="utf-8")
        event = qq.normalize_event(_group_frame("在的"), _BOT, {_GROUP}, now=now)
        assert event is not None and "recent_self_msg" not in event["meta"], "a broken record never costs a group message"


def test_a_reply_to_tohkas_own_recent_line_is_escalated_as_a_reply_to_her():
    # 十香刚发起的对话里，群友的接话上报：提示词写明她刚说过什么、要求接话一律上报，并要求 intent / context 用简体中文。
    calls = _Calls({"act": "escalate", "intent": "回应十香刚才的招呼，说自己还没睡", "context": "十香刚在群里问了有没有人", "cue": ""})
    event = _group_event("还没睡，在的", recent_self_msg={"text": "还没睡，有人在吗", "minutes_ago": 3})
    choice = reflex.decide(event, [], complete=calls)
    assert choice["route"] == "escalate" and choice["intent"] == "QQ群 小明：回应十香刚才的招呼，说自己还没睡"
    sent = calls.requests[0][-1]["content"]
    assert "「还没睡，有人在吗」" in sent and "大约 3 分钟" in sent, "the model is told what Tohka said and when"
    assert "都必须上报" in sent and "简体中文" in sent
    # 小模型调用失败时也照常上报，并在 context 里点明这句话多半是在回应十香。
    fallback = reflex.decide(event, [], complete=_Calls(error=reflex.ReflexError("HTTP 500")))
    assert fallback["route"] == "escalate" and "还没睡，有人在吗" in fallback["context"]


def test_without_a_recent_line_or_once_the_topic_moved_on_the_usual_decision_stands():
    # 平时：没带 recent_self_msg，提示词里没有“接话一律上报”的规则，小模型答 ignore 就忽略。
    calls = _Calls({"act": "ignore"})
    assert reflex.decide(_group_event("哈哈哈哈"), [], complete=calls) == {"route": "ignore"}
    assert "特别注意" not in calls.requests[0][-1]["content"]
    # 十香刚发过言，但小模型判定话题已明显偏离：它的 ignore 仍然生效。
    drifted = _group_event("今晚开黑吗", recent_self_msg={"text": "还没睡，有人在吗", "minutes_ago": 0})
    assert reflex.decide(drifted, [], complete=_Calls({"act": "ignore"})) == {"route": "ignore"}
    # 不足一分钟写成“不到 1 分钟前”；标记内容为空时按平时规则。
    sent = _Calls({"act": "ignore"})
    reflex.decide(drifted, [], complete=sent)
    assert "不到 1 分钟" in sent.requests[0][-1]["content"]
    empty = _group_event("x", recent_self_msg={"text": "", "minutes_ago": 1})
    calls = _Calls({"act": "ignore"})
    reflex.decide(empty, [], complete=calls)
    assert "特别注意" not in calls.requests[0][-1]["content"]


# ── the daemon ─────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_the_daemon_drops_an_ignored_group_message_and_spools_an_escalated_one(tmp_path):
    class Adapter:
        kind = "qq"

        def __init__(self) -> None:
            self.presented = []

        async def present(self, reply, *, pet=False) -> bool:
            self.presented.append(reply)
            return True

    adapter = Adapter()
    decisions = [{"route": "ignore"}, {"route": "escalate", "intent": "QQ群 小明：问十香在不在", "context": "", "cue": ""}]
    daemon = WatcherDaemon(kind="qq", directory=tmp_path, adapter=adapter,
                           decide=lambda event, recent: decisions.pop(0))
    event = _group_event("十香在吗")
    assert await daemon.handle(event) == "ignored"
    assert daemon.counters["ignored"] == 1 and daemon.counters["escalate"] == 0
    assert await daemon.handle(event) == "escalate"
    assert daemon.counters["escalate"] == 1 and adapter.presented == [], "nothing is shown on the channel either way"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 1, "the ignored line woke nobody"
    assert (records[0]["intent"], records[0]["raw"]) == ("QQ群 小明：问十香在不在", "十香在吗")
