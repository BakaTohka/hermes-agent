"""A watcher daemon's report, from its spool line to the turn it wakes (``watcher_event``).

The chain under test is the production one: ``tools/watchers/spool.py`` puts the event on
``process_registry.completion_queue`` -> ``_drain_gateway_watch_events`` keeps it ->
``_format_gateway_process_notification`` renders one ``[WATCHER <kind>] {...}`` line ->
``_drain_watch_notifications`` injects it into the session the daemon was started from.
"""

import json
import queue
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import pytest

from agent.completion_notices.rendering import format_process_notification, format_watcher_event
from gateway.config import Platform
from gateway.run import _drain_gateway_watch_events, _format_gateway_process_notification
from gateway.session import SessionSource
from gateway.session_completion_notes import noted_completion
from tests.gateway.test_background_process_notifications import _build_runner
from tools.watchers import spool

ROUTE = {"session_key": "agent:main:telegram:dm:123:42", "parent_session_id": "sess-9", "platform": "telegram",
         "chat_id": "123", "chat_type": "dm", "user_id": "7", "user_name": "koishi", "started_at": 5.0}


def _event(**overrides):
    event = spool.build_event({"event_id": "w-abc", "ts": 100.0, "kind": "ignored-field", "intent": "asks for the weather",
                               "context": "just greeted", "cue": "gaze camera"}, ROUTE, "tohka")
    event.update(overrides)
    return event


def test_the_wake_is_one_line_with_only_what_the_answer_needs():
    text = format_process_notification(_event(summary="must not appear", live_transcript="/private/x.log"))
    assert text is not None
    # tohka 上报输出纯 XML（不再套 JSON 字符串，也不出现 \" 转义）
    head, body = text.split("\n", 1)
    assert head == "[WATCHER tohka]" and body.startswith("<tohka_event")
    assert '\\"' not in text and "ASYNC" not in text and "transcript" not in text and "Dispatched" not in text
    root = ET.fromstring(body)
    assert root.attrib == {"intent": "asks for the weather", "context": "just greeted", "cue": "gaze camera"}
    no_extra = ET.fromstring(format_watcher_event(_event(cue="", context="")).split("\n", 1)[1])
    assert no_extra.attrib == {"intent": "asks for the weather"}
    assert format_watcher_event({"kind": "qq"}) == "[WATCHER qq] {}"
    # raw：用户说出口的原文，作为 <raw> 子节点原样送达；空值（没有用户原话的事件）不占位置。
    with_raw = format_watcher_event(_event(raw="  明天天气？\n怎么样 "))
    root = ET.fromstring(with_raw.split("\n", 1)[1])
    assert root.findtext("raw") == "明天天气？\n怎么样"
    assert '"raw"' not in format_watcher_event(_event(raw="   "))
    assert _format_gateway_process_notification(_event()) == text


def test_watch_event_is_rendered_as_pure_xml_without_json_escaping():
    """陪看事件（raw 为 <watch_event> XML）注入会话时是纯 XML：intent 作根属性，无 JSON/引号转义。"""
    raw = ('<watch_event trigger="auto" frame_id="f1"><scene>游戏画面</scene>'
           '<inspect_api>http://b/api/watch/frame/f1</inspect_api></watch_event>')
    event = _event(intent="watch: 桌宠 tohka_speak 搭话，Telegram 回 [SILENT]", context="", cue="", raw=raw)
    text = format_watcher_event(event)
    assert text.startswith("[WATCHER tohka]\n<watch_event ")
    assert '\\"' not in text and "{" not in text and "}" not in text
    root = ET.fromstring(text.split("\n", 1)[1])
    assert root.tag == "watch_event" and root.attrib["trigger"] == "auto"
    assert root.attrib["intent"] == "watch: 桌宠 tohka_speak 搭话，Telegram 回 [SILENT]"
    assert root.findtext("scene") == "游戏画面"
    assert root.findtext("inspect_api") == "http://b/api/watch/frame/f1"


def test_the_gateway_drain_keeps_a_watcher_event_and_leaves_delegations_to_their_own_watcher():
    completion_queue = queue.Queue()
    watcher_event, delegation = _event(), {"type": "async_delegation", "session_id": "d1"}
    completion_queue.put(watcher_event)
    completion_queue.put(delegation)
    assert _drain_gateway_watch_events(completion_queue) == [watcher_event]
    assert completion_queue.qsize() == 1 and completion_queue.get_nowait() is delegation


def test_spool_field_caps_bound_the_wake(tmp_path):
    spool.append_event(tmp_path, {"intent": "i" * 1000, "context": "c" * 1000, "cue": "u" * 1000, "raw": "话" * 2000})
    records, _ = spool.read_events(tmp_path / "events.jsonl", 0)
    assert [len(records[0][k]) for k in ("intent", "context", "cue", "raw")] == [300, 300, 120, 1000]
    event = spool.build_event(records[0], ROUTE, "tohka")
    assert len(format_watcher_event(event)) < 2300


def test_spool_drain_reads_each_line_once_and_skips_what_a_restart_too_old(tmp_path):
    (tmp_path / "watchers" / "tohka").mkdir(parents=True)
    spool.write_route(tmp_path / "watchers" / "tohka", ROUTE)
    outbox = []
    offsets = {}
    now = 1000.0
    # Written before this gateway started, and older than the boot window: not replayed.
    spool.append_event(tmp_path / "watchers" / "tohka", {"intent": "old"})
    path = tmp_path / "watchers" / "tohka" / "events.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    stale = json.loads(lines[0])
    stale["ts"] = 100.0
    path.write_text(json.dumps(stale) + "\n" + json.dumps({"event_id": "w-fresh", "ts": 990.0, "intent": "fresh"}) + "\n"
                    + '{"event_id": "w-part", "ts":', encoding="utf-8")
    assert spool.drain_watcher_events(tmp_path, offsets, outbox.append, boot_ts=900.0, now=now) == 1
    assert [e["intent"] for e in outbox] == ["fresh"], "only the line from this gateway's boot window"
    assert spool.drain_watcher_events(tmp_path, offsets, outbox.append, boot_ts=900.0, now=now) == 0, (
        "the partial last line stays for the writer to finish")
    with open(path, "a", encoding="utf-8") as f:
        f.write('995.0, "intent": "finished"}\n')
    assert spool.drain_watcher_events(tmp_path, offsets, outbox.append, boot_ts=900.0, now=now) == 1
    assert outbox[-1]["intent"] == "finished" and offsets


async def _wake_chain(monkeypatch, tmp_path, mode):
    import hermes_constants

    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    runner = _build_runner(monkeypatch, tmp_path, mode)
    adapter = runner.adapters[Platform.TELEGRAM]
    runner.session_store._entries[ROUTE["session_key"]] = SimpleNamespace(origin=SessionSource(
        platform=Platform.TELEGRAM, chat_id="123", chat_type="dm", thread_id="42", user_id="7", user_name="koishi"))
    directory = spool.state_dir(tmp_path, "tohka")
    spool.write_route(directory, ROUTE)
    spool.append_event(directory, {"intent": "asks for the weather", "context": "just greeted"})
    spool.append_event(directory, {"intent": "first"})

    runner._drain_watcher_spool(queue.Queue())  # a first pass on a queue nobody reads: the offset must hold
    completion_queue = queue.Queue()
    runner._drain_watcher_spool(completion_queue)
    assert completion_queue.qsize() == 0, "the line was read on the first pass and is not delivered twice"

    said = "明天天气怎么样，会不会下雨？"
    spool.append_event(directory, {"intent": "then asks for tomorrow", "context": "asking about the weather", "raw": said})
    runner._drain_watcher_spool(completion_queue)
    event = completion_queue.queue[0]
    assert event["type"] == "watcher_event" and event["event_id"].startswith("w-")
    assert (event["session_key"], event["session_id"], event["chat_id"], event["parent_session_id"]) == (
        ROUTE["session_key"], "watcher-tohka", "123", "sess-9")
    assert runner._completion_delivery_identity(event) == ("watcher_event", "watcher-tohka", event["event_id"]), (
        "without an identity the session authority refuses the event and the drain requeues it forever")
    await runner._drain_watch_notifications(completion_queue)
    adapter.handle_message.assert_awaited_once()
    wake = adapter.handle_message.await_args.args[0]
    assert wake.internal is True and wake.source.platform is Platform.TELEGRAM and wake.source.chat_id == "123"
    first_line = wake.text.splitlines()[0]
    assert first_line == "[WATCHER tohka]"
    body = wake.text.split("\n", 1)[1]
    root = ET.fromstring(body[:body.index("</tohka_event>") + len("</tohka_event>")])
    assert root.tag == "tohka_event" and root.attrib == {
        "intent": "then asks for tomorrow", "context": "asking about the weather"}
    assert root.findtext("raw") == said, "the main session gets the line itself, not a paraphrase"
    assert "ASYNC DELEGATION" not in wake.text and completion_queue.empty()


@pytest.mark.parametrize("mode", ["all", "concise", "off"])
@pytest.mark.asyncio
async def test_wake_chain_delivers_one_line_in_every_notification_mode(monkeypatch, tmp_path, mode):
    await _wake_chain(monkeypatch, tmp_path, mode)


@pytest.mark.asyncio
async def test_background_notifications_off_still_hides_a_process_watch(monkeypatch, tmp_path):
    runner = _build_runner(monkeypatch, tmp_path, "off")
    completion_queue = queue.Queue()
    completion_queue.put({"type": "watch_match", "event_id": "e", "session_id": "p", "session_key": "agent:main:telegram:dm:1:1"})
    await runner._drain_watch_notifications(completion_queue)
    runner.adapters[Platform.TELEGRAM].handle_message.assert_not_awaited()


def test_a_watcher_report_is_never_written_off_as_a_note(monkeypatch):
    import gateway.session_completion_notes as notes

    def row(kind):
        return {"payload": {"local_automation_v1": {"identity": json.dumps([kind, "watcher-tohka", "w-1"]),
                                                   "owner": "o", "route": "r", "text": "t", "display_text": "d"}}}

    assert noted_completion(row("watch_match")) is True
    monkeypatch.setattr(notes, "_NOTED_PRODUCERS", notes._NOTED_PRODUCERS | {"watcher_event"})
    assert noted_completion(row("watcher_event")) is False, (
        "the user is talking to the channel: an unviewed session runs the turn, it does not file the report away")
