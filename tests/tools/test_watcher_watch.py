"""陪看模式事件桥（``tools/watchers/watch.py``）单测。

中文：覆盖新架构——本地 VLM 发来的 ``<watch_event>`` XML 原样透传并补 ``<hint>``、
旧版/异常纯文本安全包装成合法 XML、超长事件压缩到 spool 上限内、daemon 写 spool 唤醒主会话、
异常兜底撤思考姿势，以及按需回调 ``fetch_watch_frame`` 拉原图（全部用 httpx.MockTransport
在内存里伪造，不连真实后端 / VLM）。
"""

import asyncio
import xml.etree.ElementTree as ET

import httpx
import pytest

from tools.watchers import watch
from tools.watchers.daemon import WatcherDaemon
from tools.watchers.spool import read_events

_JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body"
_FRAME_ID = "frame-abc123"
_TOKEN = "watch-test-token-0000"


class _FakeAdapter:
    """最小适配器：记录 hold 调用，供 daemon 处理 watch 事件时观察思考姿势。"""

    kind = "tohka"

    def __init__(self) -> None:
        self.server_url = "http://backend.test"
        self._token = _TOKEN
        self.holds: list[bool] = []
        self.presented: list[tuple[dict, bool]] = []
        self.closed = False

    async def next_event(self) -> dict:
        await asyncio.sleep(3600)
        return {}

    async def present(self, reply: dict, *, pet: bool = False) -> bool:
        self.presented.append((reply, pet))
        return True

    async def hold(self, active: bool) -> bool:
        self.holds.append(active)
        return True

    async def close(self) -> None:
        self.closed = True


def _daemon(tmp_path):
    """构造带假适配器的 daemon；decide 不参与 watch 路径。"""
    adapter = _FakeAdapter()
    daemon = WatcherDaemon(kind="tohka", directory=tmp_path, adapter=adapter,
                           decide=lambda event, recent: {"route": "ignore"})
    return daemon, adapter


def _frame_handler(*, status: int = 200, seen: list[dict] | None = None):
    """伪造 ``GET /api/watch/frame/{id}``：校验 Bearer 与路径，返回 JPEG 或指定状态。"""

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append({"path": request.url.path, "auth": request.headers.get("authorization", "")})
        if request.method != "GET" or request.url.path != f"/api/watch/frame/{_FRAME_ID}":
            return httpx.Response(404, json={"ok": False})
        if request.headers.get("authorization") != f"Bearer {_TOKEN}":
            return httpx.Response(401, json={"ok": False})
        if status != 200:
            return httpx.Response(status, json={"ok": False, "error": "frame not found or expired"})
        return httpx.Response(200, content=_JPEG, headers={"Content-Type": "image/jpeg"})

    return handler


def _xml_event(xml: str, *, frame_id: str = _FRAME_ID, trigger: str = "auto",
               change: float = 0.42, text: str | None = None) -> dict:
    """构造本地 VLM 发来的 watch 事件（text 里是一段 <watch_event> XML）。"""
    return {
        "source": "watch",
        "text": xml if text is None else text,
        "priority": 60,
        "meta": {"frame_id": frame_id, "trigger": trigger, "change": change},
    }


@pytest.mark.asyncio
async def test_watch_xml_is_passed_through_with_hint_and_wakes_main_session(tmp_path):
    """合法 <watch_event> XML 原样透传、补 <hint>，写 spool 唤醒主会话且不撤思考姿势。"""
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}" change="0.42" worth="true">'
        "<desc>屏幕上是游戏 BOSS 战</desc>"
        "<cue>这 BOSS 血条也太厚了吧</cue>"
        "</watch_event>"
    )
    event = _xml_event(xml, text=f"本地画面事件：\n{xml}\n请处理。")
    info = watch.normalize_watch_event(event)
    assert info["passthrough"] is True and info["degraded"] is False
    assert info["frame_id"] == _FRAME_ID and info["trigger"] == "auto"
    assert info["desc"] == "屏幕上是游戏 BOSS 战" and info["cue"] == "这 BOSS 血条也太厚了吧"

    daemon, adapter = _daemon(tmp_path)
    assert await daemon.handle(event) == "escalate"
    assert adapter.holds == [], "唤醒主会话时不撤思考姿势（由主会话说话时撤）"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 1
    record = records[0]

    root = ET.fromstring(record["raw"])
    assert root.tag == "watch_event"
    assert root.attrib["frame_id"] == _FRAME_ID and root.attrib["trigger"] == "auto"
    assert root.findtext("desc") == "屏幕上是游戏 BOSS 战"
    assert root.findtext("cue") == "这 BOSS 血条也太厚了吧"
    hint = root.findtext("hint") or ""
    assert f"GET /api/watch/frame/{_FRAME_ID}" in hint
    assert "tohka_speak" in hint and "Telegram" in hint and "[SILENT]" in hint

    assert "[SILENT]" in record["intent"] and "Telegram" in record["intent"]
    assert "游戏 BOSS 战" in record["context"] and "血条也太厚" in record["context"]
    assert record["cue"] == "这 BOSS 血条也太厚了吧"
    assert daemon.counters["escalate"] == 1 and daemon.counters["failed"] == 0
    assert daemon._history["tohka"][-1]["text"].startswith("[陪看] 画面：")


@pytest.mark.asyncio
async def test_legacy_plain_text_is_wrapped_as_valid_xml(tmp_path):
    """旧版纯文本（非 XML）安全转义包装成合法 <watch_event>，frame_id 可从文本兜底提取。"""
    text = '旧版提示：请拉图 /api/watch/frame/frame-legacy01 并看 <frame> & "画面" 一下'
    event = {"source": "watch", "text": text, "priority": 60, "meta": {"trigger": "quick"}}
    info = watch.normalize_watch_event(event)
    assert info["passthrough"] is False and info["degraded"] is True
    assert info["frame_id"] == "frame-legacy01" and info["trigger"] == "quick"

    daemon, adapter = _daemon(tmp_path)
    assert await daemon.handle(event) == "escalate"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    root = ET.fromstring(records[0]["raw"])
    assert root.tag == "watch_event"
    assert root.attrib["trigger"] == "quick"
    assert root.attrib["frame_id"] == "frame-legacy01"
    assert root.attrib["legacy"] == "true"
    assert root.findtext("raw") == text, "原文必须转义后完整保留"
    hint = root.findtext("hint") or ""
    assert "GET /api/watch/frame/frame-legacy01" in hint and "tohka_speak" in hint
    assert adapter.holds == []


@pytest.mark.asyncio
async def test_malformed_or_empty_event_falls_back_safely(tmp_path):
    """XML 未闭合 / 空文本：不抛异常，兜底包装成合法 XML 并照常唤醒主会话。"""
    bad = f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><desc>没闭合'
    daemon, adapter = _daemon(tmp_path)
    assert await daemon.handle(_xml_event(bad, text=bad)) == "escalate"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    root = ET.fromstring(records[0]["raw"])
    assert root.tag == "watch_event" and root.findtext("raw") == bad
    assert "tohka_speak" in (root.findtext("hint") or "")

    (tmp_path / "empty").mkdir()
    daemon2, _ = _daemon(tmp_path / "empty")
    assert await daemon2.handle({"source": "watch", "text": "", "meta": {}}) == "escalate"
    records2, _ = read_events(tmp_path / "empty" / "events.jsonl", 0)
    root2 = ET.fromstring(records2[0]["raw"])
    assert root2.tag == "watch_event"
    assert "上游未提供画面文本" in (root2.findtext("raw") or "")
    assert "GET /api/watch/frame/{frame_id}" in (root2.findtext("hint") or "")
    assert adapter.holds == []


@pytest.mark.asyncio
async def test_oversized_xml_is_compacted_within_spool_limit(tmp_path):
    """超长 XML 按字段上限重建紧凑 XML，保证可解析且不超过 spool raw 上限（1000）。"""
    huge = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}">'
        f"<desc>{'甲' * 5000}</desc><cue>{'乙' * 500}</cue>"
        "</watch_event>"
    )
    daemon, _ = _daemon(tmp_path)
    assert await daemon.handle(_xml_event(huge)) == "escalate"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    raw = records[0]["raw"]
    assert len(raw) <= 1000, "raw 不能被 spool 截断成半截非法 XML"
    root = ET.fromstring(raw)
    assert root.tag == "watch_event" and root.attrib["frame_id"] == _FRAME_ID
    assert len(root.findtext("desc") or "") == watch.DESC_LIMIT
    assert len(root.findtext("cue") or "") == watch.CUE_LIMIT
    assert "tohka_speak" in (root.findtext("hint") or "")


def test_xml_attribute_fallback_for_desc_and_cue():
    """XML 的 desc/cue 写在属性上时也能提取，且已有 <hint> 会被更新而不是重复追加。"""
    xml = (f'<watch_event trigger="quick" frame_id="{_FRAME_ID}" desc="属性里的画面" '
           f'cue="属性引子"><hint>旧提示</hint></watch_event>')
    info = watch.normalize_watch_event({"source": "watch", "text": xml, "meta": {}})
    assert info["passthrough"] is True
    assert info["desc"] == "属性里的画面" and info["cue"] == "属性引子"
    assert info["trigger"] == "quick" and info["frame_id"] == _FRAME_ID
    root = ET.fromstring(info["xml"])
    hints = [child for child in list(root) if child.tag == "hint"]
    assert len(hints) == 1 and "tohka_speak" in (hints[0].text or "")


def test_fetch_watch_frame_is_on_demand_and_supports_env_defaults(monkeypatch):
    """fetch_watch_frame 按需拉图：校验路径/Bearer，404 与非法 id 返回 None，支持环境变量兜底。"""
    # 先清掉宿主机可能存在的 Tohka 环境变量，确保“未配置地址不发请求”的断言不受影响。
    monkeypatch.delenv("TOHKA_SERVER_URL", raising=False)
    monkeypatch.delenv("TOHKA_MCP_TOKEN", raising=False)
    seen: list[dict] = []
    transport = httpx.MockTransport(_frame_handler(seen=seen))
    assert watch.fetch_watch_frame(_FRAME_ID, server_url="http://backend.test", token=_TOKEN,
                                   transport=transport) == _JPEG
    assert seen[0]["path"] == f"/api/watch/frame/{_FRAME_ID}"
    assert seen[0]["auth"] == f"Bearer {_TOKEN}"

    assert watch.fetch_watch_frame("../etc/passwd", server_url="http://backend.test",
                                   token=_TOKEN, transport=transport) is None
    assert watch.fetch_watch_frame(_FRAME_ID, server_url="", token=_TOKEN,
                                   transport=transport) is None, "没有后端地址时不发请求"
    assert len(seen) == 1

    not_found = httpx.MockTransport(_frame_handler(status=404))
    assert watch.fetch_watch_frame(_FRAME_ID, server_url="http://backend.test", token=_TOKEN,
                                   transport=not_found) is None

    monkeypatch.setenv("TOHKA_SERVER_URL", "http://backend.test")
    monkeypatch.setenv("TOHKA_MCP_TOKEN", _TOKEN)
    seen.clear()
    env_transport = httpx.MockTransport(_frame_handler(seen=seen))
    assert watch.fetch_watch_frame(_FRAME_ID, transport=env_transport) == _JPEG
    assert seen and seen[0]["auth"] == f"Bearer {_TOKEN}"


@pytest.mark.asyncio
async def test_daemon_watch_failure_clears_thinking_pose(tmp_path, monkeypatch):
    """watch 处理抛异常：计 failed、撤思考姿势、不写 spool、不抛出。"""
    def boom(event):
        raise RuntimeError("boom")

    monkeypatch.setattr(watch, "build_report", boom)
    daemon, adapter = _daemon(tmp_path)
    event = _xml_event(f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><desc>x</desc></watch_event>')
    assert await daemon.handle(event) == "failed"
    assert adapter.holds == [False]
    assert daemon.counters["failed"] == 1 and daemon.counters["escalate"] == 0
    assert daemon.last_error == "RuntimeError"
    assert not (tmp_path / "events.jsonl").exists()
