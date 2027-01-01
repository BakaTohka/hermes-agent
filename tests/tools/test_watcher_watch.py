"""陪看模式事件桥（``tools/watchers/watch.py``）单测。

中文：覆盖新架构——本地 VLM 发来的 ``<watch_event>`` XML 原样透传（不含 ``<hint>``、仅数据节点）、
旧版/异常纯文本安全包装成合法 XML、超长事件压缩到 spool 上限内、daemon 写 spool 唤醒主会话、
异常兜底撤思考姿势，以及按需回调 ``fetch_watch_frame`` 拉原图（全部用 httpx.MockTransport
在内存里伪造，不连真实后端 / VLM）。
"""

import asyncio
import json
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

import httpx
import pytest

from tools.watchers import watch
from tools.watchers.daemon import WatcherDaemon
from tools.watchers.spool import read_events

# 记录未被 monkeypatch 的原始拉帧函数：inspect 测试多次调用 _inspect_env 时都从它注入 MockTransport。
_REAL_DOWNLOAD = watch.download_watch_frame
_JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body"
_FRAME_ID = "frame-abc123"
_TOKEN = "watch-test-token-0000"
# 假适配器的后端地址：仅给 watcher(action="inspect") 拉帧用，不再写进上报 XML
_BASE_URL = "http://backend.test"
_FULL_FRAME_URL = f"{_BASE_URL}/api/watch/frame/{_FRAME_ID}"
# 精简后的外层 intent：只一句话，不重复画面内容
_WATCH_INTENT = "watch: 桌宠 tohka_speak 搭话，Telegram 回 [SILENT]"


@pytest.fixture(autouse=True)
def _clean_tohka_env(monkeypatch):
    """清掉宿主机可能存在的 Tohka 环境变量，保证 base URL 解析结果确定。"""
    monkeypatch.delenv("TOHKA_SERVER_URL", raising=False)
    monkeypatch.delenv("TOHKA_MCP_URL", raising=False)


class _FakeAdapter:
    """最小适配器：记录 hold 调用，供 daemon 处理 watch 事件时观察思考姿势。"""

    kind = "tohka"

    def __init__(self) -> None:
        self.server_url = _BASE_URL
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
    """合法 <watch_event> XML 原样透传、不带 <hint>，写 spool 唤醒主会话且不撤思考姿势。"""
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
    # 属性只保留 trigger：frame_id/worth/change/captured_at 等冗余追踪字段已去掉
    assert root.attrib == {"trigger": "auto"}
    for attr in ("worth", "change", "captured_at"):
        assert attr not in record["raw"]
    assert 'frame_id="' not in record["raw"], "frame_id 只作子节点输出，不再重复作属性"
    assert root.findtext("scene") == "屏幕上是游戏 BOSS 战"
    assert root.findtext("cue") == "这 BOSS 血条也太厚了吧"
    assert root.find("hint") is None, "不再输出重复的 <hint> 节点"
    assert "hint" not in record["raw"] and "tohka_speak" not in record["raw"]
    # 只输出纯 <frame_id>（不带 URL 前缀），不再有 inspect_api / 占位符
    assert root.findtext("frame_id") == _FRAME_ID
    assert root.find("inspect_api") is None
    assert "inspect_api" not in record["raw"] and "/api/watch/frame" not in record["raw"]
    assert "{frame_id}" not in record["raw"]

    # 外层载荷已精简：只有极简 intent + 紧凑 raw，不再重复 context/cue
    assert record["intent"] == _WATCH_INTENT
    assert record["context"] == "" and record["cue"] == ""
    assert "\n" not in record["raw"], "raw 应是单行紧凑 XML"
    assert record["raw"].count("游戏 BOSS 战") == 1, "画面描述只在 XML 里出现一次"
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
    assert root.attrib == {"trigger": "quick"}
    assert "frame_id" not in root.attrib and "legacy" not in root.attrib
    assert root.find("raw") is None, "旧版 <raw> 归一为 <scene>，不再保留非数据节点"
    assert root.findtext("scene") == text, "原文必须转义后完整保留"
    assert root.find("hint") is None
    # 从旧版文本里的 /api/watch/frame/<id> 兜底提取纯 frame_id（不拼后端 URL）
    assert root.findtext("frame_id") == "frame-legacy01"
    assert "<frame_id>frame-legacy01</frame_id>" in records[0]["raw"]
    assert "{frame_id}" not in records[0]["raw"]
    assert adapter.holds == []


@pytest.mark.asyncio
async def test_malformed_or_empty_event_falls_back_safely(tmp_path):
    """XML 未闭合 / 空文本：不抛异常，兜底包装成合法 XML 并照常唤醒主会话。"""
    bad = f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><desc>没闭合'
    daemon, adapter = _daemon(tmp_path)
    assert await daemon.handle(_xml_event(bad, text=bad)) == "escalate"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    root = ET.fromstring(records[0]["raw"])
    assert root.tag == "watch_event" and root.findtext("scene") == bad
    assert root.find("hint") is None and root.find("raw") is None

    (tmp_path / "empty").mkdir()
    daemon2, _ = _daemon(tmp_path / "empty")
    assert await daemon2.handle({"source": "watch", "text": "", "meta": {}}) == "escalate"
    records2, _ = read_events(tmp_path / "empty" / "events.jsonl", 0)
    root2 = ET.fromstring(records2[0]["raw"])
    assert root2.tag == "watch_event"
    assert "上游未提供画面文本" in (root2.findtext("scene") or "")
    # frame_id 缺失时不写 <frame_id>，也绝不残留 {frame_id} 占位符
    assert "{frame_id}" not in records2[0]["raw"]
    assert root2.find("hint") is None
    assert root2.find("frame_id") is None and root2.find("inspect_api") is None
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
    assert root.tag == "watch_event" and root.attrib == {"trigger": "auto"}
    # 旧版 <desc> 归一为 <scene>，超长时截断而不是丢弃画面
    assert len(root.findtext("scene") or "") == watch.DESC_LIMIT
    assert len(root.findtext("cue") or "") == watch.CUE_LIMIT
    assert root.find("hint") is None and root.find("desc") is None
    assert root.findtext("frame_id") == _FRAME_ID


def test_xml_attribute_fallback_for_desc_and_cue():
    """XML 的 desc/cue 写在属性上时也能提取，已有 <hint> 会被彻底剔除。"""
    xml = (f'<watch_event trigger="quick" frame_id="{_FRAME_ID}" desc="属性里的画面" '
           f'cue="属性引子"><hint>旧提示</hint></watch_event>')
    info = watch.normalize_watch_event({"source": "watch", "text": xml, "meta": {}}, base_url=_BASE_URL)
    assert info["passthrough"] is True
    assert info["desc"] == "属性里的画面" and info["cue"] == "属性引子"
    assert info["trigger"] == "quick" and info["frame_id"] == _FRAME_ID
    root = ET.fromstring(info["xml"])
    assert root.find("hint") is None, "上游 <hint> 必须被剔除"
    assert root.findtext("scene") == "属性里的画面"
    assert root.findtext("frame_id") == _FRAME_ID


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
    def boom(event, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(watch, "build_report", boom)
    daemon, adapter = _daemon(tmp_path)
    event = _xml_event(f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><desc>x</desc></watch_event>')
    assert await daemon.handle(event) == "failed"
    assert adapter.holds == [False]
    assert daemon.counters["failed"] == 1 and daemon.counters["escalate"] == 0
    assert daemon.last_error == "RuntimeError"
    assert not (tmp_path / "events.jsonl").exists()


def test_scene_tag_is_recognized_and_not_lost_in_context():
    """Tohka 用 <scene> 写画面：必须被识别进 desc/context，透传后原样保留 <scene>。"""
    xml = (f'<watch_event trigger="auto" frame_id="{_FRAME_ID}" worth="true" change="0.5">'
           "<scene>屏幕上是游戏 BOSS 战</scene><cue>这 BOSS 血条也太厚了吧</cue>"
           f"<inspect_api>/api/watch/frame/{_FRAME_ID}</inspect_api></watch_event>")
    event = _xml_event(xml)
    info = watch.normalize_watch_event(event, base_url=_BASE_URL)
    assert info["passthrough"] is True
    assert info["desc"] == "屏幕上是游戏 BOSS 战"
    assert info["cue"] == "这 BOSS 血条也太厚了吧"
    root = ET.fromstring(info["xml"])
    assert root.findtext("scene") == "屏幕上是游戏 BOSS 战"
    # 外层只留 intent + raw：画面/引子只在 XML 出现一次，不再拼进 context
    report = watch.build_report(event)
    assert set(report) == {"intent", "raw"}
    assert report["intent"] == _WATCH_INTENT
    assert report["raw"].count("屏幕上是游戏 BOSS 战") == 1
    assert report["raw"].count("这 BOSS 血条也太厚了吧") == 1
    # 旧版上游的 <inspect_api> 相对路径被归一成纯 <frame_id>（不再出现 URL 路径）
    assert root.findtext("frame_id") == _FRAME_ID and root.find("inspect_api") is None
    assert "/api/watch/frame" not in info["xml"]


def test_tohka_payload_with_long_ui_context_keeps_scene():
    """真实 Tohka 载荷：带大段 <ui_context>/<recent_background> 超长时先丢辅助节点，画面绝不丢。"""
    scene = "浏览器正在看明日方舟新活动公告"
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}" worth="true" change="0.42" '
        f'captured_at="2026-12-31T12:00:00+08:00">'
        f"<scene>{scene}</scene>"
        "<cue>新活动好像要开了</cue>"
        f"<recent_background>[12:00:00] [静默] 桌面静止</recent_background>"
        f"<ui_context>{'无障碍文本' * 400}</ui_context>"
        f"<frame_id>{_FRAME_ID}</frame_id>"
        "</watch_event>"
    )
    info = watch.normalize_watch_event(_xml_event(xml), base_url=_BASE_URL)
    assert info["passthrough"] is True
    assert len(info["xml"]) <= 1000, "raw 不能被 spool 截断成非法 XML"
    root = ET.fromstring(info["xml"])
    assert root.findtext("scene") == scene, "<scene> 必须完整保留"
    assert root.findtext("cue") == "新活动好像要开了"
    assert root.find("ui_context") is None, "超长时优先丢弃大块 ui_context"
    assert root.find("recent_background") is None
    assert root.find("hint") is None
    assert root.findtext("frame_id") == _FRAME_ID
    report = watch.build_report(_xml_event(xml), base_url=_BASE_URL)
    assert scene in report["raw"] and "context" not in report


def test_quick_event_without_cue_and_long_aux_still_has_scene():
    """复现第 2 次 quick 丢画面：cue 为空且辅助节点超长时，raw 仍须含 <scene> 且不带 <hint>。"""
    xml = (
        f'<watch_event trigger="quick" frame_id="{_FRAME_ID}" worth="false" change="1.0">'
        "<scene>当前是代码编辑器</scene>"
        f"<ui_context>{'界面文字' * 300}</ui_context>"
        f"<frame_id>{_FRAME_ID}</frame_id>"
        "</watch_event>"
    )
    info = watch.normalize_watch_event(_xml_event(xml, trigger="quick"), base_url=_BASE_URL)
    root = ET.fromstring(info["xml"])
    assert root.attrib == {"trigger": "quick"}
    assert root.findtext("scene") == "当前是代码编辑器"
    assert root.find("cue") is None
    assert root.find("error") is None
    assert root.find("hint") is None
    assert root.findtext("frame_id") == _FRAME_ID


def test_compact_rebuild_keeps_scene_error_and_frame_id():
    """紧凑重建路径：<scene>/<error>/<frame_id> 都在（纯 id），不写 <hint>。"""
    xml = (
        f'<watch_event trigger="quick" frame_id="{_FRAME_ID}" worth="false" change="0.8">'
        f"<scene>{'甲' * 5000}</scene><cue>{'乙' * 500}</cue><error>{'丙' * 500}</error>"
        f"<frame_id>{_FRAME_ID}</frame_id></watch_event>"
    )
    info = watch.normalize_watch_event(_xml_event(xml, trigger="quick"), base_url=_BASE_URL)
    assert len(info["xml"]) <= watch.MAX_EVENT_CHARS
    root = ET.fromstring(info["xml"])
    assert root.findtext("scene") and len(root.findtext("scene")) == watch.DESC_LIMIT
    assert root.findtext("frame_id") == _FRAME_ID
    assert root.find("hint") is None
    assert info["desc"] and len(info["desc"]) == watch.DESC_LIMIT


def test_scene_in_attribute_only_is_materialized_as_scene_child():
    """画面只写在属性里且事件超长时，仍会补出 <scene> 子节点，主会话能读到画面。"""
    xml = (f'<watch_event trigger="auto" frame_id="{_FRAME_ID}" scene="属性里的画面">'
           f"<ui_context>{'x' * 1500}</ui_context></watch_event>")
    info = watch.normalize_watch_event(_xml_event(xml), base_url=_BASE_URL)
    root = ET.fromstring(info["xml"])
    assert root.findtext("scene") == "属性里的画面"
    assert info["desc"] == "属性里的画面"
    assert root.findtext("frame_id") == _FRAME_ID


def test_build_report_is_compact_single_line_and_deduplicated():
    """精简载荷：report 只有 intent/raw，raw 单行紧凑、画面只出现一次、无占位符。"""
    scene = "屏幕上正在看明日方舟活动公告"
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}" worth="true" change="0.42">\n'
        f"  <scene> {scene} </scene>\n"
        "  <cue>新活动要开了</cue>\n"
        "  <hint>旧提示</hint>\n"
        "  <hint>重复的旧提示</hint>\n"
        f"  <inspect_api>/api/watch/frame/{{frame_id}}</inspect_api>\n"
        "</watch_event>"
    )
    report = watch.build_report(_xml_event(xml), base_url=_BASE_URL)
    assert set(report) == {"intent", "raw"}, "外层不再输出 context/cue"
    assert report["intent"] == _WATCH_INTENT
    raw = report["raw"]
    assert "\n" not in raw and raw.startswith("<watch_event") and raw.endswith("</watch_event>")
    assert raw.count(scene) == 1, "画面描述只出现一次"
    assert "<hint" not in raw, "重复的 <hint> 节点已彻底移除"
    assert "tohka_speak" not in raw, "raw 只保留纯数据节点，不含指令文案"
    assert "{frame_id}" not in raw, "占位符必须全部替换"
    root = ET.fromstring(raw)
    assert root.attrib == {"trigger": "auto"}, "属性只保留 trigger"
    # 旧版 <inspect_api> 占位符替换后只输出纯 <frame_id>
    assert root.findtext("frame_id") == _FRAME_ID
    assert root.find("inspect_api") is None and "/api/watch/frame" not in raw
    assert set(child.tag for child in list(root)) <= {
        "scene", "cue", "frame_id", "error", "ui_context", "recent_background"
    }


def test_bilibili_node_is_passed_through_to_main_session():
    """B 站陪看子节点 <bilibili>（属性 + <subtitle>）原样透传，渲染给主会话的文本里也不丢不转义。"""
    from xml.sax.saxutils import escape

    from agent.completion_notices.rendering import format_watcher_event

    subtitle = "上一句台词\n当前这句台词"
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}" worth="true" change="0.42">\n'
        "  <scene>浏览器正在播放 B 站视频</scene>\n"
        "  <cue>这句台词有意思</cue>\n"
        '  <bilibili title="【明日方舟】新活动PV" up="鹰角网络" bvid="BV1xx411c7mD" '
        'progress="01:23/05:00" state="playing">\n'
        f"    <subtitle>{escape(subtitle)}</subtitle>\n"
        "  </bilibili>\n"
        f"  <frame_id>{_FRAME_ID}</frame_id>\n"
        "</watch_event>"
    )
    info = watch.normalize_watch_event(_xml_event(xml), base_url=_BASE_URL)
    assert info["passthrough"] is True and info["degraded"] is False
    raw = info["xml"]
    assert len(raw) <= watch.MAX_EVENT_CHARS
    assert "<bilibili" in raw and "</subtitle>" in raw
    root = ET.fromstring(raw)
    node = root.find("bilibili")
    assert node is not None, "<bilibili> 节点不能被数据白名单丢弃"
    assert node.attrib == {"title": "【明日方舟】新活动PV", "up": "鹰角网络", "bvid": "BV1xx411c7mD",
                           "progress": "01:23/05:00", "state": "playing"}
    assert node.findtext("subtitle") == subtitle
    # 中文属性与字幕原样保留：不做 HTML 实体二次转义，也不被压成一行而丢换行
    assert 'title="【明日方舟】新活动PV"' in raw and 'state="playing"' in raw
    assert "&amp;" not in raw and "&quot;" not in raw and "&lt;" not in raw
    assert "上一句台词\n当前这句台词" in raw

    # 无字幕时自闭合的 <bilibili ... /> 同样保留（带属性的空节点不能被当空节点删掉）
    no_sub = (f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>画面</scene>'
              f'<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" '
              f'state="paused" /></watch_event>')
    root2 = ET.fromstring(watch.normalize_watch_event(_xml_event(no_sub), base_url=_BASE_URL)["xml"])
    node2 = root2.find("bilibili")
    assert node2 is not None and node2.get("state") == "paused" and node2.find("subtitle") is None

    # 超长字幕（上游上限 1500 字）：保留 <bilibili> 与属性，字幕截到上限，整条不超事件上限
    long_xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>画面</scene>'
        '<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" state="playing">'
        f"<subtitle>{'字' * 1500}</subtitle></bilibili></watch_event>"
    )
    long_info = watch.normalize_watch_event(_xml_event(long_xml), base_url=_BASE_URL)
    assert len(long_info["xml"]) <= watch.MAX_EVENT_CHARS_BILIBILI
    node3 = ET.fromstring(long_info["xml"]).find("bilibili")
    assert node3 is not None and node3.get("bvid") == "BV1xx411c7mD"
    assert len(node3.findtext("subtitle") or "") <= watch.SUBTITLE_LIMIT
    assert watch.SUBTITLE_LIMIT >= 600

    # 渲染层：主会话收到 "[WATCHER tohka]" 后是干净 XML，<bilibili> 子节点完整保留
    text = format_watcher_event({"kind": "tohka", "intent": "", "raw": raw})
    assert text.startswith("[WATCHER tohka]\n")
    assert '<bilibili title="【明日方舟】新活动PV"' in text and 'bvid="BV1xx411c7mD"' in text
    rendered = ET.fromstring(text.split("\n", 1)[1])
    rendered_bili = rendered.find("bilibili")
    assert rendered_bili is not None and rendered_bili.findtext("subtitle") == subtitle


def test_bilibili_desc_child_preserved_and_trimmed():
    """<bilibili> 内的 <desc> 视频简介原样保留，不被别名改成 <scene>；超长时截到 DESC_LIMIT。"""
    from xml.sax.saxutils import escape

    # 正常长度：desc 与 subtitle 同时原样透传
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>画面</scene>'
        '<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" state="playing">'
        "<desc>视频简介 &amp; 说明</desc><subtitle>台词</subtitle></bilibili></watch_event>"
    )
    info = watch.normalize_watch_event(_xml_event(xml), base_url=_BASE_URL)
    root = ET.fromstring(info["xml"])
    node = root.find("bilibili")
    assert node is not None
    assert node.findtext("desc") == "视频简介 & 说明"
    assert node.findtext("subtitle") == "台词"
    assert root.findtext("scene") == "画面"

    # 超长：desc 截到 200 字（仍保留 <desc> 节点），字幕截尾，bilibili 不被丢弃
    long_desc = "简" * 1000
    long_sub = "字" * 1000
    xml2 = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>画面</scene>'
        '<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" state="playing">'
        f"<desc>{escape(long_desc)}</desc><subtitle>{escape(long_sub)}</subtitle>"
        "</bilibili></watch_event>"
    )
    info2 = watch.normalize_watch_event(_xml_event(xml2), base_url=_BASE_URL)
    assert len(info2["xml"]) <= watch.MAX_EVENT_CHARS_BILIBILI
    node2 = ET.fromstring(info2["xml"]).find("bilibili")
    assert node2 is not None
    assert node2.findtext("desc") == "简" * watch.DESC_LIMIT
    assert len(node2.findtext("desc") or "") <= 200
    assert node2.findtext("subtitle") is not None


def test_bilibili_long_subtitle_keeps_tail_and_newlines():
    """超长多行字幕保留末尾最新台词并保留换行；正常长度（60s 窗口）字幕不被裁掉。"""
    from xml.sax.saxutils import escape

    # 多行字幕：每行 16 字，共 100 行（1700 字，整条事件超过 1600 上限触发裁剪）
    lines = [f"第{i:03d}句" + "台词内容测试" * 2 for i in range(100)]
    subtitle = "\n".join(lines)
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>画面</scene>'
        '<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" state="playing">'
        f"<subtitle>{escape(subtitle)}</subtitle></bilibili></watch_event>"
    )
    info = watch.normalize_watch_event(_xml_event(xml), base_url=_BASE_URL)
    raw = info["xml"]
    assert len(raw) <= watch.MAX_EVENT_CHARS_BILIBILI
    node = ET.fromstring(raw).find("bilibili")
    assert node is not None
    kept = node.findtext("subtitle") or ""
    assert len(kept) <= watch.SUBTITLE_LIMIT
    assert "\n" in kept, "多行字幕必须保留换行，不能压成一行"
    assert kept.endswith(lines[-1]), "必须保留末尾最新（正在播放）的台词"
    assert lines[0] not in kept, "最早的行应被裁掉"
    # 新窗口切在整行开头，不出现半句开头
    assert kept.splitlines()[0] in lines

    # 60s 正常字幕（约 830 字）完整保留，事件总长可超过旧的 900 上限（≤1600）
    normal_lines = [f"第{i:02d}句" + "正常字幕内容" * 3 for i in range(36)]
    normal = "\n".join(normal_lines)
    assert 700 < len(normal) < 900
    xml2 = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>画面</scene>'
        '<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" state="playing">'
        f"<subtitle>{escape(normal)}</subtitle></bilibili></watch_event>"
    )
    info2 = watch.normalize_watch_event(_xml_event(xml2), base_url=_BASE_URL)
    assert len(info2["xml"]) > watch.MAX_EVENT_CHARS
    assert len(info2["xml"]) <= watch.MAX_EVENT_CHARS_BILIBILI
    bili2 = ET.fromstring(info2["xml"]).find("bilibili")
    assert bili2 is not None and bili2.findtext("subtitle") == normal


@pytest.mark.asyncio
async def test_bilibili_event_long_xml_survives_spool(tmp_path):
    """含 bilibili 的 1600 字以内 XML 经 spool 落盘/读取后仍完整可解析（RAW_LIMIT 足够）。"""
    lines = [f"第{i:03d}句" + "台词内容测试" * 2 for i in range(100)]
    subtitle = "\n".join(lines)
    xml = (
        f'<watch_event trigger="auto" frame_id="{_FRAME_ID}"><scene>{"屏" * 200}</scene>'
        '<bilibili title="标题" up="UP" bvid="BV1xx411c7mD" progress="00:10/01:00" state="playing">'
        f"<subtitle>{escape(subtitle)}</subtitle></bilibili></watch_event>"
    )
    daemon, _ = _daemon(tmp_path)
    assert await daemon.handle(_xml_event(xml)) == "escalate"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    raw = records[0]["raw"]
    assert len(raw) > watch.MAX_EVENT_CHARS
    assert len(raw) <= watch.MAX_EVENT_CHARS_BILIBILI
    root = ET.fromstring(raw)
    bili = root.find("bilibili")
    assert bili is not None
    assert (bili.findtext("subtitle") or "").endswith(lines[-1])


def test_frame_id_is_plain_id_regardless_of_base_url_or_env(monkeypatch):
    """<frame_id> 只输出纯 id：无论 base_url / 环境变量 / 旧版 inspect_api 怎么写，都不拼 URL 前缀。"""
    # 旧版上游：占位符相对路径 + 显式 base_url
    legacy = (f'<watch_event trigger="auto" frame_id="{_FRAME_ID}">'
              "<scene>画面</scene><inspect_api>/api/watch/frame/{frame_id}</inspect_api></watch_event>")
    info = watch.normalize_watch_event(_xml_event(legacy), base_url="http://100.100.39.39:8000/")
    root = ET.fromstring(info["xml"])
    assert root.findtext("frame_id") == _FRAME_ID
    assert root.find("inspect_api") is None and "/api/watch/frame" not in info["xml"]
    assert root.find("hint") is None

    # 环境变量 / meta 都不影响：输出始终是纯 id
    monkeypatch.setenv("TOHKA_SERVER_URL", "http://env.test:8000/")
    env_xml = watch.normalize_watch_event(_xml_event(legacy))["xml"]
    assert ET.fromstring(env_xml).findtext("frame_id") == _FRAME_ID and "env.test" not in env_xml
    monkeypatch.delenv("TOHKA_SERVER_URL")
    monkeypatch.setenv("TOHKA_MCP_URL", "http://mcp.test:9000/mcp")
    mcp_xml = watch.normalize_watch_event(_xml_event(legacy))["xml"]
    assert ET.fromstring(mcp_xml).findtext("frame_id") == _FRAME_ID and "mcp.test" not in mcp_xml
    monkeypatch.delenv("TOHKA_MCP_URL")

    # 上游已是新版 <frame_id>（Tohka 现格式）：原样保留纯 id，不重复节点
    modern = (f'<watch_event trigger="auto" frame_id="{_FRAME_ID}">'
              f"<scene>画面</scene><frame_id>{_FRAME_ID}</frame_id></watch_event>")
    root = ET.fromstring(watch.normalize_watch_event(_xml_event(modern))["xml"])
    assert root.findtext("frame_id") == _FRAME_ID
    assert len(root.findall("frame_id")) == 1
    assert root.find("inspect_api") is None


def test_frame_id_and_inspect_api_are_merged_and_url_prefix_stripped():
    """兼容上游同时给 <frame_id> 与 <inspect_api>：合并为一个纯 id 的 <frame_id>，非法 id 丢弃。"""
    # 完整 URL 的旧版 inspect_api：剥掉 http://.../api/watch/frame/ 前缀
    url_xml = (f'<watch_event trigger="auto"><scene>画面</scene>'
               f"<inspect_api>http://100.100.39.39:8000/api/watch/frame/{_FRAME_ID}</inspect_api></watch_event>")
    info = watch.normalize_watch_event(_xml_event(url_xml, frame_id=""))
    root = ET.fromstring(info["xml"])
    assert info["frame_id"] == _FRAME_ID
    assert root.findtext("frame_id") == _FRAME_ID
    assert root.find("inspect_api") is None and "100.100.39.39" not in info["xml"]

    # 两者同时出现：只留一个 <frame_id>，优先用 meta 传入的 frame_id
    both = (f'<watch_event trigger="auto"><scene>画面</scene>'
            f"<frame_id>{_FRAME_ID}</frame_id>"
            f"<inspect_api>http://b/api/watch/frame/{_FRAME_ID}</inspect_api></watch_event>")
    root = ET.fromstring(watch.normalize_watch_event(_xml_event(both))["xml"])
    assert len(root.findall("frame_id")) == 1 and root.findtext("frame_id") == _FRAME_ID
    assert root.find("inspect_api") is None

    # 非法 id（路径穿越/占位符无法替换）：丢弃节点，绝不输出原始文本
    bad = ('<watch_event trigger="auto"><scene>画面</scene>'
           "<frame_id>../etc/passwd</frame_id></watch_event>")
    info = watch.normalize_watch_event(_xml_event(bad, frame_id=""))
    root = ET.fromstring(info["xml"])
    assert info["frame_id"] == ""
    assert root.find("frame_id") is None and "passwd" not in info["xml"]
    placeholder = ('<watch_event trigger="auto"><scene>画面</scene>'
                   "<inspect_api>/api/watch/frame/{frame_id}</inspect_api></watch_event>")
    info = watch.normalize_watch_event(_xml_event(placeholder, frame_id=""))
    assert info["frame_id"] == "" and "{frame_id}" not in info["xml"]
    assert ET.fromstring(info["xml"]).find("frame_id") is None


def test_long_recent_background_is_dropped_first_and_xml_stays_under_spool_limit(tmp_path):
    """真机 bug 回归：quick + 4 段长 <recent_background> + <bilibili> 字幕时，
    必须最先裁掉 <recent_background>，让整条 XML 严格小于 spool.RAW_LIMIT（不被硬截断成非法 XML），
    且 <scene>、<bilibili>（含完整 <subtitle>）与 <frame_id> 完好保留。"""
    from tools.watchers import spool

    lines = [f"第{i:03d}句" + "台词内容测试" * 2 for i in range(36)]  # ~830 字正常字幕
    subtitle = "\n".join(lines)
    recent = "\n".join(f"[12:0{i}:00] [静默] " + "桌面静止画面描述" * 30 for i in range(4))
    xml = (
        f'<watch_event trigger="quick" frame_id="{_FRAME_ID}">'
        f"<scene>{'屏' * 200}</scene><cue>这句台词有意思</cue>"
        f"<recent_background>{escape(recent)}</recent_background>"
        '<bilibili title="【明日方舟】新活动PV" up="鹰角网络" bvid="BV1xx411c7mD" '
        'progress="01:23/05:00" state="playing">'
        f"<subtitle>{escape(subtitle)}</subtitle></bilibili>"
        "</watch_event>"
    )
    assert len(xml) > spool.RAW_LIMIT, "构造的输入要足够长以复现真机超长场景"

    for trigger in ("quick", "auto"):
        info = watch.normalize_watch_event(_xml_event(xml, trigger=trigger))
        raw = info["xml"]
        assert len(raw) < spool.RAW_LIMIT, f"{trigger}: 必须严格小于 spool.RAW_LIMIT"
        root = ET.fromstring(raw)
        assert root.find("recent_background") is None, "超长时最先裁掉 <recent_background>"
        assert root.findtext("scene") == "屏" * watch.DESC_LIMIT, "<scene> 完整保留"
        assert root.findtext("frame_id") == _FRAME_ID, "<frame_id> 完整保留"
        bili = root.find("bilibili")
        assert bili is not None and bili.findtext("subtitle") == subtitle, "<bilibili> 与字幕完整保留"

    # 真正写入 spool（raw 上限 RAW_LIMIT）后读回仍是可解析的完整 XML
    report = watch.build_report(_xml_event(xml, trigger="quick"))
    spool.append_event(tmp_path, report)
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    saved = ET.fromstring(records[0]["raw"])
    assert saved.findtext("frame_id") == _FRAME_ID
    assert saved.find("bilibili") is not None and saved.find("recent_background") is None


# ── watcher(action="inspect"): 一键拉陪看原图到本地 scratch ──────────────────────

def _inspect_env(monkeypatch, tmp_path, *, transport, base_url="", token=_TOKEN):
    """准备 inspect 的隔离环境：清掉宿主 Tohka 变量、固定 scratch 目录、把 MockTransport 注入拉帧入口。"""
    from tools import watcher_tool

    for name in ("TOHKA_SERVER_URL", "TOHKA_MCP_URL", "TOHKA_MCP_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    if base_url:
        monkeypatch.setenv("TOHKA_SERVER_URL", base_url)
    if token:
        monkeypatch.setenv("TOHKA_MCP_TOKEN", token)
    monkeypatch.setattr(watcher_tool, "_config", dict)
    monkeypatch.setattr(watcher_tool, "INSPECT_DIR", tmp_path / "scratch")
    monkeypatch.setattr(watch, "download_watch_frame",
                        lambda frame_id, **kw: _REAL_DOWNLOAD(frame_id, transport=transport, **kw))
    return watcher_tool


def test_watcher_inspect_downloads_frame_by_id_to_scratch(tmp_path, monkeypatch):
    """inspect 传裸 frame_id：带 Bearer 拉原图，写入 scratch/watch_frame_<id>.jpg 并返回 path/bytes。"""
    seen: list[dict] = []
    transport = httpx.MockTransport(_frame_handler(seen=seen))
    watcher_tool = _inspect_env(monkeypatch, tmp_path, transport=transport, base_url=_BASE_URL)

    result = json.loads(watcher_tool.watcher(action="inspect", kind="tohka", target=_FRAME_ID))

    path = tmp_path / "scratch" / f"watch_frame_{_FRAME_ID}.jpg"
    assert result == {"ok": True, "action": "inspect", "kind": "tohka", "frame_id": _FRAME_ID,
                      "path": str(path), "bytes": len(_JPEG)}
    assert path.read_bytes() == _JPEG, "原图必须完整落盘"
    assert seen == [{"path": f"/api/watch/frame/{_FRAME_ID}", "auth": f"Bearer {_TOKEN}"}]
    assert _TOKEN not in json.dumps(result), "返回结果绝不泄露 token"


def test_watcher_inspect_accepts_full_inspect_api_url_and_derives_origin(tmp_path, monkeypatch):
    """inspect 传完整 inspect_api URL：自动拆出 frame_id，未配 TOHKA_SERVER_URL 时用 URL 自带的 origin。"""
    seen: list[dict] = []
    transport = httpx.MockTransport(_frame_handler(seen=seen))
    watcher_tool = _inspect_env(monkeypatch, tmp_path, transport=transport, base_url="")
    result = json.loads(watcher_tool.watcher(action="inspect", kind="tohka", target=_FULL_FRAME_URL))

    assert result["ok"] is True and result["frame_id"] == _FRAME_ID
    assert (tmp_path / "scratch" / f"watch_frame_{_FRAME_ID}.jpg").read_bytes() == _JPEG
    assert seen == [{"path": f"/api/watch/frame/{_FRAME_ID}", "auth": f"Bearer {_TOKEN}"}]


def test_watcher_inspect_reports_expired_frame_and_network_errors_without_leaking_token(tmp_path, monkeypatch):
    """404 过期与网络异常：返回脱敏的 ok=False，不写文件，错误文本不含 token。"""
    watcher_tool = _inspect_env(monkeypatch, tmp_path, transport=httpx.MockTransport(_frame_handler(status=404)),
                                base_url=_BASE_URL)
    expired = json.loads(watcher_tool.watcher(action="inspect", kind="tohka", target=_FRAME_ID))
    assert expired["ok"] is False and "frame not found or expired" in expired["error"]
    assert expired["kind"] == "tohka" and expired["frame_id"] == _FRAME_ID
    assert not (tmp_path / "scratch" / f"watch_frame_{_FRAME_ID}.jpg").exists()
    assert _TOKEN not in json.dumps(expired)

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    watcher_tool = _inspect_env(monkeypatch, tmp_path, transport=httpx.MockTransport(boom), base_url=_BASE_URL)
    offline = json.loads(watcher_tool.watcher(action="inspect", kind="tohka", target=_FRAME_ID))
    assert offline["ok"] is False and "ConnectError" in offline["error"]
    assert _TOKEN not in json.dumps(offline)


def test_watcher_inspect_requires_target_and_only_supports_tohka(tmp_path, monkeypatch):
    """缺 target、非法 target、非 tohka kind：都在发请求前拒绝。"""
    watcher_tool = _inspect_env(monkeypatch, tmp_path, transport=httpx.MockTransport(_frame_handler()),
                                base_url=_BASE_URL)
    missing = json.loads(watcher_tool.watcher(action="inspect", kind="tohka"))
    assert missing["ok"] is False and "needs target" in missing["error"]
    bad = json.loads(watcher_tool.watcher(action="inspect", kind="tohka", target="../etc/passwd"))
    assert bad["ok"] is False and "frame_id" in bad["error"]
    wrong_kind = json.loads(watcher_tool.watcher(action="inspect", kind="qq", target=_FRAME_ID))
    assert wrong_kind["ok"] is False and "Only the 'tohka'" in wrong_kind["error"]
    assert not (tmp_path / "scratch").exists(), "被拒绝的调用不应创建目录或写文件"
