"""陪看模式视觉哨兵（``tools/watchers/watch.py``）与视觉 base64 支持的单测。

中文：全部网络请求都用 ``httpx.MockTransport`` 在内存里伪造，不连真实后端 / VLM；
覆盖平淡忽略并撤思考姿势、精彩上报、90 秒冷却拦截、quick 无视冷却强制上报、
帧 404 / VLM 失败安全降级，以及 vision.py 的 data URL / 原始 base64 输入。
"""

import asyncio
import base64
import json
import time

import httpx
import pytest

from tools.watchers import reflex, vision, watch
from tools.watchers.daemon import WatcherDaemon
from tools.watchers.spool import read_events

_JPEG = b"\xff\xd8\xff\xe0" + b"fake-jpeg-body"
_FRAME_ID = "frame-abc123"
_TOKEN = "watch-test-token-0000"


class _FakeAdapter:
    """最小适配器：记录 hold 调用，并提供 Tohka 后端地址 / token 给陪看哨兵。"""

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


def _frame_handler(*, status: int = 200, seen: list[dict] | None = None):
    """伪造 ``GET /api/watch/frame/{id}``：校验 Bearer 与路径，返回 JPEG 或 404。"""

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


def _vlm_handler(payload: dict | str, *, status: int = 200, seen: list[dict] | None = None):
    """伪造视觉小模型：返回结构化 JSON 或指定 HTTP 状态，并记录请求体。"""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if seen is not None:
            seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if status != 200:
            return httpx.Response(status, json={"error": "boom"})
        content = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return handler


def _daemon(tmp_path, *, clock, frame_status: int = 200, vlm_payload: dict | str | None = None,
            vlm_status: int = 200, frame_seen: list[dict] | None = None,
            vlm_seen: list[dict] | None = None):
    """构造带假帧服务 / 假 VLM 的 daemon；哨兵用注入的 clock 与 env={} 避免受宿主机环境影响。"""
    if vlm_payload is None:
        vlm_payload = {"desc": "一只橘猫趴在键盘上", "worth": False, "cue": ""}
    frame_transport = httpx.MockTransport(_frame_handler(status=frame_status, seen=frame_seen))
    vlm_transport = httpx.MockTransport(_vlm_handler(vlm_payload, status=vlm_status, seen=vlm_seen))

    def fetch(server_url: str, token: str, frame_id: str):
        return watch.fetch_frame(server_url, token, frame_id, transport=frame_transport)

    def analyze(jpeg: bytes):
        return watch.analyze_frame(jpeg, config={"base_url": "https://vlm.example.test/v1",
                                                 "api_key": "vk", "model": "vision-small"},
                                   transport=vlm_transport)

    adapter = _FakeAdapter()
    daemon = WatcherDaemon(kind="tohka", directory=tmp_path, adapter=adapter,
                           decide=lambda event, recent: {"route": "ignore"},
                           clock=clock, mono=clock)
    daemon._watch = watch.WatchSentinel(clock=clock, env={}, fetch=fetch, analyze=analyze)
    return daemon, adapter


def _watch_event(trigger: str = "auto", frame_id: str = _FRAME_ID) -> dict:
    """构造后端 Prompter 注入的 watch 事件（与 Tohka-sama watch.py 的格式一致）。"""
    return {
        "source": "watch",
        "text": f"[陪看模式] 桌宠端发来一帧新画面（trigger={trigger}, change=0.12）。"
                f"请调用 GET /api/watch/frame/{frame_id} 拉取画面后自然点评。",
        "priority": 60,
        "meta": {"frame_id": frame_id, "trigger": trigger, "change": 0.12},
    }


@pytest.mark.asyncio
async def test_plain_frame_is_ignored_and_thinking_pose_cleared(tmp_path):
    """平淡画面（worth=false）：不唤醒主会话，务必 hold(False) 撤思考姿势，只更新背景历史。"""
    now = [1000.0]
    frame_seen: list[dict] = []
    vlm_seen: list[dict] = []
    daemon, adapter = _daemon(tmp_path, clock=lambda: now[0],
                              vlm_payload={"desc": "静止的桌面壁纸", "worth": False, "cue": ""},
                              frame_seen=frame_seen, vlm_seen=vlm_seen)
    assert await daemon.handle(_watch_event("auto")) == "ignored"
    assert adapter.holds == [False], "忽略时必须撤掉桌宠思考姿势"
    assert adapter.presented == []
    assert not (tmp_path / "events.jsonl").exists(), "平淡画面不唤醒主会话"
    assert frame_seen and frame_seen[0]["path"] == f"/api/watch/frame/{_FRAME_ID}"
    assert frame_seen[0]["auth"] == f"Bearer {_TOKEN}"
    # 帧以 data URL 内嵌进视觉请求，模型走注入的小模型端点。
    assert vlm_seen and vlm_seen[0]["url"] == "https://vlm.example.test/v1/chat/completions"
    image_url = vlm_seen[0]["body"]["messages"][1]["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    assert daemon._watch.background[-1]["desc"] == "静止的桌面壁纸"
    assert daemon._watch.background[-1]["reason"] == "not_worth"
    assert daemon._history["tohka"][-1]["text"] == "[陪看] 静止的桌面壁纸"
    assert daemon.counters["ignored"] == 1 and daemon.counters["escalate"] == 0


@pytest.mark.asyncio
async def test_worthwhile_frame_wakes_main_session_with_desc_and_cue(tmp_path):
    """精彩画面（worth=true）：写 spool 唤醒主会话，附带画面描述与引子并提示只回 [SILENT]。"""
    now = [1000.0]
    daemon, adapter = _daemon(tmp_path, clock=lambda: now[0],
                              vlm_payload={"desc": "屏幕上是游戏 BOSS 战", "worth": True,
                                           "cue": "这 BOSS 血条也太厚了吧"})
    assert await daemon.handle(_watch_event("auto")) == "escalate"
    assert adapter.holds == [], "唤醒主会话时不撤思考姿势（由主会话通过桌宠说话时撤）"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 1
    record = records[0]
    assert "陪看模式" in record["intent"] and "[SILENT]" in record["intent"]
    assert "Telegram" in record["intent"]
    assert "游戏 BOSS 战" in record["context"] and "血条也太厚" in record["context"]
    assert record["cue"] == "这 BOSS 血条也太厚了吧"
    assert record["raw"] == ""
    assert daemon.counters["escalate"] == 1
    assert daemon._watch.background[-1]["reason"] == "worth"


@pytest.mark.asyncio
async def test_auto_cooldown_blocks_second_wake_for_90s(tmp_path):
    """auto 触发 90 秒冷却：第一次上报后 90 秒内再次精彩也静默并撤 hold(False)，到期后恢复上报。"""
    now = [1000.0]
    daemon, adapter = _daemon(tmp_path, clock=lambda: now[0],
                              vlm_payload={"desc": "屏幕上出现新关卡", "worth": True, "cue": "来了来了"})
    assert await daemon.handle(_watch_event("auto")) == "escalate"
    assert len(read_events(tmp_path / "events.jsonl", 0)[0]) == 1

    now[0] += 30.0  # 30 秒后：仍在冷却
    assert await daemon.handle(_watch_event("auto")) == "ignored"
    assert adapter.holds == [False], "冷却静默同样要撤掉思考姿势"
    assert len(read_events(tmp_path / "events.jsonl", 0)[0]) == 1, "冷却期间不重复唤醒"
    assert daemon._watch.background[-1]["reason"] == "cooldown"

    now[0] += 61.0  # 距上次 auto 唤醒 91 秒：冷却结束
    assert await daemon.handle(_watch_event("auto")) == "escalate"
    assert len(read_events(tmp_path / "events.jsonl", 0)[0]) == 2


@pytest.mark.asyncio
async def test_quick_trigger_ignores_cooldown_and_always_wakes(tmp_path):
    """quick（一键随手看）不受冷却限制、无视 worth 必唤醒；也不重置 auto 的冷却。"""
    now = [1000.0]
    daemon, adapter = _daemon(tmp_path, clock=lambda: now[0],
                              vlm_payload={"desc": "普通桌面", "worth": False, "cue": ""})
    # 先让 auto 成功上报一次进入冷却（改用 worth=true 的 VLM）。
    daemon._watch = watch.WatchSentinel(
        clock=lambda: now[0], env={},
        fetch=daemon._watch._fetch,
        analyze=lambda jpeg: {"desc": "游戏画面", "worth": True, "cue": "打得不错"})
    assert await daemon.handle(_watch_event("auto")) == "escalate"
    assert len(read_events(tmp_path / "events.jsonl", 0)[0]) == 1

    # 冷却中、worth=false 的 quick 仍然必须唤醒。
    daemon._watch._analyze = lambda jpeg: {"desc": "随手截的一帧", "worth": False, "cue": ""}
    now[0] += 10.0
    assert await daemon.handle(_watch_event("quick")) == "escalate"
    records, _ = read_events(tmp_path / "events.jsonl", 0)
    assert len(records) == 2
    assert "一键随手看" in records[1]["intent"] and "[SILENT]" in records[1]["intent"]
    assert "随手截的一帧" in records[1]["context"]
    assert adapter.holds == []

    # quick 不重置 auto 冷却：距首次 auto 仅 20 秒，auto 依然被冷却拦截。
    daemon._watch._analyze = lambda jpeg: {"desc": "游戏画面", "worth": True, "cue": "再来"}
    now[0] += 10.0
    assert await daemon.handle(_watch_event("auto")) == "ignored"
    assert adapter.holds == [False]
    assert len(read_events(tmp_path / "events.jsonl", 0)[0]) == 2


@pytest.mark.asyncio
async def test_frame_404_and_vlm_failure_degrade_safely(tmp_path):
    """帧 404 / VLM 失败：auto 静默降级（撤 hold、不唤醒、不抛异常）；quick 用兜底文案仍唤醒。"""
    now = [1000.0]
    daemon, adapter = _daemon(tmp_path, clock=lambda: now[0], frame_status=404)
    assert await daemon.handle(_watch_event("auto")) == "ignored"
    assert adapter.holds == [False]
    assert not (tmp_path / "events.jsonl").exists()
    assert "读取失败" in daemon._watch.background[-1]["desc"]
    assert daemon._watch.background[-1]["reason"] == "frame_failed"

    # 帧正常但 VLM 500：同样安全降级。
    (tmp_path / "vlm").mkdir()
    daemon2, adapter2 = _daemon(tmp_path / "vlm", clock=lambda: now[0], vlm_status=500)
    assert await daemon2.handle(_watch_event("auto")) == "ignored"
    assert adapter2.holds == [False]
    assert not (tmp_path / "vlm" / "events.jsonl").exists()
    assert "无法识别" in daemon2._watch.background[-1]["desc"]
    assert daemon2._watch.background[-1]["reason"] == "vision_failed"

    # quick 遇 VLM 失败仍必须唤醒主会话，用降级文案提示自然带过。
    (tmp_path / "quick").mkdir()
    daemon3, adapter3 = _daemon(tmp_path / "quick", clock=lambda: now[0], vlm_status=500)
    assert await daemon3.handle(_watch_event("quick")) == "escalate"
    records, _ = read_events(tmp_path / "quick" / "events.jsonl", 0)
    assert len(records) == 1 and "没看清" in records[0]["intent"]
    assert "没看清" in records[0]["context"]
    assert adapter3.holds == []


def test_fetch_frame_rejects_bad_id_and_vlm_parse_failure_returns_none():
    """非法 frame_id 不发请求；VLM 返回非 JSON / 空内容时 analyze_frame 返回 None。"""
    assert watch.fetch_frame("http://backend.test", _TOKEN, "../etc/passwd") is None
    assert watch.fetch_frame("", _TOKEN, _FRAME_ID) is None
    cases = [
        ("not json", None),
        (json.dumps({"desc": "", "worth": True, "cue": "x"}), None),
        (json.dumps({"desc": "画面", "worth": "false", "cue": "x"}, ensure_ascii=False),
         {"desc": "画面", "worth": False, "cue": "x"}),
    ]
    for payload, expected in cases:
        transport = httpx.MockTransport(_vlm_handler(payload))
        result = watch.analyze_frame(_JPEG, config={"base_url": "https://vlm.example.test/v1",
                                                    "api_key": "vk", "model": "vision-small"},
                                     transport=transport)
        assert result == expected


def test_watch_vision_config_defaults_to_reflex_and_supports_overrides(monkeypatch):
    """视觉端点默认复用 reflex.resolve_endpoint()，TOHKA_WATCH_VISION_* 可逐项覆盖；冷却可配置。"""
    endpoint = {"base_url": "http://magpie.example.test/v1/", "api_key": "rk", "model": "group/auto"}
    monkeypatch.setattr(reflex, "resolve_endpoint", lambda *a, **k: dict(endpoint))
    assert watch.resolve_vision_config({}) == {
        "base_url": "http://magpie.example.test/v1", "api_key": "rk", "model": "group/auto"}
    assert watch.resolve_vision_config({
        watch.VISION_MODEL_ENV: "vl-small",
        watch.VISION_BASE_URL_ENV: "https://vlm.example.test/v1/",
        watch.VISION_API_KEY_ENV: "vk",
    }) == {"base_url": "https://vlm.example.test/v1", "api_key": "vk", "model": "vl-small"}
    assert watch.cooldown_s({}) == 90.0
    assert watch.cooldown_s({watch.COOLDOWN_ENV: "120"}) == 120.0
    assert watch.cooldown_s({watch.COOLDOWN_ENV: "bad"}) == 90.0


def _vision_client(handler) -> vision.VisionClient:
    """用 httpx.MockTransport 构造视觉客户端（不发真实网络请求）。"""
    return vision.VisionClient("https://api.example.test/v1/", "test-key", "vision-model",
                               transport=httpx.MockTransport(handler))


def test_vision_accepts_data_url_and_raw_base64_while_keeping_http_urls():
    """vision.py 支持 data URL 与原始 base64 图片输入，HTTP URL 行为保持不变。"""
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append({"url": str(request.url), "body": body})
        return httpx.Response(200, json={"choices": [{"message": {"content": "一张测试图"}}]})

    client = _vision_client(handler)
    raw_b64 = base64.b64encode(_JPEG).decode("ascii")
    data_url = f"data:image/jpeg;base64,{raw_b64}"

    assert client.describe(data_url) == "一张测试图"
    assert calls[-1]["body"]["messages"][1]["content"][1]["image_url"]["url"] == data_url
    # 同一张图的原始 base64 归一成同一 data URL，命中缓存，不再重复请求。
    assert client.describe(raw_b64) == "一张测试图"
    assert len(calls) == 1
    # 原有 HTTP URL 原样透传。
    assert client.describe("https://img.example.test/a.jpg") == "一张测试图"
    assert calls[-1]["body"]["messages"][1]["content"][1]["image_url"]["url"] == "https://img.example.test/a.jpg"
    assert len(calls) == 2
    # 非法 base64 不发请求、返回 None。
    assert client.describe("not-a-valid-image-url") is None
    assert len(calls) == 2
    assert vision.image_bytes_to_data_url(_JPEG).startswith("data:image/jpeg;base64,")
