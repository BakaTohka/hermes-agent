"""陪看模式（Watch-Together）视觉哨兵：拉帧 -> 一次视觉小模型判断 -> 冷却/唤醒决策。

【中文说明】
职责：处理 Tohka 后端注入的 ``source="watch"`` 事件。桌宠端截屏上传后，后端只保留内存单槽里
最新一帧并以 ``meta={"frame_id", "trigger", "change"}`` 入队；本模块负责：

    daemon.handle(event)
      -> WatchSentinel.process(event, server_url, token)
           -> fetch_frame()   GET /api/watch/frame/{frame_id}（Bearer token，复用 Tohka 后端地址）
           -> analyze_frame() 一次 chat/completions 视觉请求（图片以 data URL 内嵌，仅在内存）
           -> 冷却 / 是否值得开口判定
      -> action == "escalate": daemon 写 spool 唤醒主会话
      -> action == "ignore":   daemon 调 adapter.hold(False) 撤思考姿势并只记背景历史

规则与边界：
- 帧只在内存中处理：不落盘、不写日志、不打印图片字节或 base64。
- ``trigger == "quick"``（一键随手看）不受冷却限制，必定唤醒主会话；即使取帧/看图失败也以
  降级文案唤醒，避免用户点了没反应。
- ``trigger == "auto"`` 且 ``worth == false`` 或仍在自动搭话冷却期（默认 90 秒，可用
  ``TOHKA_WATCH_COOLDOWN_S`` 配置）：只更新背景上下文，不唤醒主会话。
- 视觉端点默认复用 ``reflex.resolve_endpoint()``（Magpie 网关上的小模型），可用
  ``TOHKA_WATCH_VISION_MODEL`` / ``TOHKA_WATCH_VISION_BASE_URL`` / ``TOHKA_WATCH_VISION_API_KEY``
  覆盖；这些变量可写在 ``<HERMES_HOME>/.env`` 里（环境变量缺失时兜底读取 .env）。
- 帧 404/超时、VLM 报错或返回无法解析：安全降级，不抛异常；日志只记脱敏的错误类型/状态码。
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import quote

import httpx

from tools.watchers import vision

# 事件来源名（与后端 watch.py 的 source="watch" 对齐）。
WATCH_SOURCE = "watch"
# 自动搭话冷却：默认 90 秒，可用 TOHKA_WATCH_COOLDOWN_S 覆盖（秒）。
DEFAULT_COOLDOWN_S = 90.0
COOLDOWN_ENV = "TOHKA_WATCH_COOLDOWN_S"
# 视觉端点覆盖变量（默认走 reflex.resolve_endpoint() 解析出的 Magpie 小模型）。
VISION_MODEL_ENV = "TOHKA_WATCH_VISION_MODEL"
VISION_BASE_URL_ENV = "TOHKA_WATCH_VISION_BASE_URL"
VISION_API_KEY_ENV = "TOHKA_WATCH_VISION_API_KEY"
# 拉帧超时 / 视觉请求超时 / 帧大小上限（与后端 4MB 上限一致）/ 输出 token 预算。
FRAME_TIMEOUT_S = 6.0
VLM_TIMEOUT_S = 20.0
MAX_FRAME_BYTES = 4 * 1024 * 1024
MAX_TOKENS = 512
TEMPERATURE = 0.2
# 字段长度上限：desc 一句话描述，cue 简短吐槽/搭话引子。
DESC_LIMIT = 120
CUE_LIMIT = 80
# 内存里保留最近几帧背景，供后续对话/调试参考（不落盘）。
BACKGROUND_LIMIT = 6
FRAME_PATH = "/api/watch/frame/"
# frame_id 只允许常见安全字符，防止拼进 URL 时出现路径穿越。
_FRAME_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_FRAME_ID_IN_TEXT_RE = re.compile(r"/api/watch/frame/([A-Za-z0-9._-]{1,80})")
_TRIGGER_IN_TEXT_RE = re.compile(r"trigger\s*=\s*(auto|quick)", re.IGNORECASE)

SYSTEM_PROMPT = (
    "你是十香桌宠「陪看模式」的视觉哨兵。请客观看这一帧 Koishi 电脑屏幕/正在看的内容，"
    "只输出一个 JSON 对象，不要加任何解释或代码围栏："
    '{"desc":"一句话客观描述画面内容（简体中文，不超过 60 字）",'
    '"worth":true 或 false（画面有明显变化、有趣内容、游戏/视频关键画面、报错或值得十香主动搭话/吐槽的点填 true；'
    '平淡重复、静止桌面、没有信息量的画面填 false）,'
    '"cue":"一句简短自然的吐槽或搭话引子（简体中文，不超过 40 字；worth=false 时可留空）"}'
)
USER_PROMPT = "看这一帧画面，按 JSON 格式判断并输出。"

log = logging.getLogger(__name__)


def _env_value(name: str, env: Mapping[str, str] | None = None) -> str:
    """读配置值：显式 env 映射优先，其次 os.environ，最后兜底读 ``<HERMES_HOME>/.env``。

    中文：daemon 通常继承 gateway 已加载的环境变量；若变量只写在 .env 且尚未进入进程环境，
    这里用 Hermes 的 .env 解析器补读一次。任何读取异常都静默当作未配置，绝不抛错。
    """
    source = os.environ if env is None else env
    value = str(source.get(name, "") or "").strip()
    if value or env is not None:
        return value
    try:
        from hermes_cli.profile_env import load_env_file

        home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        return str(load_env_file(home / ".env").get(name, "") or "").strip()
    except Exception:  # noqa: BLE001 —— .env 兜底失败只代表没配置
        return ""


def cooldown_s(env: Mapping[str, str] | None = None) -> float:
    """自动搭话冷却秒数：``TOHKA_WATCH_COOLDOWN_S`` 可覆盖，默认 90 秒；非法值回落默认。"""
    raw = _env_value(COOLDOWN_ENV, env)
    if not raw:
        return DEFAULT_COOLDOWN_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_COOLDOWN_S
    return value if value >= 0 else DEFAULT_COOLDOWN_S


def resolve_vision_config(env: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """解析陪看视觉端点：默认复用 ``reflex.resolve_endpoint()``，三个 ``TOHKA_WATCH_VISION_*`` 可覆盖。

    中文：三项覆盖都写齐时不依赖反射层；否则调用反射层解析 Magpie 网关端点（delegation 路由），
    再用已有的覆盖项逐字段覆盖。端点 / key / 模型任一缺失返回 None（调用方走降级）。
    """
    base_override = _env_value(VISION_BASE_URL_ENV, env).rstrip("/")
    key_override = _env_value(VISION_API_KEY_ENV, env)
    model_override = _env_value(VISION_MODEL_ENV, env)
    endpoint: dict[str, Any] = {}
    if not (base_override and key_override and model_override):
        try:
            # 延迟导入：只在真正需要视觉端点时才解析反射层配置。
            from tools.watchers import reflex

            endpoint = reflex.resolve_endpoint()
        except Exception:  # noqa: BLE001 —— 端点解析失败只代表不能看图
            endpoint = {}
    base_url = base_override or str(endpoint.get("base_url") or "").strip().rstrip("/")
    api_key = key_override or str(endpoint.get("api_key") or "").strip()
    model = model_override or str(endpoint.get("model") or "").strip()
    if not (base_url and api_key and model):
        return None
    return {"base_url": base_url, "api_key": api_key, "model": model}


def fetch_frame(server_url: str, token: str, frame_id: str, *, timeout: float = FRAME_TIMEOUT_S,
                transport: httpx.BaseTransport | None = None) -> bytes | None:
    """从 Tohka 后端拉一帧 JPEG：成功返回内存 bytes，404/超时/异常返回 None。

    中文：GET ``{server_url}/api/watch/frame/{frame_id}``，有 token 时带 Bearer 认证。
    不打印、不落盘帧内容；日志只含状态码或异常类型名。
    """
    base = str(server_url or "").strip().rstrip("/")
    frame = str(frame_id or "").strip()
    if not base or not _FRAME_ID_RE.fullmatch(frame):
        return None
    url = base + FRAME_PATH + quote(frame, safe="")
    headers = {"Accept": "image/jpeg"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with httpx.Client(timeout=timeout, trust_env=False, transport=transport) as client:
            response = client.get(url, headers=headers)
    except httpx.HTTPError as exc:
        log.warning("watch frame fetch failed: error=%s", type(exc).__name__)
        return None
    if response.status_code != 200:
        log.warning("watch frame fetch failed: HTTP %s", response.status_code)
        return None
    data = response.content
    if not data or len(data) > MAX_FRAME_BYTES:
        log.warning("watch frame fetch failed: bytes=%s", len(data or b""))
        return None
    return data


def _clean_text(value: Any, limit: int) -> str:
    """折叠空白并截断到 limit 个字符；空值返回空串。"""
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _as_bool(value: Any) -> bool:
    """把模型返回的 worth 归一成布尔值：接受 bool / 数字 / 常见中英文真值字符串。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "是", "值得")
    return False


def analyze_frame(jpeg: bytes, *, config: Mapping[str, str] | None = None,
                  env: Mapping[str, str] | None = None, timeout: float = VLM_TIMEOUT_S,
                  transport: httpx.BaseTransport | None = None) -> dict[str, Any] | None:
    """把一帧 JPEG 交给视觉小模型，返回 ``{"desc", "worth", "cue"}``；失败返回 None。

    中文：图片编码成 ``data:image/jpeg;base64,...`` 直接内嵌在请求里（只在内存），要求模型输出
    结构化 JSON；HTTP 错误、空应答、无法解析或缺少 desc 一律安全降级为 None。
    """
    raw = bytes(jpeg or b"")
    if not raw:
        return None
    cfg = dict(config) if config is not None else resolve_vision_config(env)
    if not cfg or not (cfg.get("base_url") and cfg.get("api_key") and cfg.get("model")):
        log.warning("watch vision skipped: no endpoint")
        return None
    data_url = vision.image_bytes_to_data_url(raw, "image/jpeg")
    body = {
        "model": cfg["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": USER_PROMPT},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream": False,
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json",
               "Authorization": f"Bearer {cfg['api_key']}"}
    url = str(cfg["base_url"]).rstrip("/") + "/chat/completions"
    try:
        with httpx.Client(timeout=timeout, trust_env=False, transport=transport) as client:
            response = client.post(url, json=body, headers=headers)
    except httpx.HTTPError as exc:
        log.warning("watch vision failed: error=%s", type(exc).__name__)
        return None
    if response.status_code != 200:
        log.warning("watch vision failed: HTTP %s", response.status_code)
        return None
    try:
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        log.warning("watch vision failed: unreadable completion")
        return None
    if not isinstance(content, str) or not content.strip():
        log.warning("watch vision failed: empty content")
        return None
    try:
        from tools.watchers import reflex

        answer = reflex.parse_json_object(content)
    except Exception:  # noqa: BLE001 —— 解析失败按视觉不可用降级
        log.warning("watch vision failed: invalid JSON")
        return None
    desc = _clean_text(answer.get("desc"), DESC_LIMIT)
    if not desc:
        log.warning("watch vision failed: empty desc")
        return None
    return {"desc": desc, "worth": _as_bool(answer.get("worth")),
            "cue": _clean_text(answer.get("cue"), CUE_LIMIT)}


def _extract_frame_id(event: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """从 meta.frame_id 取帧 id；缺失时从事件文本里的 /api/watch/frame/<id> 兜底提取。"""
    frame_id = str(meta.get("frame_id") or "").strip()
    if frame_id:
        return frame_id
    match = _FRAME_ID_IN_TEXT_RE.search(str(event.get("text") or ""))
    return match.group(1) if match else ""


def _extract_trigger(event: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    """取触发方式：meta.trigger 优先，缺失时从事件文本的 trigger=auto|quick 兜底，默认 auto。"""
    raw = str(meta.get("trigger") or "").strip().lower()
    if raw in ("auto", "quick"):
        return raw
    match = _TRIGGER_IN_TEXT_RE.search(str(event.get("text") or ""))
    return match.group(1).lower() if match else "auto"


class WatchSentinel:
    """陪看哨兵的有状态部分：自动搭话冷却 + 最近画面背景（全部只在内存）。

    中文：daemon 每个实例持有一个；``clock`` 可注入便于测试冷却。``fetch`` / ``analyze`` 可注入
    假的取帧 / 看图函数（默认走本模块的 ``fetch_frame`` / ``analyze_frame``）。
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic,
                 env: Mapping[str, str] | None = None,
                 fetch: Callable[..., bytes | None] | None = None,
                 analyze: Callable[..., dict[str, Any] | None] | None = None) -> None:
        self._clock = clock
        self._env = env
        self._fetch = fetch
        self._analyze = analyze
        # 上一次 auto 触发成功唤醒主会话的时刻（monotonic 秒）；quick 不读也不写它。
        self.last_auto_wake_at: float | None = None
        # 最近几帧画面背景（供后续对话参考；只在内存）。
        self.background: list[dict[str, Any]] = []
        self.last_result: dict[str, Any] | None = None

    def cooldown_s(self) -> float:
        """当前生效的自动搭话冷却秒数。"""
        return cooldown_s(self._env)

    def in_cooldown(self, now: float | None = None) -> bool:
        """当前是否处于自动搭话冷却中（距上次 auto 唤醒不足 cooldown_s 秒）。"""
        if self.last_auto_wake_at is None:
            return False
        moment = self._clock() if now is None else now
        return moment - self.last_auto_wake_at < self.cooldown_s()

    def _record(self, result: dict[str, Any], now: float) -> None:
        """把本次判定写进内存背景（只保留最近 BACKGROUND_LIMIT 条）。"""
        self.background.append({"ts": now, "trigger": result["trigger"], "worth": result["worth"],
                                "desc": result["desc"], "cue": result["cue"],
                                "action": result["action"], "reason": result["reason"]})
        del self.background[:-BACKGROUND_LIMIT]
        self.last_result = result

    def _degrade(self, trigger: str, frame_id: str, now: float, reason: str) -> dict[str, Any]:
        """取帧或看图失败时的安全降级结果：auto 静默记背景，quick 仍以兜底文案唤醒。"""
        if reason == "frame_failed":
            desc = "画面读取失败（帧已过期或后端不可用）"
        else:
            desc = "画面无法识别（视觉模型不可用或返回异常）"
        quick = trigger == "quick"
        result = {
            "action": "escalate" if quick else "ignore",
            "reason": reason,
            "trigger": trigger,
            "worth": False,
            "desc": desc,
            "cue": "随手看了一眼，但画面没看清，自然带过或问问 Koishi 在看什么" if quick else "",
            "frame_id": frame_id,
            "degraded": True,
        }
        self._record(result, now)
        return result

    def process(self, event: Mapping[str, Any], *, server_url: str = "", token: str = "") -> dict[str, Any]:
        """处理一条 watch 事件：拉帧 -> 看图 -> 冷却/值得判定，返回带 action 的结果字典。

        中文：同步函数（daemon 放到工作线程里执行），绝不抛异常。返回字段：
        ``action``（escalate/ignore）、``reason``（quick/worth/not_worth/cooldown/frame_failed/
        vision_failed）、``trigger``、``worth``、``desc``、``cue``、``frame_id``、``degraded``。
        """
        raw_meta = event.get("meta")
        meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
        frame_id = _extract_frame_id(event, meta)
        trigger = _extract_trigger(event, meta)
        now = self._clock()
        fetch = self._fetch or fetch_frame
        try:
            jpeg = fetch(server_url, token, frame_id)
        except Exception as exc:  # noqa: BLE001 —— 注入实现异常也只按取帧失败降级
            log.warning("watch frame fetch failed: error=%s", type(exc).__name__)
            jpeg = None
        if not jpeg:
            return self._degrade(trigger, frame_id, now, "frame_failed")
        analyze = self._analyze or analyze_frame
        try:
            analysis = analyze(jpeg)
        except Exception as exc:  # noqa: BLE001 —— 看图异常同样安全降级
            log.warning("watch vision failed: error=%s", type(exc).__name__)
            analysis = None
        if not isinstance(analysis, Mapping):
            return self._degrade(trigger, frame_id, now, "vision_failed")
        desc = _clean_text(analysis.get("desc"), DESC_LIMIT)
        worth = _as_bool(analysis.get("worth"))
        cue = _clean_text(analysis.get("cue"), CUE_LIMIT)
        if not desc:
            return self._degrade(trigger, frame_id, now, "vision_failed")
        if trigger == "quick":
            # 一键随手看：无视冷却、无视 worth，必定唤醒主会话。
            action, reason = "escalate", "quick"
        elif not worth:
            action, reason = "ignore", "not_worth"
        elif self.in_cooldown(now):
            action, reason = "ignore", "cooldown"
        else:
            action, reason = "escalate", "worth"
            self.last_auto_wake_at = now
        result = {"action": action, "reason": reason, "trigger": trigger, "worth": worth,
                  "desc": desc, "cue": cue, "frame_id": frame_id, "degraded": False}
        self._record(result, now)
        return result


def build_report(result: Mapping[str, Any]) -> dict[str, str]:
    """把哨兵结果转成 spool 上报记录：带画面描述与引子，并提示桌宠说完后只回 ``[SILENT]``。"""
    reason = str(result.get("reason") or "")
    desc = _clean_text(result.get("desc"), DESC_LIMIT)
    cue = _clean_text(result.get("cue"), CUE_LIMIT)
    if reason == "quick":
        lead = "陪看模式：Koishi 一键随手看了一帧画面，请用桌宠自然点评或接话"
    elif result.get("degraded"):
        lead = "陪看模式：这一帧画面没看清（帧过期或视觉识别失败），请用桌宠自然带过或问问 Koishi"
    else:
        lead = "陪看模式：画面值得搭话，请用桌宠自然点评"
    intent = f"{lead}；通过桌宠说话后仅回复 [SILENT]，避免在 Telegram 刷屏"
    context = f"画面：{desc}" + (f"；引子：{cue}" if cue else "")
    return {"intent": _clean_text(intent, 300), "context": _clean_text(context, 300),
            "cue": cue, "raw": ""}
