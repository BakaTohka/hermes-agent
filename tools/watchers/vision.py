"""独立看图：单张图片一次无上下文的小模型视觉请求，把极简描述内嵌回消息文本。

【中文说明】
职责：收到 OneBot 消息里的 ``image`` 段（带 ``data.url``）时，把图片 URL 交给 OpenAI 兼容的
``chat/completions`` 视觉小模型，用一句话（不超过 40 字）描述图片内容 / 图中文字 / 梗，再把
``[图片]`` 占位符替换成 ``[图片: 描述]``。
- 独立性：每次请求只带固定 system + 当前这一张图片（``image_url`` 多模态格式），不带任何聊天历史，
  省 token 且不污染主会话的多模态上下文。
- 开关与模型：``QQ_VISION_ENABLED`` 默认开启（显式写 0/false/no/off 才关闭）；端点 / key / 模型
  默认复用反射层小模型（``reflex.resolve_endpoint``），可用 ``QQ_VISION_BASE_URL`` /
  ``QQ_VISION_API_KEY`` / ``QQ_VISION_MODEL`` 单独覆盖。
- 省 token：同一 URL 的成功描述放进内存 LRU 缓存（线程安全，容量 128）；单条消息最多解析前
  ``MAX_IMAGES`` 张图，防止刷图轰炸。
- 降级：单次请求超时 8 秒、HTTP 错误、应答为空或读不懂一律返回 None，调用方保留 ``[图片]``；
  任何异常都不会抛到消息主流程。
- 边界：本模块只负责「调接口 + 解析 + 替换文本」；图片 URL 提取在 ``qq.image_urls``，什么时候
  调用（在事件进入历史 / 防抖 / 反射层之前、工作线程里并限制总时长）由 ``qq.QQAdapter`` 决定。
"""

from __future__ import annotations

import os
import re
import threading
from collections import OrderedDict
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

import httpx

# 视觉请求参数：提示词要求极简中文一句话；超时短，避免拖住消息主流程。
VISION_TIMEOUT_S = 8.0
MAX_TOKENS = 80
TEMPERATURE = 0.2
DESCRIPTION_LIMIT = 40
# 单条消息最多解析前几张图；单条消息看图总预算（秒），超时则未完成的部分回退 [图片]。
MAX_IMAGES = 2
ENRICH_TIMEOUT_S = 10.0
# 同一 URL 的内存 LRU 缓存容量（表情包 / 梗图重复出现时不重复花 token）。
CACHE_SIZE = 128

# 环境变量名：开关默认开启；模型 / 端点 / key 默认复用反射层，可用 QQ_VISION_* 单独覆盖。
VISION_ENABLED_ENV = "QQ_VISION_ENABLED"
VISION_MODEL_ENV = "QQ_VISION_MODEL"
VISION_BASE_URL_ENV = "QQ_VISION_BASE_URL"
VISION_API_KEY_ENV = "QQ_VISION_API_KEY"
# QQ_VISION_ENABLED 写成这些值（不分大小写）才关闭看图；缺失或其它值都按默认开启处理。
_FALSE_VALUES = ("0", "false", "no", "off")

SYSTEM_PROMPT = (
    "你是看图助手。请用极简的简体中文一句话描述这张图片的内容、图中的文字或梗，"
    "不超过 40 个字；不要加引号、前缀或多余解释。"
)
USER_PROMPT = "描述这张图片（不超过 40 字）。"


class VisionError(Exception):
    """视觉请求未能发出，或返回内容无法解析。文本只含状态码 / 异常类型名，不含凭据与图片地址。"""


def clean_description(text: Any, limit: int = DESCRIPTION_LIMIT) -> str:
    """模型回答 -> 一行简短描述：折叠空白、去掉首尾引号 / 括号，截断到 limit 个字符；空值返回空串。"""
    if not isinstance(text, str):
        return ""
    value = re.sub(r"\s+", " ", text).strip()
    value = value.strip("\"'`“”‘’「」『』").strip()
    return value[:limit]


def vision_enabled(env: Mapping[str, str] | None = None) -> bool:
    """看图开关：``QQ_VISION_ENABLED`` 默认开启，只有显式写 0 / false / no / off 时才关闭。

    中文：每次调用都重新读环境变量（便于测试 / 调试即时生效）；空白或无法识别的值都按默认开启。
    """
    raw = str((os.environ if env is None else env).get(VISION_ENABLED_ENV, "")).strip().lower()
    return raw not in _FALSE_VALUES


def resolve_vision_config(env: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """解析看图端点：默认复用反射层小模型，``QQ_VISION_*`` 可单独覆盖；配置不齐返回 None。

    中文：开关关闭、或端点 / key / 模型任缺一项时不启用（返回 None，调用方保留 ``[图片]``），
    绝不因为看图配置缺失而报错。端点解析走 ``reflex.resolve_endpoint``（delegation 路由，
    与反射层共用同一套配置）；只有三项覆盖都写齐时才允许脱离反射层单独工作。
    """
    env = os.environ if env is None else env
    if not vision_enabled(env):
        return None
    base_override = str(env.get(VISION_BASE_URL_ENV, "")).strip().rstrip("/")
    key_override = str(env.get(VISION_API_KEY_ENV, "")).strip()
    model_override = str(env.get(VISION_MODEL_ENV, "")).strip()
    endpoint: dict[str, Any] = {}
    if not (base_override and key_override and model_override):
        try:
            # 延迟导入：reflex 较重，且只在真正需要看图时才解析反射层端点。
            from tools.watchers import reflex

            endpoint = reflex.resolve_endpoint()
        except Exception:  # noqa: BLE001 —— 端点解析失败只代表不能看图，绝不影响消息主流程
            endpoint = {}
    base_url = base_override or str(endpoint.get("base_url") or "").strip().rstrip("/")
    api_key = key_override or str(endpoint.get("api_key") or "").strip()
    model = model_override or str(endpoint.get("model") or "").strip()
    if not (base_url and api_key and model):
        return None
    return {"base_url": base_url, "api_key": api_key, "model": model}


class VisionClient:
    """OpenAI 兼容 ``chat/completions`` 视觉客户端（httpx，同步），带进程内 LRU 缓存。

    中文：``describe`` 永不抛异常——成功返回简短描述，任何失败返回 None；不读环境代理、不重试。
    ``transport`` 可注入 ``httpx.MockTransport`` 便于单元测试。
    """

    def __init__(self, base_url: str, api_key: str, model: str, *, timeout: float = VISION_TIMEOUT_S,
                 transport: httpx.BaseTransport | None = None, cache_size: int = CACHE_SIZE) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._transport = transport
        self._cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()

    # ── LRU 缓存 ────────────────────────────────────────────────────────
    def _cache_get(self, image_url: str) -> str | None:
        """命中缓存时把该 URL 移到队尾（最近使用）并返回描述；未命中返回 None。"""
        with self._lock:
            description = self._cache.pop(image_url, None)
            if description is None:
                return None
            self._cache[image_url] = description
            return description

    def _cache_put(self, image_url: str, description: str) -> None:
        """写入缓存并淘汰最久未使用的条目；线程安全（可能由工作线程调用）。"""
        with self._lock:
            self._cache.pop(image_url, None)
            self._cache[image_url] = description
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    # ── 请求与解析 ──────────────────────────────────────────────────────
    def _request(self, image_url: str) -> str:
        """发一次独立视觉请求（只含固定 system + 当前图片），返回模型原始文本；失败抛 VisionError。"""
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": USER_PROMPT},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]},
            ],
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "stream": False,
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "Authorization": f"Bearer {self.api_key}"}
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False, transport=self._transport) as client:
                response = client.post(self.url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise VisionError(type(exc).__name__) from None
        if response.status_code != 200:
            raise VisionError(f"HTTP {response.status_code}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise VisionError("unreadable completion") from None
        if not isinstance(content, str):
            raise VisionError("unreadable completion")
        return content

    def describe(self, image_url: str) -> str | None:
        """看一张图并返回不超过 40 字的简短中文描述；任何失败返回 None（调用方回退 ``[图片]``）。

        中文：只接受 http/https 地址；命中 LRU 缓存直接返回、不花 token；只缓存成功结果，
        失败下次仍可重试；不抛异常，绝不阻塞消息主流程。
        """
        url = str(image_url or "").strip()
        if not url or urlsplit(url).scheme not in ("http", "https"):
            return None
        cached = self._cache_get(url)
        if cached is not None:
            return cached
        try:
            content = self._request(url)
        except VisionError:
            return None
        except Exception:  # noqa: BLE001 —— 任何意外都不允许影响消息主流程
            return None
        description = clean_description(content)
        if not description:
            return None
        self._cache_put(url, description)
        return description

    @classmethod
    def from_config(cls, config: Mapping[str, str]) -> "VisionClient":
        """按 ``resolve_vision_config`` 返回的字典构造客户端。"""
        return cls(config["base_url"], config["api_key"], config["model"])


def client_from_env(env: Mapping[str, str] | None = None) -> VisionClient | None:
    """开关打开且端点 / key / 模型齐全时构造客户端；否则返回 None（不启用看图）。"""
    config = resolve_vision_config(env)
    return VisionClient.from_config(config) if config is not None else None


def enrich_text(text: str, images: list[str | None] | None, describe: Callable[[str], str | None],
                *, max_images: int = MAX_IMAGES) -> str:
    """把 ``text`` 里的 ``[图片]`` 占位按 ``images`` 顺序替换为 ``[图片: 描述]``。

    中文：``images`` 与 ``[图片]`` 占位一一对应（由 ``qq.image_urls`` 按消息段顺序提取）；
    没有 URL、超出前 ``max_images`` 张、描述为空或 ``describe`` 抛异常时一律保留原 ``[图片]``。
    """
    if not isinstance(text, str) or "[图片]" not in text or not isinstance(images, list) or not images:
        return text
    pieces: list[str] = []
    cursor = 0
    for index, match in enumerate(re.finditer(r"\[图片\]", text)):
        pieces.append(text[cursor:match.start()])
        replacement = "[图片]"
        if index < len(images) and index < max_images:
            url = images[index]
            if isinstance(url, str) and url.strip():
                try:
                    description = describe(url.strip())
                except Exception:  # noqa: BLE001 —— 单张图失败只回退占位，不影响整条消息
                    description = None
                if isinstance(description, str):
                    cleaned = clean_description(description)
                    if cleaned:
                        replacement = f"[图片: {cleaned}]"
        pieces.append(replacement)
        cursor = match.end()
    pieces.append(text[cursor:])
    return "".join(pieces)


def enrich_event(event: dict[str, Any], describe: Callable[[str], str | None],
                 *, max_images: int = MAX_IMAGES) -> dict[str, Any]:
    """给一条已归一化的事件补看图描述：只替换 ``text``，不改 ``meta`` / 历史；没有图片时原样返回。"""
    if not isinstance(event, dict):
        return event
    raw_meta = event.get("meta")
    meta: dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    images = meta.get("images")
    text = event.get("text")
    if not isinstance(images, list) or not images or not isinstance(text, str):
        return event
    enriched = enrich_text(text, images, describe, max_images=max_images)
    if enriched == text:
        return event
    updated = dict(event)
    updated["text"] = enriched
    return updated
