"""独立看图：单张图片一次无上下文的小模型视觉请求，把极简描述内嵌回消息文本。

【中文说明】
职责：收到 OneBot 消息里的 ``image`` 段（带 ``data.url``）时，把图片 URL 交给 OpenAI 兼容的
``chat/completions`` 视觉小模型，用一句话（不超过 40 字）描述图片内容 / 图中文字 / 梗，再把
``[图片]`` 占位符替换成 ``[图片: 描述]``。除 HTTP(S) URL 外，也支持 ``data:image/jpeg;base64,...``
形式的 data URL 与纯 base64 图片文本（如陪看模式的内存帧），统一在请求里以 data URL 内嵌，
原有 HTTP URL 行为不变。
- 独立性：每次请求只带固定 system + 当前这一张图片（``image_url`` 多模态格式），不带任何聊天历史，
  省 token 且不污染主会话的多模态上下文。
- 开关与模型：``QQ_VISION_ENABLED`` 默认开启（显式写 0/false/no/off 才关闭）；端点 / key / 模型
  默认复用反射层小模型（``reflex.resolve_endpoint``），可用 ``QQ_VISION_BASE_URL`` /
  ``QQ_VISION_API_KEY`` / ``QQ_VISION_MODEL`` 单独覆盖。
- 省 token：按分级稳定 key（``file_unique`` > ``file`` 的 32 位 MD5 > 去 query 的 URL）缓存成功
  描述，内存 LRU 容量 500，并在 ``<HERMES_HOME>/watchers/qq/vision_cache.json`` 持久化（无
  HERMES_HOME 时仅内存；启动加载、原子写入、读写异常静默降级）；单条消息最多解析前
  ``MAX_IMAGES`` 张图，防止刷图轰炸。
- 降级：单次请求超时 8 秒、HTTP 错误、应答为空或读不懂一律返回 None，调用方保留 ``[图片]``；
  失败时只记一行脱敏 WARNING（finish_reason / 异常类型 / 缓存 key，不含 URL 或 token），
  任何异常都不会抛到消息主流程。
- 边界：本模块只负责「调接口 + 解析 + 替换文本」；图片 URL 提取在 ``qq.image_urls``，什么时候
  调用（在事件进入历史 / 防抖 / 反射层之前、工作线程里并限制总时长）由 ``qq.QQAdapter`` 决定。
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import inspect
import json
import logging
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit, urlunsplit

import httpx

# 视觉请求参数：提示词要求极简中文一句话；超时短，避免拖住消息主流程。
VISION_TIMEOUT_S = 8.0
# 推理模型会先把 max_tokens 花在 reasoning_content 上（80 曾导致正文为 null、finish_reason=length），
# 这里留足思考 + 一句话正文的空间。
MAX_TOKENS = 512
TEMPERATURE = 0.2
DESCRIPTION_LIMIT = 40
# 单条消息最多解析前几张图；单条消息看图总预算（秒），超时则未完成的部分回退 [图片]。
MAX_IMAGES = 2
ENRICH_TIMEOUT_S = 10.0
# 同一图片的 LRU 缓存容量（内存与持久化 JSON 共用此上限；表情包 / 梗图重复出现时不重复花 token）。
CACHE_SIZE = 500
# 持久化缓存文件名（位于 <HERMES_HOME>/watchers/qq/ 下）。
CACHE_FILENAME = "vision_cache.json"
# 32 位十六进制 MD5（OneBot 图片 file 去掉扩展名后的常见形式）。
_MD5_RE = re.compile(r"^[0-9a-fA-F]{32}$")
# 视觉输入识别：data:image/*;base64,... 前缀，以及纯 base64 文本（允许换行/空白）。
_DATA_URL_RE = re.compile(r"^data:(image/[a-z0-9.+-]+);base64,(.*)$", re.IGNORECASE | re.DOTALL)
_BASE64_RE = re.compile(r"^[A-Za-z0-9+/=]+$")

log = logging.getLogger(__name__)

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

    def __init__(self, detail: str, *, finish_reason: str = "") -> None:
        super().__init__(detail)
        # 上游 finish_reason（如 length）只用于失败告警，空串表示未拿到。
        self.finish_reason = finish_reason


def _safe_cache_key(cache_key: Any) -> str:
    """日志用缓存 key：fu:/md5:/b64: 原样保留；URL 或其它形式只记不可逆短哈希，避免泄露地址。"""
    key = str(cache_key or "").strip()
    if not key:
        return "-"
    if key.startswith(("fu:", "md5:", "b64:")):
        return key[:80]
    prefix = "url#" if "://" in key else "key#"
    return prefix + hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def _guess_image_mime(data: bytes) -> str:
    """按文件头猜图片 MIME（JPEG/PNG/GIF/WebP）；认不出时默认 image/jpeg。"""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _base64_cache_key(url: str) -> str:
    """base64 图片的稳定缓存 key：只记内容哈希，绝不把整段 base64 当 key 存进缓存。"""
    return "b64:" + hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]


def normalize_image_url(value: Any) -> str | None:
    """把图片输入归一成可发给视觉模型的地址：HTTP(S) 原样返回；data URL / 原始 base64 转 data URL。

    中文：支持 ``data:image/jpeg;base64,...``（png/webp 等 image/* 亦可）与纯 base64 文本
    （允许换行/空白）。base64 必须能解码且非空，否则返回 None；未知 scheme 或空串同样返回 None。
    原有 HTTP(S) URL 不做任何改写，保持兼容。
    """
    text = str(value or "").strip()
    if not text:
        return None
    if text.startswith(("http://", "https://")):
        return text
    match = _DATA_URL_RE.fullmatch(text)
    if match:
        mime = match.group(1).lower()
        body = "".join(match.group(2).split())
        if not body:
            return None
        try:
            raw = base64.b64decode(body, validate=True)
        except (binascii.Error, ValueError):
            return None
        if not raw:
            return None
        return f"data:{mime};base64,{body}"
    if text[:5].lower() == "data:":
        return None
    body = "".join(text.split())
    if len(body) < 8 or not _BASE64_RE.fullmatch(body):
        return None
    try:
        raw = base64.b64decode(body, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not raw:
        return None
    return f"data:{_guess_image_mime(raw)};base64,{body}"


def image_bytes_to_data_url(data: bytes, mime: str = "image/jpeg") -> str:
    """把内存里的图片字节编码成 data URL（陪看模式等直接把帧内嵌进视觉请求，不落盘、不打印）。"""
    raw = bytes(data or b"")
    kind = str(mime or "image/jpeg").strip().lower() or "image/jpeg"
    return f"data:{kind};base64,{base64.b64encode(raw).decode('ascii')}"


def clean_description(text: Any, limit: int = DESCRIPTION_LIMIT) -> str:
    """模型回答 -> 一行简短描述：折叠空白、去掉首尾引号 / 括号，截断到 limit 个字符；空值返回空串。"""
    if not isinstance(text, str):
        return ""
    value = re.sub(r"\s+", " ", text).strip()
    value = value.strip("\"'`“”‘’「」『』").strip()
    return value[:limit]


def image_cache_key(url: Any = "", file: Any = "", file_unique: Any = "") -> str:
    """按优先级生成稳定缓存 key：``file_unique`` > ``file`` 的 32 位 MD5 > 去 query 的 URL。

    中文：QQ 图片 URL 常带会过期的签名参数，同一张表情包每次的 url 都可能不同。优先用
    OneBot 段里的 ``file_unique``（``fu:<值>``）；其次用去掉扩展名后是 32 位十六进制的
    ``file``（``md5:<小写>``）；都没有时才退回去掉 query / fragment 的 URL（保留
    scheme+netloc+path）。三项都为空时返回空串，调用方不缓存。
    """
    unique = str(file_unique or "").strip()
    if unique:
        return f"fu:{unique}"
    # file 可能是带目录的路径：只看最后一段文件名，再去掉扩展名判断是否 MD5。
    name = str(file or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if name:
        stem = os.path.splitext(name)[0]
        if _MD5_RE.fullmatch(stem):
            return f"md5:{stem.lower()}"
    raw_url = str(url or "").strip()
    if raw_url:
        # data URL 与纯 base64 文本只按内容哈希做缓存 key，避免把超长图片文本当 key。
        if raw_url[:5].lower() == "data:":
            return _base64_cache_key(raw_url)
        if "://" not in raw_url and _BASE64_RE.fullmatch("".join(raw_url.split())):
            return _base64_cache_key(raw_url)
        parts = urlsplit(raw_url)
        if parts.scheme and parts.netloc:
            return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
        return raw_url
    return ""


def default_cache_path(env: Mapping[str, str] | None = None) -> Path | None:
    """默认持久化缓存路径：``<HERMES_HOME>/watchers/qq/vision_cache.json``。

    中文：没有配置 HERMES_HOME 时返回 None，调用方只用内存缓存，不猜目录也不落盘。
    """
    env = os.environ if env is None else env
    home = str(env.get("HERMES_HOME") or "").strip()
    if not home:
        return None
    return Path(home) / "watchers" / "qq" / CACHE_FILENAME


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
                 transport: httpx.BaseTransport | None = None, cache_size: int = CACHE_SIZE,
                 cache_path: Path | str | None = None) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._transport = transport
        self._cache_size = max(1, int(cache_size))
        # cache_path 为 None 时只用内存缓存；显式传入时启动加载、成功写入后原子落盘。
        self._cache_path: Path | None = Path(cache_path) if cache_path else None
        self._cache: OrderedDict[str, str] = OrderedDict()
        self._lock = threading.Lock()
        self._load_cache()

    # ── LRU 缓存与持久化 ────────────────────────────────────────────────
    def _load_cache(self) -> None:
        """启动时从 JSON 加载缓存；文件不存在、损坏或格式不对都静默当作空缓存。"""
        path = self._cache_path
        if path is None:
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        with self._lock:
            for key, description in data.items():
                if not isinstance(key, str) or not key.strip() or not isinstance(description, str):
                    continue
                cleaned = clean_description(description)
                if cleaned:
                    self._cache[key] = cleaned
            # 只保留最近的 cache_size 条（JSON 顺序即由旧到新）。
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def _save_cache_locked(self) -> None:
        """把当前缓存原子写入 JSON（同目录临时文件 + os.replace）；文件异常静默降级。"""
        path = self._cache_path
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(dict(self._cache), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError):
            pass

    def _cache_get(self, cache_key: str) -> str | None:
        """命中缓存时把该项移到队尾（最近使用）并返回描述；未命中返回 None。"""
        with self._lock:
            description = self._cache.pop(cache_key, None)
            if description is None:
                return None
            self._cache[cache_key] = description
            return description

    def _cache_put(self, cache_key: str, description: str) -> None:
        """写入缓存、淘汰最久未使用项并持久化；线程安全（可能由工作线程调用）。"""
        with self._lock:
            self._cache.pop(cache_key, None)
            self._cache[cache_key] = description
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            self._save_cache_locked()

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
            payload = response.json()
            choice = payload["choices"][0]
            message = choice["message"]
            content = message.get("content")
            raw_finish = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise VisionError("unreadable completion") from None
        # finish_reason 来自上游，压成单行短串，只用于失败告警。
        finish_reason = re.sub(r"\s+", "_", str(raw_finish or "")).strip("_")[:32]
        if not isinstance(content, str):
            raise VisionError("unreadable completion", finish_reason=finish_reason)
        if not content.strip():
            raise VisionError("empty content", finish_reason=finish_reason)
        return content

    def describe(self, image_url: str, cache_key: str | None = None) -> str | None:
        """看一张图并返回不超过 40 字的简短中文描述；任何失败返回 None（调用方回退 ``[图片]``）。

        中文：接受 http/https 地址、``data:image/*;base64,...`` 或纯 base64 图片文本（后两者归一成
        data URL 内嵌请求）；``cache_key`` 为空时按输入推导（base64 用内容哈希，URL 用去 query 地址）；
        命中 LRU 缓存（含启动时加载的 JSON 缓存）直接返回、不花 token；只缓存成功结果并原子
        落盘，失败下次仍可重试；不抛异常，绝不阻塞消息主流程。
        """
        raw = str(image_url or "").strip()
        url = normalize_image_url(raw)
        if not url:
            return None
        if url.startswith("data:"):
            key = str(cache_key or "").strip() or _base64_cache_key(url)
        else:
            key = str(cache_key or "").strip() or image_cache_key(url=url) or url
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        try:
            content = self._request(url)
        except VisionError as exc:
            self._warn_failure(key, exc)
            return None
        except Exception as exc:  # noqa: BLE001 —— 任何意外都不允许影响消息主流程
            self._warn_failure(key, exc)
            return None
        description = clean_description(content)
        if not description:
            self._warn_failure(key, VisionError("empty description"))
            return None
        self._cache_put(key, description)
        return description

    @staticmethod
    def _warn_failure(cache_key: str, exc: BaseException) -> None:
        """失败时记一行脱敏 WARNING：仅含 finish_reason / 异常类型 / 缓存 key，不含 URL 或 token。

        中文：VisionError 的文本由本模块构造（状态码 / 异常类型名），可安全输出；其它异常只写
        类型名，绝不拼接异常消息，避免上游错误文本夹带 URL 或凭据。
        """
        finish_reason = str(getattr(exc, "finish_reason", "") or "-") or "-"
        if isinstance(exc, VisionError) and str(exc).strip():
            error = f"VisionError({str(exc).strip()})"
        else:
            error = type(exc).__name__
        log.warning("vision failed: finish_reason=%s error=%s cache_key=%s",
                    finish_reason, error, _safe_cache_key(cache_key))

    @classmethod
    def from_config(cls, config: Mapping[str, str], *, cache_path: Path | str | None = None) -> "VisionClient":
        """按 ``resolve_vision_config`` 返回的字典构造客户端；``cache_path`` 可选开启落盘缓存。"""
        return cls(config["base_url"], config["api_key"], config["model"], cache_path=cache_path)


def client_from_env(env: Mapping[str, str] | None = None, *,
                    cache_path: Path | str | None = None) -> VisionClient | None:
    """开关打开且端点 / key / 模型齐全时构造客户端；否则返回 None（不启用看图）。

    中文：默认把成功描述持久化到 ``<HERMES_HOME>/watchers/qq/vision_cache.json``；
    没有 HERMES_HOME 时仅用内存缓存。显式传 ``cache_path`` 可覆盖（测试用临时文件）。
    """
    config = resolve_vision_config(env)
    if config is None:
        return None
    path = default_cache_path(env) if cache_path is None else cache_path
    return VisionClient.from_config(config, cache_path=path)


def _call_describe(describe: Callable[..., str | None], url: str, key: str) -> str | None:
    """调用 describe：支持 ``cache_key`` 参数的客户端传 key，兼容只接受一个 url 的回调。"""
    if key:
        try:
            params = inspect.signature(describe).parameters
        except (TypeError, ValueError):
            params = {}
        if "cache_key" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return describe(url, cache_key=key)
    return describe(url)


def _image_entry(entry: Any, key_hint: Any = None) -> tuple[str, str]:
    """把 ``meta.images`` 的一项（URL 字符串或描述字典）归一成 ``(url, cache_key)``。"""
    if isinstance(entry, dict):
        url = str(entry.get("url") or "").strip()
        key = str(entry.get("cache_key") or entry.get("key") or "").strip()
        if not key:
            key = image_cache_key(url, entry.get("file"), entry.get("file_unique"))
        return url, key
    url = entry.strip() if isinstance(entry, str) else ""
    key = key_hint.strip() if isinstance(key_hint, str) else ""
    if url and not key:
        key = image_cache_key(url=url)
    return url, key


def enrich_text(text: str, images: list[Any] | None, describe: Callable[..., str | None],
                *, max_images: int = MAX_IMAGES, image_keys: list[Any] | None = None) -> str:
    """把 ``text`` 里的 ``[图片]`` 占位按 ``images`` 顺序替换为 ``[图片: 描述]``。

    中文：``images`` 与 ``[图片]`` 占位一一对应（由 ``qq.image_segments`` 按消息段顺序提取）；
    每项可以是 URL 字符串、``None`` 或 ``{url, file, file_unique}`` 字典；``image_keys`` 是与
    ``images`` 等长的分级缓存 key 列表。没有 URL、超出前 ``max_images`` 张、描述为空或
    ``describe`` 抛异常时一律保留原 ``[图片]``。
    """
    if not isinstance(text, str) or "[图片]" not in text or not isinstance(images, list) or not images:
        return text
    pieces: list[str] = []
    cursor = 0
    for index, match in enumerate(re.finditer(r"\[图片\]", text)):
        pieces.append(text[cursor:match.start()])
        replacement = "[图片]"
        if index < len(images) and index < max_images:
            key_hint = image_keys[index] if isinstance(image_keys, list) and index < len(image_keys) else None
            url, key = _image_entry(images[index], key_hint)
            if url:
                try:
                    description = _call_describe(describe, url, key)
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


def enrich_event(event: dict[str, Any], describe: Callable[..., str | None],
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
    raw_keys = meta.get("image_keys")
    keys = raw_keys if isinstance(raw_keys, list) else None
    enriched = enrich_text(text, images, describe, max_images=max_images, image_keys=keys)
    if enriched == text:
        return event
    updated = dict(event)
    updated["text"] = enriched
    return updated
