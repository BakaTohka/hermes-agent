"""陪看模式（Watch-Together）事件桥：透传/包装本地 VLM 的 ``<watch_event>`` XML。

【中文说明】
职责：处理 Tohka 后端注入的 ``source="watch"`` 事件。画面描述、平淡过滤与 90 秒冷却都已在
桌宠端本地 VLM 完成，本模块不再在 VPS 侧拉图或调用视觉模型，只做两件事：

1. ``build_report(event)``：解析上游发来的 ``<watch_event ...>...</watch_event>`` XML 并原样
   透传（补一个 ``<hint>`` 子节点，提示按需回调拉原图、桌宠搭话方式与 Telegram 静默规则），
   组装成 spool 上报记录唤醒主会话；上游不是合法 XML（旧版纯文本或异常）时，安全转义并包进
   ``<watch_event>``，保证主会话拿到的永远是结构清晰、可解析的 XML。
2. ``fetch_watch_frame(frame_id)``：按需回调 ``GET /api/watch/frame/{frame_id}`` 拉取 JPEG
   原图，仅在主会话确实需要细看时调用；帧只在内存中处理，不落盘、不写日志。

边界：
- XML 解析失败、字段缺失、内容过长都不抛异常：能解析就透传，不能解析就降级包装为合法 XML；
- 事件总长限制在 spool ``raw`` 字段上限（1000）以内，超长时只保留截断后的 desc/cue 重建；
- 日志只记状态码 / 异常类型名，不记帧字节、base64 或事件原文。
"""

from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from typing import Any, Mapping
from urllib.parse import quote

import httpx

# 事件来源名（与后端 watch.py 的 source="watch" 对齐）。
WATCH_SOURCE = "watch"
# 拉帧接口路径、超时、帧大小上限（与后端 4MB 上限一致）。
FRAME_PATH = "/api/watch/frame/"
FRAME_TIMEOUT_S = 6.0
MAX_FRAME_BYTES = 4 * 1024 * 1024
# 上报 XML 总长上限：spool 的 raw 字段上限为 1000，留出余量避免被截断成非法 XML。
MAX_EVENT_CHARS = 900
# 从 XML / 旧版文本中提取的字段长度上限。
# 上游 Tohka 的 XML 用 <scene>/<cue>/<error> 标签；同时兼容旧版 <desc>/<description>/<summary>。
DESC_LIMIT = 200
CUE_LIMIT = 80
ERROR_LIMIT = 200
RAW_TEXT_LIMIT = 300
LEGACY_TEXT_LIMIT = 600
# 匹配上游事件文本里完整的一段 <watch_event ...>...</watch_event>（可能夹在提示语之间）。
_EVENT_BLOCK_RE = re.compile(r"<watch_event\b[^>]*>.*?</watch_event>", re.DOTALL | re.IGNORECASE)
# frame_id 只允许常见安全字符，防止拼进 URL 时出现路径穿越。
_FRAME_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
_FRAME_ID_IN_TEXT_RE = re.compile(r"/api/watch/frame/([A-Za-z0-9._-]{1,80})")
_TRIGGER_IN_TEXT_RE = re.compile(r"trigger\s*=\s*(auto|quick)", re.IGNORECASE)

log = logging.getLogger(__name__)


def _clean_text(value: Any, limit: int) -> str:
    """折叠空白并截断到 limit 个字符；空值返回空串。"""
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _local_tag(tag: Any) -> str:
    """取 XML 标签的本地名（去掉命名空间并转小写），便于兼容 ``{ns}desc`` 这类写法。"""
    return str(tag or "").split("}", 1)[-1].strip().lower()


def _server_base_url(explicit: str = "") -> str:
    """解析 Tohka 后端基地址（去掉末尾 ``/``）：显式参数 → ``TOHKA_SERVER_URL`` → ``TOHKA_MCP_URL``。

    中文：daemon 会把适配器的 server_url 作为 explicit 传入；单独调用 normalize/build_report 时
    退回环境变量，都没有则返回空串（此时 <inspect_api> 只能保留相对路径）。
    """
    base = str(explicit or os.environ.get("TOHKA_SERVER_URL") or "").strip().rstrip("/")
    if base:
        return base
    mcp = str(os.environ.get("TOHKA_MCP_URL") or "").strip()
    if mcp:
        # 延迟导入，避免与 tohka 适配器模块产生加载期循环依赖
        from tools.watchers.tohka import server_url_from_mcp
        return server_url_from_mcp(mcp).rstrip("/")
    return ""


def _frame_url(frame_id: str, base_url: str = "") -> str:
    """把 frame_id 拼成可访问的原图地址：有基地址时补全为完整 URL，否则退回相对路径。

    中文：frame_id 非法或缺失时返回空串（绝不产出带 ``{frame_id}`` 占位符的地址）。
    """
    frame = str(frame_id or "").strip()
    if not _FRAME_ID_RE.fullmatch(frame):
        return ""
    base = _server_base_url(base_url)
    path = FRAME_PATH + quote(frame, safe="")
    return base + path if base else path


def _hint_text(frame_id: str = "", base_url: str = "") -> str:
    """生成写入 XML 的简短操作提示：按需拉原图、桌宠搭话、Telegram 静默（单句，不重复画面）。

    中文：拿不到可用原图地址（frame_id 缺失）时不写拉图提示，也不留 ``{frame_id}`` 占位符。
    """
    url = _frame_url(frame_id, base_url)
    if url:
        return f"细看原图 GET {url}；桌宠 tohka_speak 搭话，Telegram 回 [SILENT]。"
    return "桌宠 tohka_speak 搭话，Telegram 回 [SILENT]。"


def fetch_watch_frame(frame_id: str, *, server_url: str = "", token: str = "",
                      timeout: float = FRAME_TIMEOUT_S,
                      transport: httpx.BaseTransport | None = None) -> bytes | None:
    """按需从 Tohka 后端拉一帧 JPEG：成功返回内存 bytes，404/超时/异常返回 None。

    中文：GET ``{server_url}/api/watch/frame/{frame_id}``，有 token 时带 Bearer 认证。
    server_url / token 未显式传入时从 ``TOHKA_SERVER_URL`` / ``TOHKA_MCP_TOKEN`` 兜底读取。
    不打印、不落盘帧内容；日志只含状态码或异常类型名。
    """
    base = str(server_url or os.environ.get("TOHKA_SERVER_URL") or "").strip().rstrip("/")
    auth = str(token or os.environ.get("TOHKA_MCP_TOKEN") or "").strip()
    frame = str(frame_id or "").strip()
    if not base or not _FRAME_ID_RE.fullmatch(frame):
        return None
    url = base + FRAME_PATH + quote(frame, safe="")
    headers = {"Accept": "image/jpeg"}
    if auth:
        headers["Authorization"] = f"Bearer {auth}"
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


def _parse_xml(block: str) -> ET.Element | None:
    """解析一段 XML 并要求根节点是 ``watch_event``；不合法或根节点不符时返回 None。"""
    try:
        root = ET.fromstring(block)
    except ET.ParseError:
        return None
    if not isinstance(root.tag, str) or _local_tag(root.tag) != "watch_event":
        return None
    return root


def _attr(root: ET.Element, *names: str) -> str:
    """按候选名字（大小写不敏感）读取根节点属性；没有时返回空串。"""
    lowered = {str(key).lower(): value for key, value in root.attrib.items()}
    for name in names:
        value = str(lowered.get(name.lower(), "") or "").strip()
        if value:
            return value
    return ""


def _child_text(root: ET.Element, names: tuple[str, ...]) -> str:
    """取第一个匹配名字的子节点全文（含嵌套文本）；没有时返回空串。"""
    for child in list(root):
        if _local_tag(child.tag) in names:
            text = "".join(child.itertext()).strip()
            if text:
                return text
    return ""


def _build_compact_xml(frame_id: str, trigger: str, change: str, desc: str, cue: str,
                       error: str, raw_text: str, degraded: bool,
                       base_attrs: Mapping[str, str] | None = None,
                       base_url: str = "") -> str:
    """用已知字段重建一份紧凑且合法的 ``<watch_event>``（用于旧版文本或超长事件）。

    中文：所有文本都经 ElementTree 转义写入，保证结果一定可解析；``<scene>`` 是画面主字段，
    任何情况下都优先保留（超长时截断而不是删除），其次保留 ``<cue>``、``<error>``、
    ``<inspect_api>`` 与 ``<hint>``，确保主会话不会拿到只剩 ``<hint>`` 的空壳事件。
    ``<inspect_api>`` 用 ``_frame_url`` 生成完整 URL（无 frame_id 时不写该节点）。
    """
    # 复制上游属性（worth / captured_at 等），但用提取出的规范值覆盖关键字段
    attrs: dict[str, str] = {}
    for key, value in (base_attrs or {}).items():
        text = str(value or "").strip()
        if text and str(key).lower() not in ("legacy", "trigger", "frame_id", "change"):
            attrs[str(key)] = text
    attrs["trigger"] = trigger or "auto"
    if frame_id:
        attrs["frame_id"] = frame_id
    if change:
        attrs["change"] = change
    if degraded:
        attrs["legacy"] = "true"
    root = ET.Element("watch_event", attrs)
    if desc:
        ET.SubElement(root, "scene").text = desc
    if cue:
        ET.SubElement(root, "cue").text = cue
    if raw_text:
        ET.SubElement(root, "raw").text = raw_text
    if error:
        ET.SubElement(root, "error").text = error
    url = _frame_url(frame_id, base_url)
    if url:
        ET.SubElement(root, "inspect_api").text = url
    ET.SubElement(root, "hint").text = _hint_text(frame_id, base_url)
    xml = ET.tostring(root, encoding="unicode")
    if len(xml) <= MAX_EVENT_CHARS:
        return xml
    # 极端情况仍超长：先丢 raw/error，再按剩余预算截断 scene，scene 永不为空
    for tag in ("raw", "error"):
        for child in list(root):
            if _local_tag(child.tag) == tag:
                root.remove(child)
    xml = ET.tostring(root, encoding="unicode")
    if len(xml) <= MAX_EVENT_CHARS:
        return xml
    scene_el = next((c for c in list(root) if _local_tag(c.tag) == "scene"), None)
    if scene_el is not None:
        overflow = len(xml) - MAX_EVENT_CHARS
        keep = max(1, len(scene_el.text or "") - overflow)
        scene_el.text = (scene_el.text or "")[:keep].rstrip() or "…"
    return ET.tostring(root, encoding="unicode")


# 压缩时优先丢弃的“大块辅助节点”：无障碍文本与近期背景很长，但不是画面本体
_AUX_TAGS = ("ui_context", "recent_background")
# 文本节点截断上限（按本地标签名小写匹配）
_TEXT_LIMITS = {
    "scene": DESC_LIMIT, "desc": DESC_LIMIT, "description": DESC_LIMIT, "summary": DESC_LIMIT,
    "cue": CUE_LIMIT, "comment": CUE_LIMIT, "line": CUE_LIMIT,
    "error": ERROR_LIMIT, "raw": RAW_TEXT_LIMIT,
}


def _compact_xml(root: ET.Element) -> None:
    """原地压缩 XML 树：去掉缩进换行与首尾空白，多个 ``<hint>`` 只留第一个，清掉空节点。

    中文：上游 XML 常带多行缩进，``ET.tostring`` 会原样保留这些空白，既占 token 又显杂乱；
    这里统一清成单行紧凑结构。``<scene>`` 即使暂时为空也保留，避免画面节点被误删。
    """
    for elem in root.iter():
        if elem.text is not None:
            elem.text = elem.text.strip() or None
        if elem.tail is not None:
            elem.tail = elem.tail.strip() or None
    seen_hint = False
    for child in list(root):
        name = _local_tag(child.tag)
        if name == "hint":
            if seen_hint:
                root.remove(child)
                continue
            seen_hint = True
        elif name != "scene" and len(child) == 0 and not (child.text or "").strip():
            root.remove(child)


def _set_hint(root: ET.Element, frame_id: str, base_url: str = "") -> None:
    """确保 XML 里有且只有一个 ``<hint>``，并写入最新的简短提示语。"""
    hint = None
    for child in list(root):
        if _local_tag(child.tag) == "hint":
            if hint is None:
                hint = child
            else:
                root.remove(child)
    if hint is None:
        hint = ET.SubElement(root, "hint")
    hint.text = _hint_text(frame_id, base_url)


def _fix_inspect_api(root: ET.Element, frame_id: str, base_url: str = "") -> None:
    """把 ``<inspect_api>`` 规范成完整可访问 URL，并消除未替换的 ``{frame_id}`` 占位符。

    中文：优先保留上游给出的绝对地址（http/https 且无占位符）；否则用 ``_frame_url`` 按
    frame_id + 基地址重算。frame_id 缺失时删除该节点，绝不把半截相对路径或占位符交给主会话。
    """
    nodes = [child for child in list(root) if _local_tag(child.tag) == "inspect_api"]
    for extra in nodes[1:]:
        root.remove(extra)
    node = nodes[0] if nodes else None
    existing = "".join(node.itertext()).strip() if node is not None else ""
    if frame_id:
        existing = existing.replace("{frame_id}", frame_id)
    if node is not None and existing.startswith(("http://", "https://")) and "{" not in existing:
        node.text = existing
        return
    url = _frame_url(frame_id, base_url)
    if not url:
        if node is not None:
            root.remove(node)
        return
    if node is None:
        node = ET.SubElement(root, "inspect_api")
    node.text = url


def _fit_event_xml(root: ET.Element, *, frame_id: str, trigger: str, change: str,
                   desc: str, cue: str, error: str, raw_text: str,
                   degraded: bool, base_url: str = "") -> str:
    """把已解析/构造的 ``<watch_event>`` 压进 MAX_EVENT_CHARS，且绝不无声丢掉 ``<scene>``。

    中文：按优先级逐级裁剪，避免旧实现“直接重建只带 desc/cue 的紧凑 XML”把
    ``<scene>``/``<error>``/``<inspect_api>`` 全部丢掉：
    1. 先删大块辅助节点 ``<ui_context>``、``<recent_background>``；
    2. 再按上限截断各文本节点（scene/cue/error/raw）；
    3. 若上游只有属性/无场景子节点但提取到了画面文本，补一个 ``<scene>`` 兜底；
    4. 仍超长才用紧凑结构重建（保留 scene/cue/error/inspect_api/hint）。
    """
    # 0) 上游把画面只放在属性里（没有 scene/desc 子节点）时先补 <scene>，
    #    保证无论后续是否触发裁剪，主会话始终能读到画面
    has_scene_node = any(
        _local_tag(child.tag) in ("scene", "desc", "description", "summary")
        for child in list(root)
    )
    if not has_scene_node and desc:
        ET.SubElement(root, "scene").text = desc

    xml = ET.tostring(root, encoding="unicode")
    if len(xml) <= MAX_EVENT_CHARS:
        return xml

    # 1) 丢弃辅助大节点，保留画面/引子/错误等核心信息
    for child in list(root):
        if _local_tag(child.tag) in _AUX_TAGS:
            root.remove(child)
    xml = ET.tostring(root, encoding="unicode")
    if len(xml) <= MAX_EVENT_CHARS:
        return xml

    # 2) 截断文本节点，避免单个超长 scene/raw 撑爆上限
    for child in list(root):
        name = _local_tag(child.tag)
        if name in _TEXT_LIMITS:
            child.text = _clean_text("".join(child.itertext()), _TEXT_LIMITS[name])
    xml = ET.tostring(root, encoding="unicode")
    if len(xml) <= MAX_EVENT_CHARS:
        return xml

    # 4) 仍超长：紧凑重建（scene 优先保留）
    return _build_compact_xml(frame_id, trigger, change, desc, cue, error, raw_text,
                              degraded=degraded, base_attrs=dict(root.attrib),
                              base_url=base_url)


def normalize_watch_event(event: Mapping[str, Any], *, base_url: str = "") -> dict[str, Any]:
    """把一条 ``source="watch"`` 事件规范成合法的 ``<watch_event>`` XML 与提取字段。

    中文：返回值字段：
    - ``xml``：最终上报的 XML 字符串（已含 ``<hint>`` 与完整 ``<inspect_api>``，长度受
      MAX_EVENT_CHARS 约束）；
    - ``frame_id`` / ``trigger`` / ``desc`` / ``cue`` / ``error``：供上报记录与近期背景历史使用；
    - ``passthrough``：上游文本本身就是合法 ``<watch_event>`` XML 时为 True；
    - ``degraded``：走了旧版文本 / 异常兜底包装时为 True。

    流程：
    1. 从事件文本中截出 ``<watch_event ...>...</watch_event>`` 并解析；解析成功则保留其
       属性和子节点（透传）；
    2. 解析失败（旧版纯文本、XML 未闭合、根节点不对等）则把文本安全转义后包进
       ``<watch_event><raw>...</raw></watch_event>``；
    3. 统一后处理：更新唯一 ``<hint>``、把 ``<inspect_api>`` 补全为完整 URL（消除占位符）、
       压缩空白成单行；
    4. 结果超过 MAX_EVENT_CHARS 时按优先级裁剪（先删辅助节点、再截断文本、最后紧凑重建），
       ``<scene>`` 画面始终保留，避免被 spool 截断成半截非法 XML 或无声丢失。
    """
    raw_meta = event.get("meta")
    meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
    text = str(event.get("text") or "").strip()
    frame_id = str(meta.get("frame_id") or "").strip()
    if not frame_id:
        match = _FRAME_ID_IN_TEXT_RE.search(text)
        frame_id = match.group(1) if match else ""
    trigger = str(meta.get("trigger") or "").strip().lower()
    if trigger not in ("auto", "quick"):
        match = _TRIGGER_IN_TEXT_RE.search(text)
        trigger = match.group(1).lower() if match else "auto"
    change = str(meta.get("change") if meta.get("change") is not None else "").strip()

    block = _EVENT_BLOCK_RE.search(text)
    root = _parse_xml(block.group(0)) if block else None
    passthrough = root is not None
    degraded = False
    error = ""
    raw_text = ""

    if root is None:
        # 旧版或异常事件：安全包装成合法 XML，原文放进 <raw>，不丢信息也不破坏结构。
        degraded = True
        legacy_text = _clean_text(text, LEGACY_TEXT_LIMIT) or "（上游未提供画面文本）"
        desc = _clean_text(text, DESC_LIMIT)
        cue = ""
        raw_text = legacy_text
        attrs = {"trigger": trigger or "auto", "legacy": "true"}
        if frame_id:
            attrs["frame_id"] = frame_id
        if change:
            attrs["change"] = change
        root = ET.Element("watch_event", attrs)
        ET.SubElement(root, "raw").text = legacy_text
    else:
        # 上游已给出结构化 XML：属性/子节点缺省时用 meta 与文本兜底补齐提取字段。
        frame_id = frame_id or _attr(root, "frame_id", "frameId", "id")
        trigger = _attr(root, "trigger") or trigger
        change = _attr(root, "change") or change
        # 关键：Tohka 后端用 <scene> 写画面描述，必须和旧版 desc/description/summary 一样识别，
        # 否则 context 会出现“画面：”空白，超长重建时还会把画面整段丢掉。
        desc = _clean_text(
            _child_text(root, ("scene", "desc", "description", "summary"))
            or _attr(root, "scene", "desc", "description"),
            DESC_LIMIT,
        )
        cue = _clean_text(_child_text(root, ("cue", "comment", "line")) or _attr(root, "cue"),
                          CUE_LIMIT)
        error = _clean_text(_child_text(root, ("error",)) or _attr(root, "error"), ERROR_LIMIT)
        raw_text = _clean_text(_child_text(root, ("raw",)), RAW_TEXT_LIMIT)

    # 统一后处理（透传与降级两条路径一致）：唯一 hint + 完整 inspect_api + 单行紧凑 XML
    _set_hint(root, frame_id, base_url)
    _fix_inspect_api(root, frame_id, base_url)
    _compact_xml(root)

    xml = _fit_event_xml(root, frame_id=frame_id, trigger=trigger, change=change,
                         desc=desc, cue=cue, error=error, raw_text=raw_text,
                         degraded=degraded, base_url=base_url)

    return {"xml": xml, "frame_id": frame_id, "trigger": trigger or "auto",
            "desc": desc, "cue": cue, "error": error,
            "passthrough": passthrough, "degraded": degraded}


def summarize_xml(xml: str) -> str:
    """从已规范化的 ``<watch_event>`` XML 里抽一行简短摘要（画面 + 引子），供 daemon 记近期历史。

    中文：daemon 不再拿到外层 context 字段，历史摘要直接从 raw XML 提取；无内容时返回空串。
    """
    root = _parse_xml(str(xml or ""))
    if root is None:
        return ""
    desc = _clean_text(_child_text(root, ("scene", "desc", "description", "summary")), DESC_LIMIT)
    cue = _clean_text(_child_text(root, ("cue", "comment", "line")), CUE_LIMIT)
    if not desc and not cue:
        return ""
    return f"画面：{desc}" + (f"；引子：{cue}" if cue else "")


def build_report(event: Mapping[str, Any], *, base_url: str = "") -> dict[str, str]:
    """把 watch 事件转成 spool 上报记录：只留极简 ``intent`` 与紧凑 ``raw`` XML，不重复画面。

    中文：主会话会收到 ``[WATCHER tohka]`` JSON，其中 ``raw`` 就是单行 ``<watch_event>``
    XML（内含 ``<scene>``、``<cue>``、完整 ``<inspect_api>`` 与一句 ``<hint>``）。画面描述与
    引子只在 XML 里出现一次，外层不再重复 ``context``/``cue`` 字段以省 token。
    """
    info = normalize_watch_event(event, base_url=base_url)
    intent = "watch: 读 raw 中 XML，在桌宠用 tohka_speak 搭话，Telegram 回 [SILENT]"
    return {"intent": intent, "raw": info["xml"]}
