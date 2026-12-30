"""Telegram 短闲聊拆段工具。

职责：把简短的闲聊回复按空行（双换行）拆成 2–4 个非空段落，交给适配器逐条发送，
配合 ``human_delay`` 模拟真人连续发消息的节奏。

边界：只处理纯闲聊文本；超长文本（> ``max_chars``）、段落数不在 2..``max_parts``、
或包含代码块、Markdown 标题、列表、引用块、表格、``<details>`` 等结构化内容时
一律返回 ``None``，让调用方继续走原有的整条发送逻辑，避免破坏工作汇报、长文和代码。
"""

from __future__ import annotations

import re

# 按空行拆分：至少两个换行，中间允许夹杂空白（空格/制表符）。
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")

# 结构化行首标记：Markdown 标题、无序列表（- / *）、有序列表（1. 等）、引用块（> ）。
_STRUCTURED_LINE_RE = re.compile(
    r"^\s*(?:"
    r"#{1,6}\s"
    r"|[-*]\s"
    r"|\d+\.\s"
    r"|>\s"
    r")",
    re.MULTILINE,
)

# Markdown 表格分隔行，如 |---|---| 或 | --- | --- |。
_TABLE_SEP_RE = re.compile(r"\|\s*:?-{3,}:?\s*\|")

# <details> / </details> 折叠标签。
_DETAILS_RE = re.compile(r"</?details\b", re.IGNORECASE)


def split_casual_paragraphs(text: str, *, max_chars: int = 1200, max_parts: int = 4) -> list[str] | None:
    """把短闲聊按空行拆成 2..``max_parts`` 段；任一条件不满足时返回 ``None``。

    返回的每个段落都已去除首尾空白，且全部非空。
    """
    if not isinstance(text, str):
        return None
    # 长文本优先走原有整条/分块逻辑，避免把长文、小说正文拆碎。
    if len(text) > max_chars:
        return None
    # 代码块与结构化内容不拆：这些内容的空行往往有语义。
    if "```" in text or _STRUCTURED_LINE_RE.search(text) or _TABLE_SEP_RE.search(text) or _DETAILS_RE.search(text):
        return None
    parts = [part.strip() for part in _PARAGRAPH_SPLIT_RE.split(text) if part.strip()]
    if len(parts) < 2 or len(parts) > max_parts:
        return None
    return parts
