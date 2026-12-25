"""The QQ channel: reserved for a ``qq-watcher``.

Not implemented. ``tools.watchers.load_adapter("qq")`` raises ``NotImplementedError`` here, and
``watcher(action="start", kind="qq")`` reports it as unavailable rather than starting anything.

An adapter is one class named ``Adapter`` with the three methods ``tools.watchers`` documents
(``await next_event()`` -> ``{"source", "text", "priority", "meta"}``, ``await present(reply)`` and
``await close()``), plus ``kind = "qq"``. ``reflex.decide`` routes a ``user`` or ``chat`` event
through the one-shot filter and everything else straight to the main session, so a QQ adapter
only has to normalize what it receives and deliver what it answers.

【中文说明】
职责：QQ 频道，预留给 ``qq-watcher``，目前尚未实现。
- ``load_adapter("qq")`` 在这里抛出 NotImplementedError，于是 ``watcher(action="start", kind="qq")``
  会把它报告为“不可用”，不会启动任何进程。
- 适配器的约定：模块里有一个名为 ``Adapter`` 的类，带 ``kind = "qq"`` 以及 ``next_event`` /
  ``present`` / ``close`` 三个方法（见 ``tools/watchers/__init__.py``）。
- ``reflex.decide`` 会把 user / chat 事件送进一次性过滤，其余事件直接上报主会话，
  所以 QQ 适配器只需要把收到的事件标准化，并把应答发出去。
"""

from __future__ import annotations

from typing import Any

# Set to True once a QQ listener exists; until then ``watcher(kind="qq")`` reports it unavailable.
# 有 QQ 监听器之后改为 True；在此之前 watcher(kind="qq") 报告为不可用。
AVAILABLE = False


class QQAdapter:
    """Placeholder until a QQ listener exists.

    中文：占位类，构造时即抛出 NotImplementedError。
    """

    kind = "qq"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("the qq watcher has no adapter yet")


Adapter = QQAdapter
