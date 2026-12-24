"""The QQ channel: reserved for a ``qq-watcher``.

Not implemented. ``tools.watchers.load_adapter("qq")`` raises ``NotImplementedError`` here, and
``watcher(action="start", kind="qq")`` reports it as unavailable rather than starting anything.

An adapter is one class named ``Adapter`` with the three methods ``tools.watchers`` documents
(``await next_event()`` -> ``{"source", "text", "priority", "meta"}``, ``await present(reply)`` and
``await close()``), plus ``kind = "qq"``. ``reflex.decide`` routes a ``user`` or ``chat`` event
through the one-shot filter and everything else straight to the main session, so a QQ adapter
only has to normalize what it receives and deliver what it answers.
"""

from __future__ import annotations

from typing import Any

# Set to True once a QQ listener exists; until then ``watcher(kind="qq")`` reports it unavailable.
AVAILABLE = False


class QQAdapter:
    """Placeholder until a QQ listener exists."""

    kind = "qq"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("the qq watcher has no adapter yet")


Adapter = QQAdapter
