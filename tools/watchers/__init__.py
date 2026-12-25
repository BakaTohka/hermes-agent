"""Zero-token watcher daemons behind the ``watcher`` tool.

A watcher is ONE resident host process (``daemon.py``) that blocks on a live channel, answers
what needs no main-session memory itself (``reflex.py``, one stateless small-model call) and
writes everything else as one line into a spool (``spool.py``). The gateway's notification loop
drains that spool onto ``process_registry.completion_queue`` as ``watcher_event`` events, which
wake the main session as a single ``[WATCHER <kind>] {...}`` line.

An adapter (``tohka.py``, later ``qq.py``) owns one channel:

    kind            the adapter's name (``watcher(kind=...)``)
    next_event()    await the next event; ``{"source": str, "text": str, "meta": dict}``. Blocks
                    with no model call, reconnects by itself, and only returns when the daemon
                    should stop.
    present(reply)  show a reflex-layer answer (``ja``/``zh`` speech plus its ``cue``).
    hold(active)    the channel's "thinking" cue.
    close()         release the connection.

Nothing here keeps a conversation: the daemon never resumes, so it has no turn budget.
"""

from __future__ import annotations

from typing import Any

# kind -> adapter module. ``qq`` listens to the whitelisted QQ groups over OneBot 11; its daemon never
# speaks (only the main session sends, through the watcher tool's action="send").
# 中文：kind -> 适配器模块。qq 监听白名单内的 QQ 群（OneBot 11），daemon 自己绝不发言
# （只有主会话能通过 watcher 工具的 action="send" 发消息）。
ADAPTER_MODULES = {"tohka": "tools.watchers.tohka", "qq": "tools.watchers.qq"}
UNKNOWN_KIND = "Unknown watcher kind '{kind}'. Available: {kinds}."


def load_adapter(kind: str) -> Any:
    """The adapter class registered for *kind* (``ValueError`` for any other name)."""
    from importlib import import_module
    module_name = ADAPTER_MODULES.get(kind)
    if module_name is None:
        raise ValueError(UNKNOWN_KIND.format(kind=kind, kinds=", ".join(sorted(ADAPTER_MODULES))))
    module = import_module(module_name)
    if getattr(module, "AVAILABLE", True) is False:
        raise NotImplementedError(f"the {kind} watcher has no listener yet")
    return module.Adapter
