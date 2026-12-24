"""The watcher daemon: one resident host process that never runs a conversation loop.

Started detached by ``watcher_tool`` (``python -m tools.watchers.daemon <kind> --home <dir>``),
it loops::

    event  = await adapter.next_event()        # blocks; zero tokens while it waits
    choice = reflex.decide(event, recent)       # at most one stateless small-model call
    reflex  -> await adapter.present(reply)     # answered on the channel, the main session stays asleep
    escalate-> spool.append_event(...)          # one line; the gateway wakes the main session with it

It has no turn budget to run out of and no subagent stall monitor to trip: nothing here calls a
model unless an event arrives, and a failing event is counted and skipped, never fatal. ``stop``
is a SIGTERM from ``watcher_tool``; the daemon then writes ``state: stopped`` and exits.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Callable

HEARTBEAT_S = 15.0
FAILURE_SLEEP_S = 1.0
_TOKEN_ENV = "TOHKA_MCP_TOKEN"

if __package__ in (None, ""):  # run as a file by a daemon launched from the checkout root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_adapter(kind: str, server_url: str = "") -> Any:
    """The kind's adapter with what the tool may pass on the command line (no credential:
    the channel token, when there is one, is read from the environment)."""
    from tools.watchers import load_adapter
    return load_adapter(kind)(server_url=server_url, token=os.environ.get(_TOKEN_ENV, ""))


class WatcherDaemon:
    def __init__(self, *, kind: str, directory: Path, adapter: Any,
                 decide: Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]] | None = None,
                 heartbeat_s: float = HEARTBEAT_S, sleep: Callable[[float], Any] = asyncio.sleep,
                 clock: Callable[[], float] = time.time, mono: Callable[[], float] = time.monotonic) -> None:
        from tools.watchers import reflex, spool
        self._spool = spool
        self._reflex = reflex
        self.kind = kind
        self.directory = Path(directory)
        self.adapter = adapter
        self._decide_fn = decide if decide is not None else reflex.decide
        self._heartbeat_s = heartbeat_s
        self._sleep = sleep
        self._clock = clock
        self._mono = mono
        self._stopping = asyncio.Event()
        self._recent: list[dict[str, Any]] = []
        self.counters = {"reflex": 0, "escalate": 0, "failed": 0, "ignored": 0}
        self.last_event_at: float | None = None
        self.last_error: str | None = None
        self.handled: list[dict[str, Any]] = []  # what ``handle`` did, for tests and diagnostics

    def request_stop(self) -> None:
        self._stopping.set()

    def _recent_push(self, entry: dict[str, Any]) -> None:
        self._recent.append(entry)
        del self._recent[:-self._reflex.RECENT_LINES]

    async def handle(self, event: dict[str, Any]) -> str:
        """Route one event. ``"reflex"``, ``"escalate"`` or ``"failed"``: never raises."""
        source = str(event.get("source") or "system")
        self.last_event_at = self._clock()
        try:
            choice = await asyncio.to_thread(self._decide_fn, event, list(self._recent))
            if choice.get("route") == "reflex" and isinstance(choice.get("reply"), dict):
                reply = choice["reply"]
                await self.adapter.present(reply, pet=source == "pet")
                self.counters["reflex"] += 1
                outcome = "reflex"
            else:
                self._spool.append_event(self.directory, {
                    "intent": choice.get("intent") or f"{source} event",
                    "context": choice.get("context") or "",
                    "cue": choice.get("cue") or ""})
                self.counters["escalate"] += 1
                if source == "error":  # nobody answers an error on the channel: no thinking pose
                    await self.adapter.hold(False)
                outcome = "escalate"
            self.last_error = None
        except Exception as exc:
            self.counters["failed"] += 1
            self.last_error = type(exc).__name__
            outcome = "failed"
        if source in ("user", "chat"):
            self._recent_push({"source": source, "text": str(event.get("text") or "")[:200], "zh": outcome})
        if outcome == "reflex" and source in ("user", "chat"):
            self._recent_push({"source": "tohka", "text": reply.get("ja"), "zh": reply.get("zh")})
        self.handled.append({"source": source, "outcome": outcome})
        del self.handled[:-50]
        return outcome

    def _beat(self, state: str = "running") -> None:
        status = {"kind": self.kind, "pid": os.getpid(), "pid_start": self._spool.process_start(os.getpid()),
                  "state": state, "heartbeat_at": self._clock(), "counters": dict(self.counters),
                  "last_event_at": self.last_event_at, "last_error": self.last_error,
                  "connected": bool(getattr(self.adapter, "connected", False)),
                  "reconnects": int(getattr(self.adapter, "reconnects", 0))}
        try:
            self._spool.write_status(self.directory, **status)
        except OSError:
            pass  # an unwritable state directory costs the status line, not the daemon

    async def run(self) -> None:
        self._beat()
        try:
            try:
                endpoint = self._reflex.endpoint_summary()
            except Exception:
                endpoint = {}
            self._spool.write_status(self.directory, started_at=self._clock(), endpoint=endpoint)
            if hasattr(self.adapter, "start"):
                self.adapter.start()
            while not self._stopping.is_set():
                # Stop is noticed at once: the wait on the channel and the stop flag race.
                pending = asyncio.ensure_future(self.adapter.next_event())
                stopping = asyncio.ensure_future(self._stopping.wait())
                try:
                    done, _ = await asyncio.wait({pending, stopping}, timeout=self._heartbeat_s,
                                                return_when=asyncio.FIRST_COMPLETED)
                    if pending not in done:
                        pending.cancel()
                        with contextlib.suppress(asyncio.CancelledError, Exception):
                            await pending
                        if stopping in done:
                            break
                        self._beat()  # nothing arrived for a heartbeat interval: still alive
                        continue
                    try:
                        event = pending.result()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self.counters["failed"] += 1
                        self.last_error = type(exc).__name__
                        self._beat()
                        await self._sleep(FAILURE_SLEEP_S)
                        continue
                finally:
                    stopping.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stopping
                await self.handle(event)
                self._beat()
        finally:
            try:
                await self.adapter.close()
            finally:
                self._beat("stopped")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one watcher daemon (started by the watcher tool).")
    parser.add_argument("kind", help="watcher kind (tohka, ...)")
    parser.add_argument("--home", required=True, help="the watcher's state directory")
    parser.add_argument("--server-url", default="", help="the channel's server URL (never a credential)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    directory = Path(args.home)
    adapter = build_adapter(args.kind, args.server_url)
    daemon = WatcherDaemon(kind=args.kind, directory=directory, adapter=adapter)

    async def _run() -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError, RuntimeError):  # not every platform has these signals
                loop.add_signal_handler(sig, daemon.request_stop)
        await daemon.run()

    asyncio.run(_run())
    return 0


if __name__ == "__main__":
    sys.exit(main())
