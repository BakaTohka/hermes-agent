"""The watcher daemon: one resident host process that never runs a conversation loop.

Started detached by ``watcher_tool`` (``python -m tools.watchers.daemon <kind> --home <dir>``),
it loops::

    event  = await adapter.next_event()        # blocks; zero tokens while it waits
    choice = reflex.decide(event, recent)       # at most one stateless small-model call
    reflex  -> await adapter.present(reply)     # answered on the channel, the main session stays asleep
    escalate-> spool.append_event(...)          # one line; the gateway wakes the main session with it
    and every HERMES_WATCHER_SYNC_EVERY listener turns answered locally, one sync line
    (what was said, as a one-line FYI nobody has to answer)

It has no turn budget to run out of and no subagent stall monitor to trip: nothing here calls a
model unless an event arrives, and a failing event is counted and skipped, never fatal. ``stop``
is a SIGTERM from ``watcher_tool``; the daemon then writes ``state: stopped`` and exits.

【中文说明】
职责：watcher 的常驻宿主机进程（daemon），本身不跑任何对话循环。由 ``watcher_tool`` 以脱离方式启动
（``python tools/watchers/daemon.py <kind> --home <dir>``），主循环只做三件事：
取事件（阻塞等待，零 token）-> 交给 ``reflex.decide`` 路由（至多一次无状态小模型调用）->
反射层应答直接在频道呈现，或把需要主会话记忆的事件写一行到 ``spool``，由 gateway 唤醒主会话；
连续 HERMES_WATCHER_SYNC_EVERY 轮用户话语被本地应答后，再追加一行“仅供知晓”的同步摘要。
stderr 上的 daemon.log 只记录每个事件的来源、结果与耗时，不记事件原文。
设计边界：没有回合预算，也没有子代理停滞监控——没有事件就不调模型；单个事件处理失败只计数并跳过，
不会让 daemon 退出。``stop`` 即来自 ``watcher_tool`` 的 SIGTERM，daemon 随后写出 ``state: stopped`` 并退出。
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

# 心跳间隔（秒）/ 取事件失败后的退避（秒）/ 频道 token 所在的环境变量名（token 不走命令行参数）。
HEARTBEAT_S = 15.0
FAILURE_SLEEP_S = 1.0
_TOKEN_ENV = "TOHKA_MCP_TOKEN"
# 周期同步：连续多少轮用户对话被反射层本地应答后，给主会话推一行摘要。默认 5，
# 可用环境变量 HERMES_WATCHER_SYNC_EVERY 覆盖；设为 0（或负数）即关闭。
SYNC_EVERY_DEFAULT = 5
SYNC_EVERY_ENV = "HERMES_WATCHER_SYNC_EVERY"

# 以文件方式运行时（daemon 从仓库根目录启动）__package__ 为空，需要手动把仓库根目录加入导入路径。
if __package__ in (None, ""):  # run as a file by a daemon launched from the checkout root
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def build_adapter(kind: str, server_url: str = "") -> Any:
    """The kind's adapter with what the tool may pass on the command line (no credential:
    the channel token, when there is one, is read from the environment).

    中文：按 kind 构造适配器。命令行只传 server_url 这类非凭据参数，token 统一从环境变量读取。
    """
    from tools.watchers import load_adapter
    return load_adapter(kind)(server_url=server_url, token=os.environ.get(_TOKEN_ENV, ""))


def sync_every_from_env(environ: Any = os.environ) -> int:
    """How many locally answered turns make one sync notice (``HERMES_WATCHER_SYNC_EVERY``).

    中文：读取同步阈值。环境变量缺失或不是整数时用默认值 SYNC_EVERY_DEFAULT；
    设为 0 或负数表示关闭周期同步。
    """
    raw = str(environ.get(SYNC_EVERY_ENV) or "").strip()
    if not raw:
        return SYNC_EVERY_DEFAULT
    try:
        return int(raw)
    except ValueError:
        return SYNC_EVERY_DEFAULT


def _log(message: str) -> None:
    """One line to stderr, which ``watcher_tool`` appends to daemon.log.

    中文：向 stderr（即 daemon.log）写一行日志。调用方只传来源、结果、耗时这类元数据，
    绝不传事件文本或台词——用户说的话里可能有任何内容，日志不保留原文。
    """
    print(f"{time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime())} {message}", file=sys.stderr, flush=True)


class WatcherDaemon:
    """一个 watcher 的常驻循环：持有适配器，按事件调用路由判定并分发结果，同时维护心跳与状态文件。"""

    def __init__(self, *, kind: str, directory: Path, adapter: Any,
                 decide: Callable[[dict[str, Any], list[dict[str, Any]]], dict[str, Any]] | None = None,
                 heartbeat_s: float = HEARTBEAT_S, sleep: Callable[[float], Any] = asyncio.sleep,
                 clock: Callable[[], float] = time.time, mono: Callable[[], float] = time.monotonic,
                 sync_every: int | None = None) -> None:
        # reflex / spool 延迟导入，避免模块加载期的循环依赖；decide、sleep、clock、mono 均可注入，便于测试替换。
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
        # 同步阈值：未显式指定时读环境变量；<= 0 表示不做周期同步。
        self._sync_every = sync_every_from_env() if sync_every is None else int(sync_every)
        # 尚未同步的本地应答回合（只存用户说的话，最多留最近 sync_every 条）。
        self._sync_turns: list[str] = []
        self._stopping = asyncio.Event()
        self._recent: list[dict[str, Any]] = []
        self.counters = {"reflex": 0, "escalate": 0, "failed": 0, "ignored": 0, "sync": 0}
        self.last_event_at: float | None = None
        self.last_error: str | None = None
        self.handled: list[dict[str, Any]] = []  # what ``handle`` did, for tests and diagnostics

    def request_stop(self) -> None:
        """请求停止（SIGTERM / SIGINT 处理器调用）；主循环在下一次等待时立即察觉。"""
        self._stopping.set()

    def _recent_push(self, entry: dict[str, Any]) -> None:
        """向最近对话窗口追加一条，只保留最近 reflex.RECENT_LINES 条。"""
        self._recent.append(entry)
        del self._recent[:-self._reflex.RECENT_LINES]

    async def handle(self, event: dict[str, Any]) -> str:
        """Route one event. ``"reflex"``, ``"escalate"`` or ``"failed"``: never raises.

        中文：处理单个事件并返回结果类型，绝不抛异常。要点：
        - decide 是同步的小模型调用，所以放到工作线程里执行，避免阻塞事件循环；
        - 仅当 route == "reflex" 且 reply 是 dict 时才在频道呈现（来源为 pet 时附带宠物视角），
          否则一律写入 spool 上报主会话；
        - 来源为 error 的上报要撤下“思考中”姿势，因为频道上没有人会去应答一条错误；
        - 一条事件处理完后再做周期同步的计数（见 _count_local_turn）并写一行脱敏日志。
        """

        source = str(event.get("source") or "system")
        started = self._mono()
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
        # 只把用户/聊天来源的事件（以及被反射层应答时的十香台词）记入最近窗口，供下一次判定参考。
        if source in ("user", "chat"):
            self._recent_push({"source": source, "text": str(event.get("text") or "")[:200], "zh": outcome})
        if outcome == "reflex" and source in ("user", "chat"):
            self._recent_push({"source": "tohka", "text": reply.get("ja"), "zh": reply.get("zh")})
        self.handled.append({"source": source, "outcome": outcome})
        del self.handled[:-50]
        self._count_local_turn(source, outcome, event)
        # 脱敏日志：只有来源、结果、耗时和计数，没有事件文本。
        _log(f"event source={source} outcome={outcome} in {self._mono() - started:.2f}s "
             + " ".join(f"{name}={count}" for name, count in self.counters.items())
             + (f" error={self.last_error}" if outcome == "failed" else ""))
        return outcome

    def _count_local_turn(self, source: str, outcome: str, event: dict[str, Any]) -> None:
        """Periodic sync: count the listener's turns answered locally; every ``sync_every`` of them, send one line.

        中文：周期同步的计数。只统计“用户/聊天来源 + 反射层本地应答”的回合，pet / idle 不算。
        - 正常上报（escalate）会唤醒主会话，所以清零，下一批从零开始；
        - 攒够 sync_every 轮就把这些回合压成一行摘要写入 spool，然后清零；
        - 同步关闭（sync_every <= 0）时不计数。
        """
        if outcome == "escalate":
            self._sync_turns.clear()
            return
        if self._sync_every <= 0 or outcome != "reflex" or source not in ("user", "chat"):
            return
        self._sync_turns.append(str(event.get("text") or ""))
        del self._sync_turns[:-self._sync_every]  # the summary is always about the last N turns
        if len(self._sync_turns) >= self._sync_every:
            self._sync()

    def _sync(self) -> None:
        """把最近几轮本地应答压成一行“仅供知晓”的通知写入 spool。

        中文：写入失败（状态目录不可写等）只记下异常类型，不清零——下一次本地应答时会再试。
        """
        try:
            self._spool.append_event(self.directory, self._reflex.sync_notice(self._sync_turns))
        except OSError as exc:
            self.last_error = type(exc).__name__
            return
        self.counters["sync"] += 1
        self._sync_turns.clear()

    def _beat(self, state: str = "running") -> None:
        """写一次心跳（pid、状态、计数器、连接情况等）到 status.json；写失败只影响状态行，不影响 daemon。"""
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
        """主循环：反复“等事件或停止信号，最多等一个心跳周期”。

        取事件的任务 pending 只创建一次，并跨心跳周期一直保留：每轮用 asyncio.wait 让它和
        “停止标志”赛跑，停止立即生效；到了心跳时间仍没有事件，只写一次心跳并继续等，
        不取消 pending——以前每个心跳周期都会取消并重建这个任务，取消若恰好落在适配器
        “已经取到一帧、还没来得及返回”的间隙，这一帧就丢了。
        取事件抛异常则计数、写心跳、退避 FAILURE_SLEEP_S 后重新取；停止时才取消 pending。
        无论正常结束还是异常退出，都会关闭适配器并写出 state: stopped。
        """
        self._beat()
        pending: asyncio.Task | None = None  # the fetch in flight, kept across heartbeat intervals
        try:
            try:
                endpoint = self._reflex.endpoint_summary()
            except Exception:
                endpoint = {}
            self._spool.write_status(self.directory, started_at=self._clock(), endpoint=endpoint)
            if hasattr(self.adapter, "start"):
                self.adapter.start()
            _log(f"started kind={self.kind} pid={os.getpid()} sync_every={self._sync_every}")
            while not self._stopping.is_set():
                if pending is None:
                    pending = asyncio.ensure_future(self.adapter.next_event())
                stopping = asyncio.ensure_future(self._stopping.wait())
                try:
                    done, _ = await asyncio.wait({pending, stopping}, timeout=self._heartbeat_s,
                                                return_when=asyncio.FIRST_COMPLETED)
                    # 这一轮没有拿到事件：要么该停止了，要么只是到了心跳时间（pending 原样保留）。
                    if pending not in done:
                        if stopping in done:
                            break
                        self._beat()  # nothing arrived for a heartbeat interval: still alive
                        continue
                finally:
                    stopping.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await stopping
                fetching, pending = pending, None  # consumed below, whatever it returns
                try:
                    event = fetching.result()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.counters["failed"] += 1
                    self.last_error = type(exc).__name__
                    _log(f"next_event failed error={self.last_error}")
                    self._beat()
                    await self._sleep(FAILURE_SLEEP_S)
                    continue
                await self.handle(event)
                self._beat()
        finally:
            if pending is not None:  # only a stop ends a fetch that is still waiting
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await pending
            try:
                await self.adapter.close()
            finally:
                self._beat("stopped")
                _log("stopped")


def _parser() -> argparse.ArgumentParser:
    """命令行参数：kind 与状态目录必填，server_url 可选（不接受任何凭据）。"""
    parser = argparse.ArgumentParser(description="Run one watcher daemon (started by the watcher tool).")
    parser.add_argument("kind", help="watcher kind (tohka, ...)")
    parser.add_argument("--home", required=True, help="the watcher's state directory")
    parser.add_argument("--server-url", default="", help="the channel's server URL (never a credential)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """进程入口：构造适配器与 daemon，把 SIGTERM/SIGINT 注册为“请求停止”，然后运行事件循环。"""
    args = _parser().parse_args(argv)
    directory = Path(args.home)
    adapter = build_adapter(args.kind, args.server_url)
    daemon = WatcherDaemon(kind=args.kind, directory=directory, adapter=adapter)

    async def _run() -> None:
        """把停止信号接到 request_stop，再运行 daemon。"""
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(ValueError, RuntimeError):  # not every platform has these signals
                loop.add_signal_handler(sig, daemon.request_stop)
        await daemon.run()

    asyncio.run(_run())
    return 0


if __name__ == "__main__":
    sys.exit(main())
