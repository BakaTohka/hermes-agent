"""Bring back the watcher daemons a gateway restart killed (``watcher(action="start")``).

A ``watcher`` daemon (``tools/watchers``) is a detached host process, but the systemd unit's
``ExecStopPost`` (``gateway/cgroup_cleanup``) kills everything left in the cgroup when the gateway
stops, so every watcher the user had running is gone after a ``/restart``. ``watcher_tool`` records
what the user asked for in ``<hermes home>/watchers/<kind>/desired.json``; at boot this module reads it
and starts each ``running`` watcher again on the route it had (``tools.watcher_tool.restore_watchers``).

中文：gateway 重启后自动恢复上次运行中的 watcher（如 watcher-qq）与 heartbeat 调度器。daemon 虽然是脱离的宿主机进程，
但 systemd 单元停止时的 cgroup 清理会把它一并杀掉，所以每次 /restart 后 watcher 都不在了。
watcher 工具把用户的期望状态写进 ``<hermes home>/watchers/<kind>/desired.json``；本模块在 gateway
启动就绪后读出它，把期望为 running、进程却已不在的 watcher 按原路由重新拉起（逐个处理的规则、
“已存活则跳过”与单个失败隔离都在 ``tools.watcher_tool.restore_watchers``）。``watchers/heartbeat``
目录也由同一趟扫描处理，委托给 ``tools.heartbeat_tool.restore_heartbeat`` 拉起零 token 调度守护进程。
"""

from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger("gateway.run")


async def restore_watcher_daemons() -> None:
    """One boot-time pass, off the event loop: starting a watcher waits up to ``START_WAIT_S``.

    中文：启动时执行一次。拉起 daemon 可能要等几秒（START_WAIT_S），所以放到工作线程里跑，
    不占用事件循环；调用方用 ``_spawn_supervised`` 派发，因此它也不阻塞 gateway 的启动流程。
    扫描的是 gateway 自己的 hermes home，与 ``_drain_watcher_spool`` 读取上报的目录一致。
    ``restore_watchers`` 保证单个 kind 的失败不影响其它 kind，这里只把结果写成轻量日志：
    恢复成功记 INFO，失败记 WARNING（只含 kind 与错误文字，不含任何凭据）；
    running（仍存活）、adopted、skipped 都不记日志——对用户来说什么都没有改变。
    """
    from hermes_constants import get_hermes_home
    from tools.watcher_tool import restore_watchers

    try:
        results = await asyncio.to_thread(restore_watchers, get_hermes_home())
    except Exception:  # health: allow BLE001 -- boot recovery must never take the gateway down
        logger.warning("Watcher restore failed", exc_info=True)
        return
    for result in results:
        outcome, kind = result.get("outcome"), result.get("kind")
        if outcome == "restored":
            logger.info("Restored watcher %s (pid %s) after restart", kind, result.get("pid"))
        elif outcome == "failed":
            logger.warning("Could not restore watcher %s after restart: %s", kind, result.get("error"))
