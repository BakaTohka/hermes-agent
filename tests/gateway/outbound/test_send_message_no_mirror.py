"""``hermes send --no-mirror`` 的轻量回归测试。

验证 ``send_message_tool`` 收到 ``mirror: False`` 时不再调用会话 mirror，
而默认调用仍保持原有 mirror 行为。
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from gateway.config import Platform
from gateway.outbound.send import send_message_tool


def _run_async_immediately(coro):
    return asyncio.run(coro)


def _make_config():
    """构造只启用 Telegram 的最小 gateway 配置。"""
    telegram_cfg = SimpleNamespace(enabled=True, token="***", extra={})
    return SimpleNamespace(
        platforms={Platform.TELEGRAM: telegram_cfg},
        get_home_channel=lambda _platform: None,
    )


def _send(args):
    """执行一次 send_message_tool，并返回 (结果, mirror mock)。"""
    send_mock = AsyncMock(return_value={"success": True})
    with patch("gateway.config.load_gateway_config", return_value=_make_config()), \
         patch("tools.context.is_interrupted", return_value=False), \
         patch("gateway.outbound.send._authorize_relay_target", return_value=None), \
         patch("gateway.outbound.send.run_async", side_effect=_run_async_immediately), \
         patch("gateway.outbound.send._send_to_platform", new=send_mock), \
         patch("gateway.mirror.mirror_to_session", return_value=True) as mirror_mock:
        result = json.loads(send_message_tool({
            "action": "send",
            "target": "telegram:12345",
            "message": "hello",
            **args,
        }))
    return result, mirror_mock


def test_no_mirror_skips_session_mirror():
    """显式 mirror=False 时发送照常完成，但不写会话 mirror。"""
    result, mirror_mock = _send({"mirror": False})

    assert result["success"] is True
    assert "mirrored" not in result
    mirror_mock.assert_not_called()


def test_default_send_still_mirrors():
    """未传 mirror 时保持原有 mirror 行为。"""
    result, mirror_mock = _send({})

    assert result["success"] is True
    assert result["mirrored"] is True
    mirror_mock.assert_called_once()
