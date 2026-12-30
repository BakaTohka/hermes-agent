"""定向单测：Telegram 短闲聊按双换行拆多气泡 + human_delay 自然停顿。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.telegram_paragraphs import split_casual_paragraphs


# ---------------------------------------------------------------------------
# split_casual_paragraphs：纯函数规则
# ---------------------------------------------------------------------------

def test_splits_casual_paragraphs_on_blank_lines():
    text = "今天好累啊\n\n不过看到你就开心了\n\n晚饭吃什么呢"
    assert split_casual_paragraphs(text) == ["今天好累啊", "不过看到你就开心了", "晚饭吃什么呢"]


def test_single_paragraph_or_blank_text_returns_none():
    assert split_casual_paragraphs("只有一段话") is None
    assert split_casual_paragraphs("") is None
    assert split_casual_paragraphs("   \n\n   ") is None


@pytest.mark.parametrize(
    "text",
    [
        "看这个\n\n```\nprint(1)\n```",
        "说明\n\n# 标题\n\n正文",
        "要点\n\n- 第一条\n- 第二条",
        "要点\n\n* 第一条",
        "步骤\n\n1. 第一步\n2. 第二步",
        "引用\n\n> 某句话",
        "结果\n\n| a | b |\n|---|---|\n| 1 | 2 |",
        "详情\n\n<details><summary>展开</summary>内容</details>",
    ],
)
def test_structured_content_is_not_split(text):
    assert split_casual_paragraphs(text) is None


def test_too_long_text_is_not_split():
    text = ("啊" * 700) + "\n\n" + ("哦" * 700)
    assert len(text) > 1200
    assert split_casual_paragraphs(text) is None


def test_too_many_paragraphs_is_not_split():
    text = "\n\n".join(f"第{i}段" for i in range(5))
    assert split_casual_paragraphs(text) is None


def test_four_paragraphs_are_allowed():
    text = "\n\n".join(f"第{i}段" for i in range(4))
    assert split_casual_paragraphs(text) == [f"第{i}段" for i in range(4)]


# ---------------------------------------------------------------------------
# _send_text_locked：逐段发送 + 段间 sleep
# ---------------------------------------------------------------------------

def _make_adapter(extra=None, delay_range=(1000, 1000)):
    """构造真实 TelegramAdapter（telegram 包由 tests/gateway/conftest.py mock）。"""
    config = PlatformConfig(
        enabled=True,
        token="fake-token",
        typing_indicator=False,
        extra=dict(extra or {}),
    )
    adapter = TelegramAdapter(config)
    adapter._human_delay_range_ms = delay_range
    message_ids = iter(range(100, 200))
    bot = MagicMock()
    bot.send_message = AsyncMock(side_effect=lambda **kwargs: SimpleNamespace(message_id=next(message_ids)))
    bot.send_chat_action = AsyncMock()
    adapter._bot = bot
    adapter._record_sent_text = AsyncMock()
    return adapter, bot


@pytest.mark.asyncio
async def test_send_text_locked_splits_paragraphs_and_sleeps_between_them():
    adapter, bot = _make_adapter()
    with patch("plugins.platforms.telegram.adapter.asyncio.sleep", new=AsyncMock()) as sleep:
        result = await adapter._send_text_locked("12345", "第一段\n\n第二段\n\n第三段", None, None)

    assert result.success
    assert result.raw_response["message_ids"] == ["100", "101", "102"]
    assert [call.kwargs["text"] for call in bot.send_message.await_args_list] == ["第一段", "第二段", "第三段"]
    # 3 段之间只停顿 2 次，每次取 human_delay 随机值（1000ms → 1.0s）。
    assert [call.args[0] for call in sleep.await_args_list] == [1.0, 1.0]


@pytest.mark.asyncio
async def test_send_text_locked_skips_split_when_extra_disables_it():
    adapter, bot = _make_adapter(extra={"split_paragraphs": False})
    with patch("plugins.platforms.telegram.adapter.asyncio.sleep", new=AsyncMock()) as sleep:
        result = await adapter._send_text_locked("12345", "第一段\n\n第二段", None, None)

    assert result.success
    assert bot.send_message.await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_text_locked_skips_split_when_human_delay_off():
    adapter, bot = _make_adapter(delay_range=None)
    with patch("plugins.platforms.telegram.adapter.asyncio.sleep", new=AsyncMock()) as sleep:
        result = await adapter._send_text_locked("12345", "第一段\n\n第二段", None, None)

    assert result.success
    assert bot.send_message.await_count == 1
    sleep.assert_not_awaited()
