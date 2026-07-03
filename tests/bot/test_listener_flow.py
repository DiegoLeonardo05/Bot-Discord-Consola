import asyncio
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from bot.config import Config
from bot.cogs.moderation_listener import ModerationListener


@pytest.fixture
def config_loaded(mock_env_vars):
    cfg = Config()
    cfg.load()
    return cfg


@pytest.mark.asyncio
async def test_on_message_ignores_bots(mock_discord_message, config_loaded):
    mock_discord_message.author.bot = True
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message") as mock_analyze:
            await cog.on_message(mock_discord_message)
            mock_analyze.assert_not_called()


@pytest.mark.asyncio
async def test_on_message_ignores_dm(mock_discord_message, config_loaded):
    mock_discord_message.guild = None
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message") as mock_analyze:
            await cog.on_message(mock_discord_message)
            mock_analyze.assert_not_called()


@pytest.mark.asyncio
async def test_on_message_ignores_empty(mock_discord_message, config_loaded):
    mock_discord_message.content = ""
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message") as mock_analyze:
            await cog.on_message(mock_discord_message)
            mock_analyze.assert_not_called()


@pytest.mark.asyncio
async def test_on_message_ignores_whitespace_only(mock_discord_message, config_loaded):
    mock_discord_message.content = "   "
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message") as mock_analyze:
            await cog.on_message(mock_discord_message)
            mock_analyze.assert_not_called()


@pytest.mark.asyncio
async def test_on_message_ignores_ignored_channel(mock_discord_message, config_loaded):
    config_loaded.ignored_channel_ids = [555555555]
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message") as mock_analyze:
            await cog.on_message(mock_discord_message)
            mock_analyze.assert_not_called()


@pytest.mark.asyncio
async def test_on_message_calls_analyze_via_to_thread(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "NULO"
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message", return_value=mock_moderation_result) as mock_analyze:
            with patch("bot.cogs.moderation_listener.apply_actions") as mock_apply:
                with patch("bot.cogs.moderation_listener.publish_log") as mock_publish:
                    await cog.on_message(mock_discord_message)
                    mock_analyze.assert_called_once()


@pytest.mark.asyncio
async def test_on_message_uses_asyncio_to_thread_with_required_signature(
    mock_discord_message,
    mock_moderation_result,
    config_loaded,
):
    mock_moderation_result.nivel_riesgo = "NULO"
    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch(
            "bot.cogs.moderation_listener.asyncio.to_thread",
            new_callable=AsyncMock,
            return_value=mock_moderation_result,
        ) as mock_to_thread:
            await cog.on_message(mock_discord_message)

    mock_to_thread.assert_awaited_once()
    args = mock_to_thread.await_args.args
    assert args[0].__name__ == "analyze_message"
    assert args[1:] == (
        mock_discord_message.content,
        str(mock_discord_message.author.id),
        mock_discord_message.author.name,
        str(mock_discord_message.channel.id),
        mock_discord_message.channel.name,
    )


@pytest.mark.asyncio
async def test_on_message_handles_motor_exception(mock_discord_message, config_loaded):
    bot = MagicMock()
    bot.get_channel = MagicMock(return_value=None)
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message", side_effect=RuntimeError("motor error")):
            await cog.on_message(mock_discord_message)


@pytest.mark.asyncio
async def test_on_message_edit_ignores_same_content(mock_discord_message, config_loaded):
    before = MagicMock()
    before.content = "same content"
    after = MagicMock()
    after.content = "same content"
    after.author = mock_discord_message.author
    after.guild = mock_discord_message.guild
    after.channel = mock_discord_message.channel

    bot = MagicMock()
    cog = ModerationListener(bot)

    with patch("bot.cogs.moderation_listener.config", config_loaded):
        with patch("bot.cogs.moderation_listener.analyze_message") as mock_analyze:
            await cog.on_message_edit(before, after)
            mock_analyze.assert_not_called()
