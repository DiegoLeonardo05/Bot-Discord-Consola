from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.cogs.moderation_commands import ModerationCommands


def make_interaction():
    interaction = MagicMock()
    interaction.user = MagicMock()
    interaction.user.id = 123
    interaction.user.name = "tester"
    interaction.guild_id = 999
    interaction.response = MagicMock()
    interaction.response.send_message = AsyncMock()
    return interaction


@pytest.mark.asyncio
async def test_historial_rejects_non_mod_ephemeral():
    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()
    target = MagicMock()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=False):
        await cog.historial.callback(cog, interaction, target)

    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True
    assert "No autorizado" in interaction.response.send_message.await_args.args[0]


@pytest.mark.asyncio
async def test_desbanear_rejects_non_mod_ephemeral():
    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()
    target = MagicMock()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=False):
        await cog.desbanear.callback(cog, interaction, target)

    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True


@pytest.mark.asyncio
async def test_dryrun_rejects_non_mod_ephemeral():
    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=False):
        await cog.dryrun.callback(cog, interaction, True)

    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True


@pytest.mark.asyncio
async def test_umbral_rejects_non_mod_ephemeral():
    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=False):
        await cog.umbral.callback(cog, interaction, "DELETE_ON_SEVERITY", "MEDIO")

    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True


@pytest.mark.asyncio
async def test_umbral_rejects_invalid_severity_ephemeral(mock_env_vars):
    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=True):
        await cog.umbral.callback(cog, interaction, "DELETE_ON_SEVERITY", "INVALIDO")

    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True
    assert "Severidad inválida" in interaction.response.send_message.await_args.args[0]


@pytest.mark.asyncio
async def test_umbral_rejects_non_positive_timeout_ephemeral(mock_env_vars):
    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=True):
        await cog.umbral.callback(cog, interaction, "TIMEOUT_DURATION_SECONDS", "0")

    interaction.response.send_message.assert_awaited_once()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True
    assert "mayor que 0" in interaction.response.send_message.await_args.args[0]
