import pytest
from unittest.mock import MagicMock, AsyncMock, patch

import discord

from bot.config import Config
from bot.actions import apply, should_delete, should_dm, should_timeout, ActionResult


@pytest.fixture
def config_loaded(mock_env_vars):
    cfg = Config()
    cfg.load()
    return cfg


@pytest.mark.asyncio
async def test_nulo_no_actions(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "NULO"
    config_loaded.dry_run = False

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.deleted is False
    assert result.dm_sent is False
    assert result.timeout_applied is False
    mock_discord_message.delete.assert_not_called()
    mock_discord_message.author.send.assert_not_called()
    mock_discord_message.author.timeout.assert_not_called()


@pytest.mark.asyncio
async def test_advertencia_sends_dm_only(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "ADVERTENCIA"
    config_loaded.dry_run = False

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dm_sent is True
    assert result.deleted is False
    assert result.timeout_applied is False


@pytest.mark.asyncio
async def test_bajo_only_logs(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "BAJO"
    config_loaded.dry_run = False

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dm_sent is False
    assert result.deleted is False
    assert result.timeout_applied is False
    mock_discord_message.delete.assert_not_called()
    mock_discord_message.author.send.assert_not_called()
    mock_discord_message.author.timeout.assert_not_called()


@pytest.mark.asyncio
async def test_medio_deletes_no_dm_no_timeout(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "MEDIO"
    config_loaded.dry_run = False

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dm_sent is False
    assert result.deleted is True
    assert result.timeout_applied is False
    mock_discord_message.delete.assert_called_once()
    mock_discord_message.author.send.assert_not_called()
    mock_discord_message.author.timeout.assert_not_called()


@pytest.mark.asyncio
async def test_alto_deletes_no_timeout(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "ALTO"
    config_loaded.dry_run = False

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dm_sent is False
    assert result.deleted is True
    assert result.timeout_applied is False
    mock_discord_message.delete.assert_called_once()
    mock_discord_message.author.send.assert_not_called()
    mock_discord_message.author.timeout.assert_not_called()


@pytest.mark.asyncio
async def test_critico_deletes_and_timeouts_longer(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "CRÍTICO"
    config_loaded.dry_run = False
    config_loaded.timeout_duration_seconds = 600

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.deleted is True
    assert result.timeout_applied is True
    assert result.dm_sent is False
    mock_discord_message.author.send.assert_not_called()
    call_args = mock_discord_message.author.timeout.call_args
    assert call_args is not None


def test_should_delete_respects_config(config_loaded):
    config_loaded.delete_on_severity = "MEDIO"
    with patch("bot.actions.config", config_loaded):
        assert should_delete("NULO") is False
        assert should_delete("ADVERTENCIA") is False
        assert should_delete("BAJO") is False
        assert should_delete("MEDIO") is True
        assert should_delete("ALTO") is True
        assert should_delete("CRÍTICO") is True


def test_should_dm_respects_config(config_loaded):
    config_loaded.warn_dm_on_severity = "ADVERTENCIA"
    with patch("bot.actions.config", config_loaded):
        assert should_dm("NULO") is False
        assert should_dm("ADVERTENCIA") is True
        assert should_dm("BAJO") is False
        assert should_dm("MEDIO") is False
        assert should_dm("ALTO") is False
        assert should_dm("CRÍTICO") is False


def test_should_timeout_respects_config(config_loaded):
    config_loaded.timeout_on_severity = "CRÍTICO"
    with patch("bot.actions.config", config_loaded):
        assert should_timeout("NULO") is False
        assert should_timeout("MEDIO") is False
        assert should_timeout("ALTO") is False
        assert should_timeout("CRÍTICO") is True


def test_should_timeout_por_advertencias_acumuladas(config_loaded):
    config_loaded.timeout_on_severity = "CRÍTICO"
    with patch("bot.actions.config", config_loaded):
        assert should_timeout("ADVERTENCIA", advertencias_acum=2) is False
        assert should_timeout("ADVERTENCIA", advertencias_acum=3) is True
        assert should_timeout("BAJO", advertencias_acum=5) is True


@pytest.mark.asyncio
async def test_max_advertencias_aplica_timeout_real(
    mock_discord_message,
    mock_moderation_result,
    config_loaded,
):
    mock_moderation_result.nivel_riesgo = "ADVERTENCIA"
    mock_moderation_result.advertencias_acum = 3
    config_loaded.dry_run = False

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dm_sent is True
    assert result.deleted is False
    assert result.timeout_applied is True
    mock_discord_message.author.timeout.assert_called_once()


@pytest.mark.asyncio
async def test_delete_forbidden_degrades_without_crash(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.nivel_riesgo = "MEDIO"
    config_loaded.dry_run = False
    mock_discord_message.delete.side_effect = discord.Forbidden(MagicMock(), "forbidden")

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.deleted is False
    assert result.degraded is True
    assert result.errors


@pytest.mark.asyncio
async def test_timeout_http_exception_degrades_without_crash(
    mock_discord_message,
    mock_moderation_result,
    config_loaded,
):
    mock_moderation_result.nivel_riesgo = "CRÍTICO"
    config_loaded.dry_run = False
    mock_discord_message.author.timeout.side_effect = discord.HTTPException(
        MagicMock(),
        "http failure",
    )

    with patch("bot.actions.config", config_loaded):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.timeout_applied is False
    assert result.degraded is True
    assert result.errors
