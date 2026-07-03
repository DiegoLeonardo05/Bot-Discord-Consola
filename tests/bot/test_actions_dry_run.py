import pytest
from unittest.mock import MagicMock, AsyncMock

from bot.config import Config
from bot.actions import apply, ActionResult


@pytest.fixture
def config_dry_run(mock_env_vars):
    cfg = Config()
    cfg.load()
    cfg.dry_run = True
    import bot.config as config_module
    config_module.config = cfg
    return cfg


@pytest.mark.asyncio
async def test_dry_run_no_delete(mock_discord_message, mock_moderation_result, config_dry_run):
    mock_moderation_result.nivel_riesgo = "CRÍTICO"

    result = await apply(mock_moderation_result, mock_discord_message)

    mock_discord_message.delete.assert_not_called()
    assert result.dry_run is True
    assert result.delete_planned is True
    assert result.delete_executed is False
    assert result.deleted is False


@pytest.mark.asyncio
async def test_dry_run_no_dm(mock_discord_message, mock_moderation_result, config_dry_run):
    mock_moderation_result.nivel_riesgo = "ADVERTENCIA"

    result = await apply(mock_moderation_result, mock_discord_message)

    mock_discord_message.author.send.assert_not_called()
    assert result.dm_planned is True
    assert result.dm_executed is False
    assert result.dm_sent is False


@pytest.mark.asyncio
async def test_dry_run_no_timeout(mock_discord_message, mock_moderation_result, config_dry_run):
    mock_moderation_result.nivel_riesgo = "CRÍTICO"

    result = await apply(mock_moderation_result, mock_discord_message)

    mock_discord_message.author.timeout.assert_not_called()
    assert result.timeout_planned is True
    assert result.timeout_executed is False
    assert result.timeout_applied is False


@pytest.mark.asyncio
async def test_dry_run_generates_log(mock_discord_message, mock_moderation_result, config_dry_run):
    mock_moderation_result.nivel_riesgo = "ALTO"

    result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dry_run is True
    action_dict = result.to_dict()
    assert action_dict["dry_run"] is True
    # Legacy aliases reflect REAL execution → all False under dry_run
    assert action_dict["deleted"] is False
    assert action_dict["dm_sent"] is False
    assert action_dict["timeout_applied"] is False
    # New planned/executed semantics
    assert action_dict["delete_planned"] is True
    assert action_dict["delete_executed"] is False


@pytest.mark.asyncio
async def test_dry_run_critico_simulates_timeout(mock_discord_message, mock_moderation_result, config_dry_run):
    mock_moderation_result.nivel_riesgo = "CRÍTICO"

    result = await apply(mock_moderation_result, mock_discord_message)

    mock_discord_message.delete.assert_not_called()
    mock_discord_message.author.send.assert_not_called()
    mock_discord_message.author.timeout.assert_not_called()
    # Nothing was actually executed
    assert result.deleted is False
    assert result.timeout_applied is False
    # But both actions were planned
    assert result.delete_planned is True
    assert result.timeout_planned is True
    assert result.delete_executed is False
    assert result.timeout_executed is False


@pytest.mark.asyncio
async def test_real_run_delete_sets_executed_and_legacy(
    mock_discord_message, mock_moderation_result, mock_env_vars
):
    from unittest.mock import patch
    cfg = Config()
    cfg.load()
    cfg.dry_run = False
    mock_moderation_result.nivel_riesgo = "ALTO"

    with patch("bot.actions.config", cfg):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.dry_run is False
    assert result.delete_planned is True
    assert result.delete_executed is True
    assert result.deleted is True
    mock_discord_message.delete.assert_called_once()


@pytest.mark.asyncio
async def test_real_run_delete_failure_executed_false(
    mock_discord_message, mock_moderation_result, mock_env_vars
):
    import discord
    from unittest.mock import patch, MagicMock
    cfg = Config()
    cfg.load()
    cfg.dry_run = False
    mock_moderation_result.nivel_riesgo = "ALTO"
    mock_discord_message.delete.side_effect = discord.Forbidden(MagicMock(), "forbidden")

    with patch("bot.actions.config", cfg):
        result = await apply(mock_moderation_result, mock_discord_message)

    assert result.delete_planned is True
    assert result.delete_executed is False
    assert result.deleted is False
    assert result.errors


@pytest.mark.asyncio
async def test_dry_run_jsonl_does_not_assert_real_execution(
    mock_discord_message, mock_moderation_result, config_dry_run, monkeypatch, tmp_path
):
    import json
    from unittest.mock import MagicMock
    from bot.logs import publish

    mock_moderation_result.nivel_riesgo = "CRÍTICO"
    result = await apply(mock_moderation_result, mock_discord_message)

    path = tmp_path / "bot_actions.jsonl"
    monkeypatch.setattr("bot.logs.BOT_ACTIONS_PATH", path)
    bot = MagicMock()
    bot.get_channel.return_value = None

    await publish(bot, mock_moderation_result, mock_discord_message, result)
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])

    actions = record["actions"]
    assert actions["dry_run"] is True
    assert actions["deleted"] is False
    assert actions["timeout_applied"] is False
    assert actions["delete_executed"] is False
    assert actions["timeout_executed"] is False
    assert actions["delete_planned"] is True
    assert actions["timeout_planned"] is True


def test_embed_dry_run_uses_simulation_wording(
    mock_discord_message, mock_moderation_result, mock_env_vars
):
    from bot.logs import build_embed
    action = ActionResult(
        dry_run=True,
        delete_planned=True,
        timeout_planned=True,
        dm_planned=True,
    )
    embed = build_embed(mock_moderation_result, mock_discord_message, action)
    actions_field = next(f.value for f in embed.fields if f.name == "Acciones")
    assert "simulada" in actions_field or "simulado" in actions_field
    assert "mensaje eliminado" not in actions_field
