import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.cogs.moderation_commands import ModerationCommands
import bot.cogs.moderation_commands as mc


def make_interaction():
    interaction = MagicMock()
    interaction.user = MagicMock()
    interaction.user.id = 42
    interaction.user.name = "mod_tester"
    interaction.guild_id = 999
    interaction.response = MagicMock()
    interaction.response.send_message = AsyncMock()
    return interaction


@pytest.mark.asyncio
async def test_dryrun_writes_config_change_event(tmp_path, monkeypatch):
    log_path = tmp_path / "bot_actions.jsonl"
    monkeypatch.setattr(mc, "BOT_ACTIONS_PATH", log_path)

    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=True):
        await cog.dryrun.callback(cog, interaction, False)

    assert log_path.exists()
    lines = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    matches = [r for r in lines if r.get("event") == "config_change"]
    assert len(matches) == 1
    rec = matches[0]
    assert rec["command"] == "/dryrun"
    assert rec["field"] == "dry_run"
    assert rec["new"] is False
    assert rec["source"] == "slash_command"
    assert rec["actor_id"] == "42"
    assert rec["actor_name"] == "mod_tester"
    assert "timestamp_iso" in rec


@pytest.mark.asyncio
async def test_umbral_writes_config_change_event(tmp_path, monkeypatch, mock_env_vars):
    log_path = tmp_path / "bot_actions.jsonl"
    monkeypatch.setattr(mc, "BOT_ACTIONS_PATH", log_path)

    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=True):
        await cog.umbral.callback(cog, interaction, "DELETE_ON_SEVERITY", "ALTO")

    lines = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    matches = [r for r in lines if r.get("event") == "config_change"]
    assert len(matches) == 1
    rec = matches[0]
    assert rec["command"] == "/umbral"
    assert rec["field"] == "delete_on_severity"
    assert rec["new"] == "ALTO"
    assert rec["source"] == "slash_command"


@pytest.mark.asyncio
async def test_umbral_invalid_does_not_log(tmp_path, monkeypatch, mock_env_vars):
    log_path = tmp_path / "bot_actions.jsonl"
    monkeypatch.setattr(mc, "BOT_ACTIONS_PATH", log_path)

    cog = ModerationCommands(MagicMock())
    interaction = make_interaction()

    with patch("bot.cogs.moderation_commands._require_mod", return_value=True):
        await cog.umbral.callback(cog, interaction, "DELETE_ON_SEVERITY", "INVALIDO")

    if log_path.exists():
        lines = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
        assert not any(r.get("event") == "config_change" for r in lines)
