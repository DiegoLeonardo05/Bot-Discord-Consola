import pytest
import json
from unittest.mock import MagicMock

import discord

from bot.config import Config
from bot.actions import ActionResult
from bot.logs import build_embed, publish, COLOR_MAP


@pytest.fixture
def config_loaded(mock_env_vars):
    cfg = Config()
    cfg.load()
    import bot.config as config_module
    config_module.config = cfg
    return cfg


def test_embed_has_required_fields(mock_discord_message, mock_moderation_result, config_loaded):
    action = ActionResult(
        deleted=True,
        dm_sent=True,
        timeout_applied=True,
        dry_run=False,
    )

    embed = build_embed(mock_moderation_result, mock_discord_message, action)

    assert embed.title is not None
    assert "ALTO" in embed.title
    assert len(embed.fields) > 0


def test_embed_dry_run_prefix(mock_discord_message, mock_moderation_result, config_loaded):
    action = ActionResult(dry_run=True)

    embed = build_embed(mock_moderation_result, mock_discord_message, action)

    assert "[DRY-RUN]" in embed.title


def test_embed_color_nulo(config_loaded):
    assert COLOR_MAP["NULO"] == discord.Color.light_grey()


def test_embed_color_advertencia(config_loaded):
    assert COLOR_MAP["ADVERTENCIA"] == discord.Color.gold()


def test_embed_color_medio(config_loaded):
    assert COLOR_MAP["MEDIO"] == discord.Color.orange()


def test_embed_color_alto(config_loaded):
    assert COLOR_MAP["ALTO"] == discord.Color.red()


def test_embed_color_critico(config_loaded):
    assert COLOR_MAP["CRÍTICO"] == discord.Color.dark_red()


def test_embed_truncates_message(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.text_original = "x" * 500
    action = ActionResult()

    embed = build_embed(mock_moderation_result, mock_discord_message, action)

    message_field = None
    for field in embed.fields:
        if field.name == "Mensaje":
            message_field = field.value
            break
    assert message_field is not None
    assert len(message_field) < 500


def test_embed_includes_categories(mock_discord_message, mock_moderation_result, config_loaded):
    action = ActionResult()

    embed = build_embed(mock_moderation_result, mock_discord_message, action)

    cat_field = None
    for field in embed.fields:
        if field.name == "Categorías":
            cat_field = field.value
            break
    assert cat_field is not None
    assert "toxic" in cat_field


def test_embed_includes_flags(mock_discord_message, mock_moderation_result, config_loaded):
    mock_moderation_result.ofuscacion = True
    mock_moderation_result.spanglish = True
    action = ActionResult()

    embed = build_embed(mock_moderation_result, mock_discord_message, action)

    flags_field = None
    for field in embed.fields:
        if field.name == "Flags":
            flags_field = field.value
            break
    assert flags_field is not None
    assert "ofuscación" in flags_field
    assert "spanglish" in flags_field


def test_embed_edit_event_footer(mock_discord_message, mock_moderation_result, config_loaded):
    action = ActionResult()

    embed = build_embed(mock_moderation_result, mock_discord_message, action, event="edit")

    assert embed.footer is not None
    assert "edición" in embed.footer.text


def test_embed_redacts_discord_token(mock_discord_message, mock_moderation_result, config_loaded, monkeypatch):
    secret = "super_secret_discord_token"
    monkeypatch.setenv("DISCORD_TOKEN", secret)
    mock_moderation_result.text_original = f"mensaje con {secret}"
    action = ActionResult(errors=[f"error {secret}"])

    embed = build_embed(mock_moderation_result, mock_discord_message, action)

    embed_text = "\n".join(str(field.value) for field in embed.fields)
    assert secret not in embed_text
    assert "[REDACTED]" in embed_text


@pytest.mark.asyncio
async def test_publish_jsonl_is_valid_and_redacted(
    mock_discord_message,
    mock_moderation_result,
    config_loaded,
    monkeypatch,
    tmp_path,
):
    secret = "super_secret_discord_token"
    monkeypatch.setenv("DISCORD_TOKEN", secret)
    mock_moderation_result.text_original = f"mensaje con {secret}"
    action = ActionResult(dry_run=True, deleted=True, errors=[f"error {secret}"])
    path = tmp_path / "bot_actions.jsonl"

    monkeypatch.setattr("bot.logs.BOT_ACTIONS_PATH", path)
    bot = MagicMock()
    bot.get_channel.return_value = None

    await publish(bot, mock_moderation_result, mock_discord_message, action)

    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert secret not in json.dumps(record, ensure_ascii=False)
    assert record["actions"]["dry_run"] is True
