import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


@pytest.fixture
def mock_env_vars(monkeypatch):
    """Configura variables de entorno mínimas para tests del bot."""
    monkeypatch.setenv("DISCORD_TOKEN", "test_token_12345")
    monkeypatch.setenv("MOD_LOG_CHANNEL_ID", "123456789")
    monkeypatch.setenv("MOD_ROLE_IDS", "111111111,222222222")
    monkeypatch.setenv("DRY_RUN", "true")
    monkeypatch.setenv("DELETE_ON_SEVERITY", "MEDIO")
    monkeypatch.setenv("WARN_DM_ON_SEVERITY", "ADVERTENCIA")
    monkeypatch.setenv("TIMEOUT_ON_SEVERITY", "CRÍTICO")
    monkeypatch.setenv("TIMEOUT_DURATION_SECONDS", "600")
    monkeypatch.setenv("MAX_MESSAGE_LENGTH", "2000")
    monkeypatch.setenv("COMMAND_PREFIX", "!")


@pytest.fixture
def fresh_config(monkeypatch):
    """Crea una instancia fresca de Config para cada test."""
    from bot.config import Config
    cfg = Config()
    return cfg


@pytest.fixture
def mock_discord_member():
    """Crea un mock de discord.Member."""
    member = MagicMock()
    member.id = 123456789
    member.name = "test_user"
    member.bot = False
    member.roles = []
    member.send = AsyncMock()
    member.timeout = AsyncMock()
    member.guild = MagicMock()
    member.guild.me = MagicMock()
    member.guild.me.guild_permissions = MagicMock()
    member.guild.me.guild_permissions.moderate_members = True
    return member


@pytest.fixture
def mock_discord_message(mock_discord_member):
    """Crea un mock de discord.Message."""
    message = MagicMock()
    message.id = 987654321
    message.content = "test message content"
    message.author = mock_discord_member
    message.channel = MagicMock()
    message.channel.id = 555555555
    message.channel.name = "test-channel"
    message.channel.permissions_for = MagicMock(return_value=MagicMock(manage_messages=True))
    message.guild = MagicMock()
    message.guild.id = 111111111
    message.delete = AsyncMock()
    message.jump_url = "https://discord.com/channels/111/555/987"
    return message


@pytest.fixture
def mock_moderation_result():
    """Crea un ModerationResult de ejemplo."""
    from core.models import ModerationResult
    return ModerationResult(
        timestamp="2026-01-01 00:00:00",
        user_id="123456789",
        username="test_user",
        channel_id="555555555",
        channel_name="test-channel",
        text_original="eres un pendejo idiota",
        text_normalized="eres un pendejo idiota",
        scores={"toxic": 0.85, "severe_toxic": 0.70, "obscene": 0.30, "threat": 0.10, "insult": 0.80, "identity_hate": 0.05},
        categorias=["toxic", "severe_toxic", "insult"],
        nivel_riesgo="ALTO",
        accion="Mensaje eliminado",
        ofuscacion=False,
        spanglish=False,
        doble_sentido=[],
        humor_negro=(False, ""),
        nuevas_palabras_aprendidas=[],
        advertencia_dm="",
        advertencias_acum=1,
    )
