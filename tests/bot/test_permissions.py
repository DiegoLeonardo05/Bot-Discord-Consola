import pytest
from unittest.mock import MagicMock, patch

import discord

from bot.config import Config
from bot.permissions import (
    bot_can_delete,
    bot_can_timeout,
    is_moderator,
    is_ignored_author,
)


@pytest.fixture
def config_with_roles(mock_env_vars):
    cfg = Config()
    cfg.load()
    return cfg


def test_is_moderator_with_matching_role(config_with_roles, mock_discord_member):
    config_with_roles.mod_role_ids = [111111111]
    role1 = MagicMock()
    role1.id = 111111111
    mock_discord_member.roles = [role1]

    with patch("bot.permissions.config", config_with_roles):
        assert is_moderator(mock_discord_member) is True


def test_is_moderator_without_matching_role(config_with_roles, mock_discord_member):
    config_with_roles.mod_role_ids = [111111111]
    role1 = MagicMock()
    role1.id = 999999999
    mock_discord_member.roles = [role1]

    with patch("bot.permissions.config", config_with_roles):
        assert is_moderator(mock_discord_member) is False


def test_is_moderator_no_roles(config_with_roles, mock_discord_member):
    config_with_roles.mod_role_ids = []
    mock_discord_member.roles = []

    with patch("bot.permissions.config", config_with_roles):
        assert is_moderator(mock_discord_member) is False


def test_is_ignored_author_bot(config_with_roles, mock_discord_member):
    mock_discord_member.bot = True

    with patch("bot.permissions.config", config_with_roles):
        assert is_ignored_author(mock_discord_member) is True


def test_is_ignored_author_human(config_with_roles, mock_discord_member):
    mock_discord_member.bot = False
    mock_discord_member.roles = []

    with patch("bot.permissions.config", config_with_roles):
        assert is_ignored_author(mock_discord_member) is False


def test_is_ignored_author_ignored_role(config_with_roles, mock_discord_member):
    config_with_roles.ignored_role_ids = [888888888]
    role1 = MagicMock()
    role1.id = 888888888
    mock_discord_member.roles = [role1]
    mock_discord_member.bot = False

    with patch("bot.permissions.config", config_with_roles):
        assert is_ignored_author(mock_discord_member) is True


def test_bot_can_delete_with_permission(mock_discord_message):
    perms = MagicMock()
    perms.manage_messages = True
    mock_discord_message.channel.permissions_for = MagicMock(return_value=perms)
    mock_discord_message.channel.guild = MagicMock()
    mock_discord_message.channel.guild.me = MagicMock()

    assert bot_can_delete(mock_discord_message.channel) is True


def test_bot_can_delete_without_permission(mock_discord_message):
    perms = MagicMock()
    perms.manage_messages = False
    mock_discord_message.channel.permissions_for = MagicMock(return_value=perms)
    mock_discord_message.channel.guild = MagicMock()
    mock_discord_message.channel.guild.me = MagicMock()

    assert bot_can_delete(mock_discord_message.channel) is False


def test_bot_can_timeout_with_permission(mock_discord_member):
    mock_discord_member.guild.me.guild_permissions.moderate_members = True
    assert bot_can_timeout(mock_discord_member) is True


def test_bot_can_timeout_without_permission(mock_discord_member):
    mock_discord_member.guild.me.guild_permissions.moderate_members = False
    assert bot_can_timeout(mock_discord_member) is False
