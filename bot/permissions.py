import discord

from .config import config


def bot_can_delete(channel) -> bool:
    try:
        perms = channel.permissions_for(channel.guild.me)
        return perms.manage_messages
    except Exception:
        return False


def bot_can_timeout(member: discord.Member) -> bool:
    try:
        perms = member.guild.me.guild_permissions
        return perms.moderate_members
    except Exception:
        return False


def is_moderator(member: discord.Member) -> bool:
    try:
        if not config.mod_role_ids:
            return False
        member_role_ids = {role.id for role in member.roles}
        return bool(member_role_ids & set(config.mod_role_ids))
    except Exception:
        return False


def is_ignored_author(member: discord.Member) -> bool:
    try:
        if member.bot:
            return True
        if config.ignored_role_ids:
            member_role_ids = {role.id for role in member.roles}
            if member_role_ids & set(config.ignored_role_ids):
                return True
        return False
    except Exception:
        return True
