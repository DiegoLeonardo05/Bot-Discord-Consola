import discord
from discord.ext import commands

from .config import config


def create_client() -> commands.Bot:
    intents = discord.Intents.default()
    intents.message_content = True
    intents.members = True
    intents.messages = True
    intents.guilds = True

    bot = commands.Bot(
        command_prefix=config.command_prefix,
        intents=intents,
        help_command=None,
    )
    return bot
