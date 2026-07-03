import sys
import logging

import discord

from .config import config, ConfigError
from .client import create_client


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("bot.main")


async def _setup_cogs(bot) -> None:
    from .cogs import moderation_listener, moderation_commands

    await moderation_listener.setup(bot)
    await moderation_commands.setup(bot)


async def _sync_commands(bot) -> None:
    if config.discord_guild_id:
        guild = discord.Object(id=config.discord_guild_id)
        bot.tree.copy_global_to(guild=guild)
        await bot.tree.sync(guild=guild)
    else:
        await bot.tree.sync()


def main() -> None:
    try:
        config.load()
    except ConfigError as e:
        logger.error(f"Error de configuración: {e}")
        sys.exit(1)

    bot = create_client()

    @bot.event
    async def on_ready():
        await _setup_cogs(bot)
        await _sync_commands(bot)
        user = bot.user
        name = user.name if user else "unknown"
        discrim = user.discriminator if user else "0000"
        print(f"bot online as {name}#{discrim} (dry_run={config.dry_run})")

    bot.run(config.discord_token, log_handler=None)


if __name__ == "__main__":
    main()
