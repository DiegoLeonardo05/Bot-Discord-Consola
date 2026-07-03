import asyncio
import logging
import traceback

import discord
from discord.ext import commands

from core.analyzer import analyze_message
from ..config import config
from ..permissions import is_ignored_author
from ..actions import apply as apply_actions
from ..logs import publish as publish_log
from ..sanitization import redact_text

logger = logging.getLogger(__name__)


class ModerationListener(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot

    async def _process_message(
        self,
        message: discord.Message,
        event: str = "message",
    ) -> None:
        if message.author.bot:
            return
        if message.guild is None:
            return
        if is_ignored_author(message.author):
            return
        if message.channel.id in config.ignored_channel_ids:
            return
        if not message.content or len(message.content.strip()) == 0:
            return

        texto = message.content[: config.max_message_length]

        try:
            result = await asyncio.to_thread(
                analyze_message,
                texto,
                str(message.author.id),
                message.author.name,
                str(message.channel.id),
                message.channel.name,
            )
        except Exception as exc:
            logger.exception(
                "bot.cogs.moderation_listener: fallo analizando mensaje "
                "event=%s author_id=%s channel_id=%s: %s",
                event,
                getattr(message.author, "id", "unknown"),
                getattr(message.channel, "id", "unknown"),
                exc,
            )
            try:
                if config.mod_log_channel_id:
                    channel = self.bot.get_channel(config.mod_log_channel_id)
                    if channel and isinstance(channel, discord.TextChannel):
                        tb = redact_text(traceback.format_exc())[:500]
                        author_name = redact_text(message.author.name)
                        await channel.send(
                            f"⚠️ Error analizando mensaje de {author_name}:\n```\n{tb}\n```"
                        )
            except Exception as log_exc:
                logger.warning(
                    "bot.cogs.moderation_listener: fallo publicando error de analisis "
                    "event=%s channel_id=%s: %s",
                    event,
                    config.mod_log_channel_id,
                    log_exc,
                    exc_info=True,
                )
            return

        if result.nivel_riesgo == "NULO":
            return

        action_result = await apply_actions(result, message)
        await publish_log(self.bot, result, message, action_result, event)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        await self._process_message(message, event="message")

    @commands.Cog.listener()
    async def on_message_edit(
        self,
        before: discord.Message,
        after: discord.Message,
    ) -> None:
        if before.content == after.content:
            return
        await self._process_message(after, event="edit")


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ModerationListener(bot))
