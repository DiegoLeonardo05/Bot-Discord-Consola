import datetime
import json
from pathlib import Path
from typing import Optional

import discord

from core.models import ModerationResult
from core.risk import nivel_a_display
from .actions import ActionResult
from .config import config
from .sanitization import redact_text
from storage.paths import BASE_DIR
from storage.json_store import append_jsonl


LOGS_DIR = BASE_DIR / "logs"
BOT_ACTIONS_PATH = LOGS_DIR / "bot_actions.jsonl"


COLOR_MAP = {
    "NULO": discord.Color.light_grey(),
    "ADVERTENCIA": discord.Color.gold(),
    "BAJO": discord.Color.gold(),
    "MEDIO": discord.Color.orange(),
    "ALTO": discord.Color.red(),
    "CRÍTICO": discord.Color.dark_red(),
}


def build_embed(
    result: ModerationResult,
    message: discord.Message,
    action: ActionResult,
    event: str = "message",
) -> discord.Embed:
    color = COLOR_MAP.get(result.nivel_riesgo, discord.Color.greyple())
    if action.dry_run:
        color = discord.Color.light_grey()

    prefix = "[DRY-RUN] " if action.dry_run else ""
    nivel_display = nivel_a_display(result.nivel_riesgo)
    title = f"{prefix}Incidente {nivel_display}"

    embed = discord.Embed(
        title=title,
        color=color,
        timestamp=datetime.datetime.now(datetime.timezone.utc),
    )

    embed.add_field(name="Autor", value=result.username, inline=True)
    channel_ref = f"#{result.channel_name}"
    if not action.delete_executed:
        try:
            channel_ref = message.jump_url
        except Exception:
            pass
    embed.add_field(name="Canal", value=channel_ref, inline=True)
    embed.add_field(name="Severidad", value=nivel_display, inline=True)

    max_score = round(max(result.scores.values()), 3) if result.scores and len(result.scores) > 0 else 0.0
    embed.add_field(name="Score máximo", value=f"{max_score:.3f}", inline=True)

    cats = ", ".join(result.categorias) if result.categorias else "ninguna"
    embed.add_field(name="Categorías", value=cats, inline=True)

    flags = []
    if result.ofuscacion:
        flags.append("ofuscación")
    if result.spanglish:
        flags.append("spanglish")
    if result.doble_sentido:
        flags.append("doble sentido")
    if result.humor_negro and result.humor_negro[0]:
        flags.append(f"humor negro ({result.humor_negro[1]})")
    embed.add_field(name="Flags", value=", ".join(flags) if flags else "—", inline=True)

    actions_list = []
    if action.dry_run:
        if action.delete_planned:
            actions_list.append("eliminación simulada (DRY-RUN)")
        if action.dm_planned:
            actions_list.append("DM simulado (DRY-RUN)")
        if action.timeout_planned:
            actions_list.append("timeout simulado (DRY-RUN)")
    else:
        if action.delete_executed:
            actions_list.append("mensaje eliminado")
        elif action.delete_planned:
            actions_list.append("eliminación planeada (no ejecutada)")
        if action.dm_executed:
            actions_list.append("DM enviado")
        if action.dm_failed:
            actions_list.append("DM fallido")
        if action.timeout_executed:
            actions_list.append("timeout aplicado")
        elif action.timeout_planned:
            actions_list.append("timeout planeado (no ejecutado)")
    if action.degraded:
        actions_list.append("degradado")
    embed.add_field(
        name="Acciones",
        value=", ".join(actions_list) if actions_list else "ninguna",
        inline=False,
    )

    embed.add_field(
        name="Advertencias acumuladas",
        value=str(result.advertencias_acum),
        inline=True,
    )

    fragment = redact_text(result.text_original)[:200]
    embed.add_field(name="Mensaje", value=f"```\n{fragment}\n```", inline=False)

    if event == "edit":
        embed.set_footer(text="Evento: edición de mensaje")

    return embed


async def publish(
    bot: discord.Client,
    result: ModerationResult,
    message: discord.Message,
    action: ActionResult,
    event: str = "message",
) -> None:
    embed = build_embed(result, message, action, event)

    if config.mod_log_channel_id:
        try:
            channel = bot.get_channel(config.mod_log_channel_id)
            if channel and isinstance(channel, discord.TextChannel):
                await channel.send(embed=embed)
        except Exception:
            pass

    _persist_to_jsonl(result, message, action, event)


def _persist_to_jsonl(
    result: ModerationResult,
    message: discord.Message,
    action: ActionResult,
    event: str,
) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event": event,
        "user_id": result.user_id,
        "username": redact_text(result.username),
        "channel_id": result.channel_id,
        "channel_name": result.channel_name,
        "nivel_riesgo": result.nivel_riesgo,
        "max_score": round(max(result.scores.values()), 3) if result.scores and len(result.scores) > 0 else 0.0,
        "categorias": result.categorias,
        "ofuscacion": result.ofuscacion,
        "spanglish": result.spanglish,
        "doble_sentido": bool(result.doble_sentido),
        "humor_negro": result.humor_negro[0] if result.humor_negro else False,
        "advertencias_acum": result.advertencias_acum,
        "text_original": redact_text(result.text_original)[:200],
        "actions": action.to_dict(),
    }
    append_jsonl(BOT_ACTIONS_PATH, record)
