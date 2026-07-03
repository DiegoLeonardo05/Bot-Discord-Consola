import datetime
from dataclasses import dataclass, field
from typing import List

import discord

from core.models import ModerationResult
from core.risk import nivel_a_display, MAX_ADVERTENCIAS
from .config import config
from .permissions import bot_can_delete, bot_can_timeout
from .sanitization import redact_text


SEVERITY_ORDER = ["NULO", "ADVERTENCIA", "BAJO", "MEDIO", "ALTO", "CRÍTICO"]


def severity_gte(a: str, b: str) -> bool:
    try:
        return SEVERITY_ORDER.index(a) >= SEVERITY_ORDER.index(b)
    except ValueError:
        return False


@dataclass
class ActionResult:
    # Legacy fields — reflect REAL execution only (False under dry_run)
    deleted: bool = False
    dm_sent: bool = False
    dm_failed: bool = False
    timeout_applied: bool = False
    # New explicit planned/executed semantics
    delete_planned: bool = False
    delete_executed: bool = False
    dm_planned: bool = False
    dm_executed: bool = False
    timeout_planned: bool = False
    timeout_executed: bool = False
    dry_run: bool = True
    degraded: bool = False
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "deleted": self.deleted,
            "dm_sent": self.dm_sent,
            "dm_failed": self.dm_failed,
            "timeout_applied": self.timeout_applied,
            "delete_planned": self.delete_planned,
            "delete_executed": self.delete_executed,
            "dm_planned": self.dm_planned,
            "dm_executed": self.dm_executed,
            "timeout_planned": self.timeout_planned,
            "timeout_executed": self.timeout_executed,
            "dry_run": self.dry_run,
            "degraded": self.degraded,
            "errors": [redact_text(error) for error in self.errors],
        }


def should_delete(nivel: str) -> bool:
    return severity_gte(nivel, config.delete_on_severity)


def should_dm(nivel: str) -> bool:
    return nivel == config.warn_dm_on_severity


def should_timeout(nivel: str, advertencias_acum: int = 0) -> bool:
    return (
        severity_gte(nivel, config.timeout_on_severity)
        or advertencias_acum >= MAX_ADVERTENCIAS
    )


def get_timeout_seconds(nivel: str) -> int:
    if nivel == "CRÍTICO":
        return config.timeout_duration_seconds * 3
    return config.timeout_duration_seconds


def _build_dm_embed(result: ModerationResult) -> discord.Embed:
    color_map = {
        "NULO": discord.Color.light_grey(),
        "ADVERTENCIA": discord.Color.gold(),
        "BAJO": discord.Color.gold(),
        "MEDIO": discord.Color.orange(),
        "ALTO": discord.Color.red(),
        "CRÍTICO": discord.Color.dark_red(),
    }
    color = color_map.get(result.nivel_riesgo, discord.Color.greyple())
    nivel_display = nivel_a_display(result.nivel_riesgo)

    embed = discord.Embed(
        title=f"⚠️ Advertencia de moderación — {nivel_display}",
        color=color,
        timestamp=datetime.datetime.now(datetime.timezone.utc),
    )

    cats = ", ".join(result.categorias) if result.categorias else "ninguna"
    embed.add_field(name="Categorías detectadas", value=cats, inline=True)
    embed.add_field(
        name="Advertencias acumuladas",
        value=str(result.advertencias_acum),
        inline=True,
    )

    fragment = redact_text(result.text_original)[:200]
    embed.add_field(name="Mensaje", value=f"```\n{fragment}\n```", inline=False)
    embed.set_footer(text="Por favor revisa las reglas del servidor.")
    return embed


async def _try_dm(
    member: discord.Member,
    result: ModerationResult,
    action: ActionResult,
) -> None:
    if config.dry_run:
        return
    try:
        embed = _build_dm_embed(result)
        await member.send(embed=embed)
        action.dm_sent = True
        action.dm_executed = True
    except discord.Forbidden:
        action.dm_failed = True
        action.errors.append("DM bloqueados por el usuario")
    except discord.HTTPException as e:
        action.dm_failed = True
        action.errors.append(redact_text(f"HTTP error enviando DM: {e}"))
    except Exception as e:
        action.dm_failed = True
        action.errors.append(redact_text(f"Error inesperado enviando DM: {e}"))


async def _try_delete(
    message: discord.Message,
    action: ActionResult,
) -> None:
    if config.dry_run:
        return
    try:
        await message.delete()
        action.deleted = True
        action.delete_executed = True
    except discord.Forbidden:
        action.degraded = True
        action.errors.append("Sin permiso Manage Messages para borrar")
    except discord.NotFound:
        action.errors.append("Mensaje ya no existe")
    except discord.HTTPException as e:
        action.degraded = True
        action.errors.append(redact_text(f"HTTP error borrando: {e}"))
    except Exception as e:
        action.degraded = True
        action.errors.append(redact_text(f"Error inesperado borrando: {e}"))


async def _try_timeout(
    member: discord.Member,
    result: ModerationResult,
    action: ActionResult,
) -> None:
    if config.dry_run:
        return
    if not bot_can_timeout(member):
        action.degraded = True
        action.errors.append("Sin permiso Moderate Members para timeout")
        return
    try:
        seconds = get_timeout_seconds(result.nivel_riesgo)
        duration = datetime.timedelta(seconds=seconds)
        reason = f"Moderación automática: {result.nivel_riesgo}"
        if result.advertencias_acum >= MAX_ADVERTENCIAS:
            reason += f" ({result.advertencias_acum} advertencias acumuladas)"
        await member.timeout(duration, reason=reason)
        action.timeout_applied = True
        action.timeout_executed = True
    except discord.Forbidden:
        action.degraded = True
        action.errors.append("Forbidden al aplicar timeout")
    except discord.HTTPException as e:
        action.degraded = True
        action.errors.append(redact_text(f"HTTP error en timeout: {e}"))
    except Exception as e:
        action.degraded = True
        action.errors.append(redact_text(f"Error inesperado en timeout: {e}"))


async def apply(
    result: ModerationResult,
    message: discord.Message,
) -> ActionResult:
    action = ActionResult(dry_run=config.dry_run)

    if should_dm(result.nivel_riesgo):
        action.dm_planned = True
        await _try_dm(message.author, result, action)

    if should_delete(result.nivel_riesgo):
        action.delete_planned = True
        if not config.dry_run:
            if not bot_can_delete(message.channel):
                action.degraded = True
                action.errors.append("Sin permiso Manage Messages en el canal")
            else:
                await _try_delete(message, action)

    if should_timeout(result.nivel_riesgo, result.advertencias_acum):
        action.timeout_planned = True
        await _try_timeout(message.author, result, action)

    return action
