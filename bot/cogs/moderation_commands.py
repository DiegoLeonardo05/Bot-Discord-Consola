import datetime

import discord
from discord import app_commands
from discord.ext import commands

from core.risk import nivel_a_display
from ..config import config
from ..permissions import is_moderator
from ..logs import BOT_ACTIONS_PATH
from ..sanitization import redact_text
from storage.paths import WARNINGS_PATH, REPORTS_PATH, INCIDENTS_PATH
from storage.json_store import load_json, save_json, append_jsonl, read_jsonl


VALID_SEVERITIES = {"ADVERTENCIA", "BAJO", "MEDIO", "ALTO", "CRÍTICO"}


def _log_config_change(
    actor_id,
    actor_name: str,
    command: str,
    field: str,
    old,
    new,
) -> None:
    record = {
        "timestamp_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event": "config_change",
        "source": "slash_command",
        "command": command,
        "field": field,
        "old": old,
        "new": new,
        "actor_id": str(actor_id) if actor_id is not None else "",
        "actor_name": redact_text(actor_name),
    }
    try:
        append_jsonl(BOT_ACTIONS_PATH, record)
    except Exception:
        pass


def _require_mod(interaction: discord.Interaction) -> bool:
    if not isinstance(interaction.user, discord.Member):
        return False
    return is_moderator(interaction.user)


class ModerationCommands(commands.Cog):
    def __init__(self, bot: commands.Bot):
        self.bot = bot

    @app_commands.command(name="ping", description="Verifica que el bot está activo")
    async def ping(self, interaction: discord.Interaction) -> None:
        latency_ms = round(self.bot.latency * 1000)
        dry_status = "🔒 DRY-RUN" if config.dry_run else "🟢 ACTIVO"
        await interaction.response.send_message(
            f"🏓 Pong! Latencia: {latency_ms}ms | Estado: {dry_status}",
            ephemeral=True,
        )

    @app_commands.command(name="reportar", description="Reporta un usuario al equipo de moderación")
    @app_commands.describe(usuario="Usuario a reportar", razon="Motivo del reporte")
    async def reportar(
        self,
        interaction: discord.Interaction,
        usuario: discord.Member,
        razon: str,
    ) -> None:
        report = {
            "id": datetime.datetime.now(datetime.timezone.utc).timestamp(),
            "timestamp_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "reporter_id": str(interaction.user.id),
            "reporter_name": interaction.user.name,
            "target_id": str(usuario.id),
            "target_name": usuario.name,
            "reason": razon,
            "guild_id": str(interaction.guild_id) if interaction.guild_id else "",
            "status": "pending",
        }
        append_jsonl(REPORTS_PATH, report)

        await interaction.response.send_message(
            f"✅ Reporte enviado contra **{usuario.name}**. Un moderador lo revisará.",
            ephemeral=True,
        )

    @app_commands.command(name="historial", description="Consulta el historial de un usuario")
    @app_commands.describe(usuario="Usuario a consultar")
    async def historial(
        self,
        interaction: discord.Interaction,
        usuario: discord.Member,
    ) -> None:
        if not _require_mod(interaction):
            await interaction.response.send_message(
                "❌ No autorizado. Solo moderadores.", ephemeral=True
            )
            return

        warnings_data = load_json(WARNINGS_PATH, {})
        user_key = str(usuario.id)
        user_warnings = warnings_data.get(user_key, {"count": 0, "mensajes": []})

        incidents = read_jsonl(INCIDENTS_PATH)
        user_incidents = [
            inc for inc in incidents if inc.get("user_id") == user_key
        ][:10]

        embed = discord.Embed(
            title=f"Historial de {usuario.name}",
            color=discord.Color.blue(),
            timestamp=datetime.datetime.now(datetime.timezone.utc),
        )
        embed.add_field(
            name="Advertencias acumuladas",
            value=str(user_warnings.get("count", 0)),
            inline=True,
        )
        embed.add_field(
            name="Incidentes registrados",
            value=str(len(user_incidents)),
            inline=True,
        )

        if user_incidents:
            recent = user_incidents[-5:]
            lines = []
            for inc in recent:
                nivel = nivel_a_display(inc.get("nivel_riesgo", "?"))
                cats = ", ".join(inc.get("categorias", [])) or "—"
                lines.append(f"**{nivel}** — {cats}")
            embed.add_field(
                name="Últimos incidentes",
                value="\n".join(lines),
                inline=False,
            )

        await interaction.response.send_message(embed=embed, ephemeral=True)

    @app_commands.command(name="desbanear", description="Resetea las advertencias de un usuario")
    @app_commands.describe(usuario="Usuario a desbanear")
    async def desbanear(
        self,
        interaction: discord.Interaction,
        usuario: discord.Member,
    ) -> None:
        if not _require_mod(interaction):
            await interaction.response.send_message(
                "❌ No autorizado. Solo moderadores.", ephemeral=True
            )
            return

        warnings_data = load_json(WARNINGS_PATH, {})
        user_key = str(usuario.id)
        if user_key in warnings_data:
            del warnings_data[user_key]
            save_json(WARNINGS_PATH, warnings_data)

        await interaction.response.send_message(
            f"✅ Advertencias de **{usuario.name}** reseteadas.",
            ephemeral=True,
        )

    @app_commands.command(name="dryrun", description="Activa o desactiva el modo dry-run")
    @app_commands.describe(estado="true para activar, false para desactivar")
    async def dryrun(
        self,
        interaction: discord.Interaction,
        estado: bool,
    ) -> None:
        if not _require_mod(interaction):
            await interaction.response.send_message(
                "❌ No autorizado. Solo moderadores.", ephemeral=True
            )
            return

        old_value = config.dry_run
        config.dry_run = estado
        _log_config_change(
            actor_id=getattr(interaction.user, "id", None),
            actor_name=getattr(interaction.user, "name", ""),
            command="/dryrun",
            field="dry_run",
            old=old_value,
            new=estado,
        )
        status = "🔒 ACTIVADO" if estado else "🟢 DESACTIVADO"
        await interaction.response.send_message(
            f"Modo DRY-RUN: {status}", ephemeral=True
        )

    @app_commands.command(name="umbral", description="Consulta o cambia un umbral operativo del bot")
    @app_commands.describe(
        nombre="Nombre del umbral (DELETE_ON_SEVERITY, WARN_DM_ON_SEVERITY, TIMEOUT_ON_SEVERITY, TIMEOUT_DURATION_SECONDS)",
        valor="Nuevo valor (dejar vacío para consultar)",
    )
    async def umbral(
        self,
        interaction: discord.Interaction,
        nombre: str,
        valor: str = "",
    ) -> None:
        if not _require_mod(interaction):
            await interaction.response.send_message(
                "❌ No autorizado. Solo moderadores.", ephemeral=True
            )
            return

        valid_thresholds = {
            "DELETE_ON_SEVERITY": ("delete_on_severity", str),
            "WARN_DM_ON_SEVERITY": ("warn_dm_on_severity", str),
            "TIMEOUT_ON_SEVERITY": ("timeout_on_severity", str),
            "TIMEOUT_DURATION_SECONDS": ("timeout_duration_seconds", int),
        }

        nombre_upper = nombre.upper()
        if nombre_upper not in valid_thresholds:
            valid_names = ", ".join(valid_thresholds.keys())
            await interaction.response.send_message(
                f"❌ Umbral desconocido. Válidos: {valid_names}",
                ephemeral=True,
            )
            return

        attr_name, type_cast = valid_thresholds[nombre_upper]
        current = getattr(config, attr_name)

        if not valor:
            await interaction.response.send_message(
                f"📊 **{nombre_upper}** = `{current}`", ephemeral=True
            )
            return

        try:
            new_value = type_cast(valor)
            if attr_name.endswith("_severity") and new_value not in VALID_SEVERITIES:
                valid_values = ", ".join(sorted(VALID_SEVERITIES))
                await interaction.response.send_message(
                    f"❌ Severidad inválida. Válidas: {valid_values}",
                    ephemeral=True,
                )
                return
            if attr_name == "timeout_duration_seconds" and new_value <= 0:
                await interaction.response.send_message(
                    "❌ TIMEOUT_DURATION_SECONDS debe ser mayor que 0",
                    ephemeral=True,
                )
                return
            old_value = getattr(config, attr_name)
            setattr(config, attr_name, new_value)
            _log_config_change(
                actor_id=getattr(interaction.user, "id", None),
                actor_name=getattr(interaction.user, "name", ""),
                command="/umbral",
                field=attr_name,
                old=old_value,
                new=new_value,
            )
            await interaction.response.send_message(
                f"✅ **{nombre_upper}** actualizado a `{new_value}`",
                ephemeral=True,
            )
        except (ValueError, TypeError) as e:
            await interaction.response.send_message(
                f"❌ Valor inválido para {nombre_upper}: {e}",
                ephemeral=True,
            )


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ModerationCommands(bot))
