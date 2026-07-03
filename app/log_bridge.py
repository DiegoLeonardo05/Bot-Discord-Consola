"""Puente de registro entre la consola de la entrega final y el dashboard.

El dashboard Streamlit lee sus metricas de logs/bot_actions.jsonl, archivo que
normalmente escribe el bot de Discord (bot/logs.py). Ese modulo importa
discord, por lo que no puede usarse desde la demo de consola sin token. Este
modulo replica el mismo esquema de registro sin depender de discord: cada
frase analizada en consola aparece en el dashboard como un incidente simulado
(dry_run=True), con acciones planeadas segun el nivel de riesgo.
"""

from __future__ import annotations

import datetime

from bot.sanitization import redact_text
from core.models import ModerationResult
from storage.json_store import append_jsonl
from storage.paths import BASE_DIR

LOGS_DIR = BASE_DIR / "logs"
BOT_ACTIONS_PATH = LOGS_DIR / "bot_actions.jsonl"

# Niveles que en el bot real disparan eliminacion del mensaje / DM al usuario
# (espejo de core.risk.ejecutar_accion_bot, sin importar la config del bot).
NIVELES_CON_ELIMINACION = {"MEDIO", "ALTO", "CRÍTICO"}
NIVELES_CON_DM = {"ADVERTENCIA", "BAJO", "MEDIO", "ALTO", "CRÍTICO"}
NIVELES_CON_TIMEOUT = {"CRÍTICO"}


def _acciones_simuladas(nivel: str) -> dict:
    """Arma el bloque `actions` con la semantica planned/executed del bot.

    En consola nada se ejecuta realmente, asi que todo queda como planeado
    bajo dry_run, igual que el modo simulacion del bot de Discord.
    """
    return {
        "deleted": False,
        "dm_sent": False,
        "dm_failed": False,
        "timeout_applied": False,
        "delete_planned": nivel in NIVELES_CON_ELIMINACION,
        "delete_executed": False,
        "dm_planned": nivel in NIVELES_CON_DM,
        "dm_executed": False,
        "timeout_planned": nivel in NIVELES_CON_TIMEOUT,
        "timeout_executed": False,
        "dry_run": True,
        "degraded": False,
        "errors": [],
    }


def registrar_evento_dashboard(result: ModerationResult) -> None:
    """Persiste el analisis de consola con el mismo esquema que bot/logs.py."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_iso": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event": "console",
        "user_id": result.user_id,
        "username": redact_text(result.username),
        "channel_id": result.channel_id,
        "channel_name": result.channel_name,
        "nivel_riesgo": result.nivel_riesgo,
        "max_score": round(max(result.scores.values()), 3) if result.scores else 0.0,
        "categorias": result.categorias,
        "ofuscacion": result.ofuscacion,
        "spanglish": result.spanglish,
        "doble_sentido": bool(result.doble_sentido),
        "humor_negro": result.humor_negro[0] if result.humor_negro else False,
        "advertencias_acum": result.advertencias_acum,
        "text_original": redact_text(result.text_original)[:200],
        "actions": _acciones_simuladas(result.nivel_riesgo),
    }
    append_jsonl(BOT_ACTIONS_PATH, record)
