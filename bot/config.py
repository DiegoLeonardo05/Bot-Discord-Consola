import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv


load_dotenv()


class ConfigError(Exception):
    pass


def _get_required(key: str) -> str:
    value = os.getenv(key)
    if not value:
        raise ConfigError(f"Variable de entorno obligatoria no definida: {key}")
    return value


def _get_optional(key: str, default: str = "") -> str:
    return os.getenv(key, default)


def _get_bool(key: str, default: bool = False) -> bool:
    value = os.getenv(key, "").lower()
    if value in ("true", "1", "yes", "si", "sí"):
        return True
    if value in ("false", "0", "no"):
        return False
    return default


def _get_int(key: str, default: int = 0) -> int:
    value = os.getenv(key, "")
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        raise ConfigError(f"Variable {key} debe ser un entero válido, recibido: {value}")


def _get_csv_ints(key: str) -> List[int]:
    value = os.getenv(key, "")
    if not value:
        return []
    result = []
    for item in value.split(","):
        item = item.strip()
        if item:
            try:
                result.append(int(item))
            except ValueError:
                raise ConfigError(f"Variable {key} contiene valor no entero: {item}")
    return result


class Config:
    def __init__(self):
        self.discord_token: str = ""
        self.discord_guild_id: Optional[int] = None
        self.mod_log_channel_id: int = 0
        self.mod_role_ids: List[int] = []
        self.dry_run: bool = True
        self.delete_on_severity: str = "MEDIO"
        self.warn_dm_on_severity: str = "ADVERTENCIA"
        self.timeout_on_severity: str = "CRÍTICO"
        self.timeout_duration_seconds: int = 600
        self.ignored_channel_ids: List[int] = []
        self.ignored_role_ids: List[int] = []
        self.max_message_length: int = 2000
        self.command_prefix: str = "!"
        self._loaded: bool = False

    def load(self) -> None:
        self.discord_token = _get_required("DISCORD_TOKEN")
        self.mod_log_channel_id = _get_int("MOD_LOG_CHANNEL_ID", 0)
        if self.mod_log_channel_id == 0:
            raise ConfigError("MOD_LOG_CHANNEL_ID es obligatorio y debe ser un entero válido")

        self.mod_role_ids = _get_csv_ints("MOD_ROLE_IDS")
        if not self.mod_role_ids:
            raise ConfigError("MOD_ROLE_IDS es obligatorio (CSV de IDs de roles moderador)")

        guild_id = _get_optional("DISCORD_GUILD_ID")
        if guild_id:
            self.discord_guild_id = int(guild_id)

        self.dry_run = _get_bool("DRY_RUN", True)
        self.delete_on_severity = _get_optional("DELETE_ON_SEVERITY", "MEDIO")
        self.warn_dm_on_severity = _get_optional("WARN_DM_ON_SEVERITY", "ADVERTENCIA")
        self.timeout_on_severity = _get_optional("TIMEOUT_ON_SEVERITY", "CRÍTICO")
        self.timeout_duration_seconds = _get_int("TIMEOUT_DURATION_SECONDS", 600)
        self.ignored_channel_ids = _get_csv_ints("IGNORED_CHANNEL_IDS")
        self.ignored_role_ids = _get_csv_ints("IGNORED_ROLE_IDS")
        self.max_message_length = _get_int("MAX_MESSAGE_LENGTH", 2000)
        self.command_prefix = _get_optional("COMMAND_PREFIX", "!")
        self._loaded = True

    def __repr__(self) -> str:
        return (
            f"Config(dry_run={self.dry_run}, "
            f"mod_log_channel_id={self.mod_log_channel_id}, "
            f"mod_role_ids={self.mod_role_ids}, "
            f"delete_on_severity={self.delete_on_severity})"
        )


config = Config()
