import os
from typing import Iterable


REDACTION = "[REDACTED]"

SECRET_ENV_KEYS = (
    "DISCORD_TOKEN",
    "DISCORD_WEBHOOK_URL",
    "API_KEY",
)


def _secret_values() -> Iterable[str]:
    for key in SECRET_ENV_KEYS:
        value = os.getenv(key, "")
        if value and len(value) >= 8:
            yield value


def redact_text(value: object) -> str:
    text = "" if value is None else str(value)
    for secret in _secret_values():
        if len(secret) >= 8:
            text = text.replace(secret, REDACTION)
    return text
