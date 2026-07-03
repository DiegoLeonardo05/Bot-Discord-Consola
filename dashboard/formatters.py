from datetime import datetime
from typing import Any, List, Optional


def format_timestamp(value: Any) -> str:
    if value is None:
        return "N/D"
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")
        except (OSError, ValueError, OverflowError):
            return "N/D"
    if isinstance(value, str):
        for fmt in (
            "%Y-%m-%dT%H:%M:%S.%f%z",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
        ):
            try:
                return datetime.strptime(value, fmt).strftime("%Y-%m-%d %H:%M")
            except (ValueError, TypeError):
                continue
        try:
            clean = value.replace("Z", "+00:00")
            dt = datetime.fromisoformat(clean)
            return dt.strftime("%Y-%m-%d %H:%M")
        except (ValueError, TypeError):
            pass
    return "N/D"


def format_score(value: Any) -> str:
    if value is None:
        return "N/D"
    try:
        return f"{float(value):.2f}"
    except (ValueError, TypeError):
        return "N/D"


def categories_to_text(value: Any) -> str:
    if value is None:
        return "N/D"
    if isinstance(value, list):
        if not value:
            return "N/D"
        return ", ".join(str(c) for c in value)
    if isinstance(value, str):
        return value if value else "N/D"
    return "N/D"
