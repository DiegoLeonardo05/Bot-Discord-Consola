import json
import os
from typing import List, Dict, Any, Tuple


DEFAULT_LOG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "logs",
    "bot_actions.jsonl",
)


def read_events(path: str = DEFAULT_LOG_PATH) -> List[Dict[str, Any]]:
    events, _ = read_events_with_stats(path)
    return events


def read_events_with_stats(
    path: str = DEFAULT_LOG_PATH,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stats = {"valid": 0, "invalid": 0, "path_exists": False}

    if not os.path.isfile(path):
        return [], stats

    stats["path_exists"] = True
    events: List[Dict[str, Any]] = []

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    event = json.loads(stripped)
                    if isinstance(event, dict):
                        events.append(event)
                        stats["valid"] += 1
                    else:
                        stats["invalid"] += 1
                except (json.JSONDecodeError, ValueError):
                    stats["invalid"] += 1
    except OSError:
        stats["path_exists"] = False
        return [], stats

    return events, stats
