from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from collections import Counter

CATEGORIAS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
RIESGOS = ["NULO", "BAJO", "MEDIO", "ALTO"]


def count_total(events: List[Dict[str, Any]]) -> int:
    return len(events)


def count_incidents(events: List[Dict[str, Any]]) -> int:
    count = 0
    for e in events:
        risk = e.get("nivel_riesgo", e.get("risk", "NULO"))
        action = e.get("action", e.get("accion", ""))
        actions = e.get("actions", {})
        if isinstance(actions, dict):
            # Tolerate legacy logs (only `deleted`) and new logs
            # (`delete_planned` / `delete_executed`). Any of these signals
            # that a moderation action was at least planned for this event.
            deleted = bool(
                actions.get("deleted", False)
                or actions.get("delete_executed", False)
                or actions.get("delete_planned", False)
            )
        else:
            deleted = False
        if risk not in ("NULO",) or deleted or action not in ("", "allow"):
            if risk != "NULO" or deleted:
                count += 1
    return count


def count_by_risk(events: List[Dict[str, Any]]) -> Dict[str, int]:
    result = {r: 0 for r in RIESGOS}
    for e in events:
        risk = e.get("nivel_riesgo", e.get("risk", "NULO"))
        if risk in result:
            result[risk] += 1
        elif risk == "ADVERTENCIA":
            result["BAJO"] = result.get("BAJO", 0) + 1
        elif risk == "CRÍTICO":
            result["ALTO"] = result.get("ALTO", 0) + 1
    return result


def count_by_category(events: List[Dict[str, Any]]) -> Dict[str, int]:
    result = {c: 0 for c in CATEGORIAS}
    for e in events:
        cats = e.get("categorias", e.get("categories", []))
        if not isinstance(cats, list):
            continue
        for cat in cats:
            if cat in result:
                result[cat] += 1
    return result


def count_by_channel(events: List[Dict[str, Any]]) -> Dict[str, int]:
    counter: Counter = Counter()
    for e in events:
        channel = e.get("channel_name", e.get("channel", "desconocido"))
        counter[channel] += 1
    return dict(counter)


def count_by_user(
    events: List[Dict[str, Any]], top: int = 20
) -> List[Tuple[str, int]]:
    counter: Counter = Counter()
    for e in events:
        user = e.get("username", e.get("user", "desconocido"))
        counter[user] += 1
    return counter.most_common(top)


def _parse_timestamp(ts: str) -> Optional[datetime]:
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(ts, fmt)
        except (ValueError, TypeError):
            continue
    if "+" in ts or ts.endswith("Z"):
        try:
            clean = ts.replace("Z", "+00:00")
            return datetime.fromisoformat(clean)
        except (ValueError, TypeError):
            pass
    try:
        return datetime.fromisoformat(ts)
    except (ValueError, TypeError):
        return None


def filter_events(
    events: List[Dict[str, Any]],
    *,
    risks: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    channels: Optional[List[str]] = None,
    user: Optional[str] = None,
    date_from: Optional[Any] = None,
    date_to: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    filtered = list(events)

    if risks:
        risks_set = set(risks)
        filtered = [
            e for e in filtered
            if e.get("nivel_riesgo", e.get("risk", "NULO")) in risks_set
        ]

    if categories:
        cats_set = set(categories)
        filtered = [
            e for e in filtered
            if cats_set.intersection(set(e.get("categorias", e.get("categories", [])) or []))
        ]

    if channels:
        channels_set = set(channels)
        filtered = [
            e for e in filtered
            if e.get("channel_name", e.get("channel", "")) in channels_set
        ]

    if user:
        user_lower = user.lower()
        filtered = [
            e for e in filtered
            if user_lower in str(e.get("username", e.get("user", "")) or "").lower()
        ]

    if date_from or date_to:
        time_filtered = []
        for e in filtered:
            ts = e.get("timestamp_iso", e.get("timestamp", ""))
            if not ts:
                time_filtered.append(e)
                continue
            dt = _parse_timestamp(str(ts))
            if dt is None:
                time_filtered.append(e)
                continue
            dt_naive = dt.replace(tzinfo=None)
            if date_from:
                if isinstance(date_from, datetime):
                    df = date_from.replace(tzinfo=None)
                else:
                    df = datetime.combine(date_from, datetime.min.time())
                if dt_naive < df:
                    continue
            if date_to:
                if isinstance(date_to, datetime):
                    dt_end = date_to.replace(tzinfo=None)
                else:
                    dt_end = datetime.combine(date_to, datetime.max.time())
                if dt_naive > dt_end:
                    continue
            time_filtered.append(e)
        filtered = time_filtered

    return filtered
