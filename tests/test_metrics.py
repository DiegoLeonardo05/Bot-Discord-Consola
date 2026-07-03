import pytest
from datetime import date

from dashboard.metrics import (
    count_total,
    count_incidents,
    count_by_risk,
    count_by_category,
    count_by_channel,
    count_by_user,
    filter_events,
)


def _make_event(**kwargs):
    base = {
        "nivel_riesgo": "NULO",
        "categorias": [],
        "channel_name": "general",
        "username": "user1",
        "timestamp_iso": "2026-05-28T04:54:26.031429+00:00",
    }
    base.update(kwargs)
    return base


class TestCountTotal:
    def test_empty(self):
        assert count_total([]) == 0

    def test_with_events(self):
        events = [_make_event(), _make_event()]
        assert count_total(events) == 2


class TestCountIncidents:
    def test_empty(self):
        assert count_incidents([]) == 0

    def test_nulo_no_incident(self):
        events = [_make_event(nivel_riesgo="NULO")]
        assert count_incidents(events) == 0

    def test_alto_is_incident(self):
        events = [_make_event(nivel_riesgo="ALTO")]
        assert count_incidents(events) == 1

    def test_mixed(self):
        events = [
            _make_event(nivel_riesgo="NULO"),
            _make_event(nivel_riesgo="ALTO"),
            _make_event(nivel_riesgo="MEDIO"),
        ]
        assert count_incidents(events) == 2

    def test_deleted_action_is_incident(self):
        events = [_make_event(nivel_riesgo="NULO", actions={"deleted": True})]
        assert count_incidents(events) == 1


class TestCountByRisk:
    def test_empty(self):
        result = count_by_risk([])
        assert result == {"NULO": 0, "BAJO": 0, "MEDIO": 0, "ALTO": 0}

    def test_counts(self):
        events = [
            _make_event(nivel_riesgo="NULO"),
            _make_event(nivel_riesgo="ALTO"),
            _make_event(nivel_riesgo="ALTO"),
            _make_event(nivel_riesgo="MEDIO"),
        ]
        result = count_by_risk(events)
        assert result["NULO"] == 1
        assert result["ALTO"] == 2
        assert result["MEDIO"] == 1
        assert result["BAJO"] == 0

    def test_missing_key_defaults_to_nulo(self):
        events = [{"username": "x"}]
        result = count_by_risk(events)
        assert result["NULO"] == 1

    def test_advertencia_maps_to_bajo(self):
        events = [_make_event(nivel_riesgo="ADVERTENCIA")]
        result = count_by_risk(events)
        assert result["BAJO"] == 1

    def test_critico_maps_to_alto(self):
        events = [_make_event(nivel_riesgo="CRÍTICO")]
        result = count_by_risk(events)
        assert result["ALTO"] == 1


class TestCountByCategory:
    def test_empty(self):
        result = count_by_category([])
        assert all(v == 0 for v in result.values())

    def test_counts(self):
        events = [
            _make_event(categorias=["toxic", "insult"]),
            _make_event(categorias=["toxic"]),
            _make_event(categorias=["threat"]),
        ]
        result = count_by_category(events)
        assert result["toxic"] == 2
        assert result["insult"] == 1
        assert result["threat"] == 1
        assert result["obscene"] == 0

    def test_missing_categorias_key(self):
        events = [{"username": "x"}]
        result = count_by_category(events)
        assert all(v == 0 for v in result.values())


class TestCountByChannel:
    def test_empty(self):
        assert count_by_channel([]) == {}

    def test_counts(self):
        events = [
            _make_event(channel_name="general"),
            _make_event(channel_name="general"),
            _make_event(channel_name="mod-logs"),
        ]
        result = count_by_channel(events)
        assert result["general"] == 2
        assert result["mod-logs"] == 1


class TestCountByUser:
    def test_empty(self):
        assert count_by_user([]) == []

    def test_counts(self):
        events = [
            _make_event(username="alice"),
            _make_event(username="bob"),
            _make_event(username="alice"),
        ]
        result = count_by_user(events)
        assert result[0] == ("alice", 2)
        assert result[1] == ("bob", 1)

    def test_top_limit(self):
        events = [_make_event(username=f"user{i}") for i in range(30)]
        result = count_by_user(events, top=5)
        assert len(result) == 5


class TestFilterEvents:
    def test_no_filters(self):
        events = [_make_event(), _make_event()]
        assert len(filter_events(events)) == 2

    def test_filter_by_risk(self):
        events = [
            _make_event(nivel_riesgo="ALTO"),
            _make_event(nivel_riesgo="NULO"),
            _make_event(nivel_riesgo="MEDIO"),
        ]
        result = filter_events(events, risks=["ALTO"])
        assert len(result) == 1
        assert result[0]["nivel_riesgo"] == "ALTO"

    def test_filter_by_category(self):
        events = [
            _make_event(categorias=["toxic"]),
            _make_event(categorias=["insult"]),
            _make_event(categorias=["toxic", "insult"]),
        ]
        result = filter_events(events, categories=["insult"])
        assert len(result) == 2

    def test_filter_by_channel(self):
        events = [
            _make_event(channel_name="general"),
            _make_event(channel_name="mod-logs"),
        ]
        result = filter_events(events, channels=["general"])
        assert len(result) == 1

    def test_filter_by_user(self):
        events = [
            _make_event(username="alice"),
            _make_event(username="bob"),
            _make_event(username="Alice2"),
        ]
        result = filter_events(events, user="alice")
        assert len(result) == 2

    def test_filter_by_date_range(self):
        events = [
            _make_event(timestamp_iso="2026-01-15T10:00:00"),
            _make_event(timestamp_iso="2026-06-15T10:00:00"),
            _make_event(timestamp_iso="2026-12-15T10:00:00"),
        ]
        result = filter_events(
            events,
            date_from=date(2026, 3, 1),
            date_to=date(2026, 9, 1),
        )
        assert len(result) == 1

    def test_missing_timestamp_kept_in_date_filter(self):
        events = [
            _make_event(timestamp_iso="2026-01-15T10:00:00"),
            {"nivel_riesgo": "ALTO", "username": "x"},
        ]
        result = filter_events(
            events,
            date_from=date(2026, 6, 1),
            date_to=date(2026, 12, 31),
        )
        assert len(result) == 1

    def test_does_not_mutate_input(self):
        events = [_make_event(nivel_riesgo="ALTO"), _make_event(nivel_riesgo="NULO")]
        original_len = len(events)
        filter_events(events, risks=["ALTO"])
        assert len(events) == original_len

    def test_filter_by_user_with_null_username(self):
        events = [
            _make_event(username=None),
            _make_event(username="alice"),
        ]
        result = filter_events(events, user="alice")
        assert len(result) == 1
        assert result[0]["username"] == "alice"

    def test_filter_by_category_with_null_category(self):
        events = [
            _make_event(categorias=None),
            _make_event(categorias=["toxic"]),
        ]
        result = filter_events(events, categories=["toxic"])
        assert len(result) == 1
        assert result[0]["categorias"] == ["toxic"]
