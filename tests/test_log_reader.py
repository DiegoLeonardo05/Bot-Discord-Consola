import json
import os
import pytest

from dashboard.log_reader import read_events, read_events_with_stats


class TestReadEvents:
    def test_nonexistent_file_returns_empty(self, tmp_path):
        path = str(tmp_path / "no_existe.jsonl")
        events = read_events(path)
        assert events == []

    def test_nonexistent_file_stats(self, tmp_path):
        path = str(tmp_path / "no_existe.jsonl")
        events, stats = read_events_with_stats(path)
        assert events == []
        assert stats["valid"] == 0
        assert stats["invalid"] == 0
        assert stats["path_exists"] is False

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        events, stats = read_events_with_stats(str(path))
        assert events == []
        assert stats["valid"] == 0
        assert stats["invalid"] == 0
        assert stats["path_exists"] is True

    def test_valid_lines(self, tmp_path):
        path = tmp_path / "valid.jsonl"
        lines = [
            json.dumps({"event": "message", "risk": "ALTO"}),
            json.dumps({"event": "message", "risk": "NULO"}),
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        events, stats = read_events_with_stats(str(path))
        assert len(events) == 2
        assert stats["valid"] == 2
        assert stats["invalid"] == 0

    def test_mixed_valid_invalid_lines(self, tmp_path):
        path = tmp_path / "mixed.jsonl"
        lines = [
            json.dumps({"event": "message", "risk": "ALTO"}),
            "esto no es json",
            json.dumps({"event": "message", "risk": "NULO"}),
            "{json invalido",
            "",
            json.dumps({"event": "message", "risk": "BAJO"}),
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        events, stats = read_events_with_stats(str(path))
        assert len(events) == 3
        assert stats["valid"] == 3
        assert stats["invalid"] == 2

    def test_blank_lines_ignored(self, tmp_path):
        path = tmp_path / "blanks.jsonl"
        lines = [
            "",
            json.dumps({"event": "message"}),
            "",
            "   ",
            json.dumps({"event": "message2"}),
            "",
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        events, stats = read_events_with_stats(str(path))
        assert len(events) == 2
        assert stats["valid"] == 2
        assert stats["invalid"] == 0

    def test_non_dict_json_ignored(self, tmp_path):
        path = tmp_path / "non_dict.jsonl"
        lines = [
            json.dumps([1, 2, 3]),
            json.dumps({"event": "ok"}),
            json.dumps("just a string"),
        ]
        path.write_text("\n".join(lines), encoding="utf-8")
        events, stats = read_events_with_stats(str(path))
        assert len(events) == 1
        assert stats["valid"] == 1
        assert stats["invalid"] == 2

    def test_encoding_raro_no_crash(self, tmp_path):
        path = tmp_path / "encoding.jsonl"
        path.write_bytes(b'\x80\x81\x82\n{"event": "ok"}\n\xff\xfe\n')
        events, stats = read_events_with_stats(str(path))
        assert len(events) == 1
        assert stats["path_exists"] is True

    def test_read_events_simple(self, tmp_path):
        path = tmp_path / "simple.jsonl"
        path.write_text(json.dumps({"a": 1}), encoding="utf-8")
        events = read_events(str(path))
        assert len(events) == 1
        assert events[0]["a"] == 1
