import json

from dashboard import eda_view


def test_read_eda_report_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(eda_view, "EDA_REPORT_PATH", tmp_path / "missing.json")

    assert eda_view.read_eda_report() is None


def test_read_eda_report_returns_json_when_valid(tmp_path, monkeypatch):
    report = {"n_rows": 3, "label_balance": {"toxic": {"positivos": 1}}}
    path = tmp_path / "eda_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(eda_view, "EDA_REPORT_PATH", path)

    assert eda_view.read_eda_report() == report
