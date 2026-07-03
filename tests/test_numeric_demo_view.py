import json

from dashboard import numeric_demo_view


def test_read_numeric_demo_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(numeric_demo_view, "NUMERIC_METRICS_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(
        numeric_demo_view,
        "NUMERIC_CONFUSION_PATH",
        tmp_path / "missing_confusion.json",
    )

    assert numeric_demo_view.read_numeric_demo() is None


def test_read_numeric_demo_returns_metrics_and_confusion(tmp_path, monkeypatch):
    metrics = {"model_type": "numeric_mlp_5features", "accuracy": 0.75}
    confusion = {"tn": 2, "fp": 1, "fn": 0, "tp": 3}
    metrics_path = tmp_path / "metrics.json"
    confusion_path = tmp_path / "confusion_matrix.json"
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    confusion_path.write_text(json.dumps(confusion), encoding="utf-8")
    monkeypatch.setattr(numeric_demo_view, "NUMERIC_METRICS_PATH", metrics_path)
    monkeypatch.setattr(numeric_demo_view, "NUMERIC_CONFUSION_PATH", confusion_path)

    assert numeric_demo_view.read_numeric_demo() == {
        "metrics": metrics,
        "confusion": confusion,
    }
