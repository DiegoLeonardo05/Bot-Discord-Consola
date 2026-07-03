import json

from ml import predictor


def test_load_model_type_defaults_without_meta(tmp_path, monkeypatch):
    predictor._load_model_type.cache_clear()
    monkeypatch.setattr(predictor, "MODEL_META_PATH", tmp_path / "missing_meta.json")

    assert predictor._load_model_type() == predictor.DEFAULT_MODEL_TYPE


def test_load_model_type_reads_model_meta(tmp_path, monkeypatch):
    meta_path = tmp_path / "model_meta.json"
    meta_path.write_text(json.dumps({"model_type": "X"}), encoding="utf-8")
    predictor._load_model_type.cache_clear()
    monkeypatch.setattr(predictor, "MODEL_META_PATH", meta_path)

    assert predictor._load_model_type() == "X"
