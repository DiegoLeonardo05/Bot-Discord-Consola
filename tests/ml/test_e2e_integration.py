from unittest.mock import MagicMock

import pytest

nltk = pytest.importorskip("nltk")
from ml.text_preprocessing import ensure_nltk_data

try:
    ensure_nltk_data()
    NLTK_READY = True
except Exception:
    NLTK_READY = False

from core.analyzer import ModerationResult, analyze_message
from ml import predictor
from ml.run_full_pipeline import _synthetic_csv
from ml.train_mlp_model import train

pytestmark = pytest.mark.integration


def _require_nltk_data():
    if not NLTK_READY:
        pytest.skip("NLTK data no disponible (sin red)")


@pytest.fixture
def tiny_trained_predictor(tmp_path, monkeypatch):
    _require_nltk_data()
    csv_path = _synthetic_csv(tmp_path / "synthetic_jigsaw.csv")
    models_dir = tmp_path / "models"
    train(
        str(csv_path),
        output_dir=models_dir,
        max_features=200,
        max_iter=5,
        nlp_mode="stem",
    )

    monkeypatch.setattr(predictor, "VECTORIZER_PATH", models_dir / "tfidf_vectorizer.joblib")
    monkeypatch.setattr(predictor, "CLASSIFIER_PATH", models_dir / "toxic_classifier.joblib")
    monkeypatch.setattr(predictor, "MODEL_META_PATH", models_dir / "model_meta.json")
    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()
    yield models_dir
    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()


def test_model_is_available_after_training(tiny_trained_predictor):
    _require_nltk_data()
    assert predictor.is_available() is True


def test_predict_returns_real_ml_metadata(tiny_trained_predictor):
    _require_nltk_data()
    result = predictor.predict_toxicity_scores("you are an idiot")

    assert len(result) == 8
    assert result["model_available"] is True
    assert result["model_type"] == "tfidf_mlp_jigsaw"


def test_analyze_message_invokes_real_ml(tiny_trained_predictor, monkeypatch, sample_user):
    _require_nltk_data()
    assert predictor.is_available() is True
    spy = MagicMock(wraps=predictor.predict_toxicity_scores)
    monkeypatch.setattr(predictor, "predict_toxicity_scores", spy)

    result = analyze_message(
        text="you are an idiot",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )

    assert isinstance(result, ModerationResult)
    assert isinstance(result.scores, dict)
    for label in predictor.LABELS:
        assert label in result.scores
    assert spy.call_count >= 1


def test_no_model_after_fixture_cleanup():
    _require_nltk_data()
    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()

    assert predictor.is_available() is False

    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()
