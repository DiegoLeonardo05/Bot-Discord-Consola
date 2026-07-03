from unittest.mock import patch, MagicMock
import numpy as np

from ml.predictor import (
    DEFAULT_MODEL_TYPE,
    LABELS,
    _load_artifacts,
    _load_model_type,
    predict_toxicity_scores,
)


class TestPredictorOutputShape:
    def setup_method(self):
        _load_artifacts.cache_clear()
        _load_model_type.cache_clear()

    def _make_mock_artifacts(self):
        vectorizer = MagicMock()
        vectorizer.transform.return_value = "mock_vec"

        classifier = MagicMock()
        probs = np.array([[0.85, 0.10, 0.40, 0.01, 0.70, 0.01]])
        classifier.predict_proba.return_value = probs

        return vectorizer, classifier

    def test_output_contains_all_labels(self):
        vec, clf = self._make_mock_artifacts()
        with patch("ml.predictor._load_artifacts", return_value=(vec, clf)):
            result = predict_toxicity_scores("you are an idiot")
            for label in LABELS:
                assert label in result

    def test_output_has_model_metadata(self):
        vec, clf = self._make_mock_artifacts()
        with patch("ml.predictor._load_artifacts", return_value=(vec, clf)):
            result = predict_toxicity_scores("test")
            assert "model_available" in result
            assert "model_type" in result
            assert result["model_available"] is True
            assert result["model_type"] == DEFAULT_MODEL_TYPE

    def test_scores_are_floats_in_range(self):
        vec, clf = self._make_mock_artifacts()
        with patch("ml.predictor._load_artifacts", return_value=(vec, clf)):
            result = predict_toxicity_scores("test text")
            for label in LABELS:
                val = result[label]
                assert isinstance(val, float)
                assert 0.0 <= val <= 1.0

    def test_output_has_exactly_eight_keys(self):
        vec, clf = self._make_mock_artifacts()
        with patch("ml.predictor._load_artifacts", return_value=(vec, clf)):
            result = predict_toxicity_scores("test")
            assert len(result) == 8
