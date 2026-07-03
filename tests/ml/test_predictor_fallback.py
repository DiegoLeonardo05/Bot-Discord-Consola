from ml.predictor import DEFAULT_MODEL_TYPE, is_available, predict_toxicity_scores, LABELS


class TestPredictorFallback:
    def test_is_available_false_without_artifacts(self):
        assert is_available() is False

    def test_predict_returns_zeros_without_model(self):
        result = predict_toxicity_scores("hello world")
        assert result["model_available"] is False
        assert result["model_type"] == DEFAULT_MODEL_TYPE
        for label in LABELS:
            assert result[label] == 0.0

    def test_predict_no_exception(self):
        result = predict_toxicity_scores("")
        assert isinstance(result, dict)
        assert "model_available" in result

    def test_predict_none_input(self):
        result = predict_toxicity_scores(None)
        assert result["model_available"] is False

    def test_predict_long_input_no_crash(self):
        result = predict_toxicity_scores("x" * 10000)
        assert result["model_available"] is False
