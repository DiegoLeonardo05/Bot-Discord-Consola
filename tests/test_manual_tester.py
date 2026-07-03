import pytest

from dashboard.manual_tester import analyze_message


class TestAnalyzeMessage:
    def test_returns_dict(self):
        result = analyze_message("hola")
        assert isinstance(result, dict)

    def test_expected_keys(self):
        result = analyze_message("hola")
        if "error" not in result:
            assert "nlp" in result
            assert "ml_scores" in result
            assert "categories" in result
            assert "risk" in result
            assert "risk_display" in result
            assert "decision" in result
            assert "dry_run" in result
            assert result["dry_run"] is True

    def test_clean_message(self):
        result = analyze_message("buenos dias a todos")
        assert "error" not in result
        assert result["risk"] == "NULO"
        assert result["risk_display"] == "SIN INCIDENTE"
        assert result["categories"] == []

    def test_toxic_message(self):
        result = analyze_message("eres un pendejo")
        assert "error" not in result
        assert result["risk"] != "NULO"
        assert len(result["categories"]) > 0

    def test_empty_string(self):
        result = analyze_message("")
        assert isinstance(result, dict)

    def test_decision_is_simulation(self):
        result = analyze_message("hola mundo")
        if "error" not in result:
            assert "SIMULACION" in result["decision"]

    def test_ml_scores_has_all_categories(self):
        result = analyze_message("hola")
        if "error" not in result:
            scores = result["ml_scores"]
            for cat in ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]:
                assert cat in scores
