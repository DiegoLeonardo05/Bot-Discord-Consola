from core.analyzer import analyze_message
from ml.predictor import is_available


class TestIntegrationNoModel:
    def test_motor_works_without_model(self, sample_user):
        result = analyze_message(
            text="hello world",
            user_id=sample_user["user_id"],
            username=sample_user["username"],
            channel_id=sample_user["channel_id"],
            channel_name=sample_user["channel_name"],
        )
        assert result is not None
        assert isinstance(result.scores, dict)
        assert "toxic" in result.scores

    def test_import_core_no_model_required(self):
        from core import analyze_message, ModerationResult
        assert analyze_message is not None
        assert ModerationResult is not None

    def test_is_available_false_in_tests(self):
        assert is_available() is False
