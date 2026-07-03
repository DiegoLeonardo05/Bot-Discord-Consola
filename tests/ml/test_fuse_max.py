from ml.predictor import fuse_scores_max, LABELS


class TestFuseMax:
    def test_basic_max_fusion(self):
        a = {l: 0.3 for l in LABELS}
        b = {l: 0.7 for l in LABELS}
        result = fuse_scores_max(a, b)
        for label in LABELS:
            assert result[label] == 0.7

    def test_current_wins_when_higher(self):
        a = {"toxic": 0.9, "severe_toxic": 0.8, "obscene": 0.7,
             "threat": 0.6, "insult": 0.5, "identity_hate": 0.4}
        b = {l: 0.1 for l in LABELS}
        result = fuse_scores_max(a, b)
        for label in LABELS:
            assert result[label] == a[label]

    def test_ml_wins_when_higher(self):
        a = {l: 0.1 for l in LABELS}
        b = {"toxic": 0.9, "severe_toxic": 0.8, "obscene": 0.7,
             "threat": 0.6, "insult": 0.5, "identity_hate": 0.4}
        result = fuse_scores_max(a, b)
        for label in LABELS:
            assert result[label] == b[label]

    def test_missing_keys_tolerated(self):
        a = {"toxic": 0.5}
        b = {"insult": 0.8}
        result = fuse_scores_max(a, b)
        assert result["toxic"] == 0.5
        assert result["insult"] == 0.8
        for label in LABELS:
            assert label in result

    def test_none_values_tolerated(self):
        a = {"toxic": None, "severe_toxic": 0.5}
        b = {"toxic": 0.3, "severe_toxic": None}
        result = fuse_scores_max(a, b)
        assert result["toxic"] == 0.3
        assert result["severe_toxic"] == 0.5

    def test_invalid_string_values_tolerated(self):
        a = {"toxic": "not_a_number"}
        b = {"toxic": 0.6}
        result = fuse_scores_max(a, b)
        assert result["toxic"] == 0.6

    def test_preserves_non_label_keys(self):
        a = {"toxic": 0.5, "extra_key": "value"}
        b = {"toxic": 0.3}
        result = fuse_scores_max(a, b)
        assert result.get("extra_key") == "value"

    def test_empty_dicts(self):
        result = fuse_scores_max({}, {})
        for label in LABELS:
            assert result[label] == 0.0
