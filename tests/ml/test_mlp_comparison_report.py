import json

import pytest

nltk = pytest.importorskip("nltk")
from ml.text_preprocessing import ensure_nltk_data

try:
    ensure_nltk_data()
except Exception:
    pytest.skip("NLTK data no disponible (sin red)", allow_module_level=True)

from ml.train_jigsaw_model import LABELS
from ml.train_mlp_model import train
from tests.ml.test_mlp_train_smoke import write_synthetic_jigsaw_csv


def test_mlp_comparison_and_confusion_reports(tmp_path):
    csv_path = write_synthetic_jigsaw_csv(tmp_path)
    output_dir = tmp_path / "models"

    train(
        str(csv_path),
        output_dir=output_dir,
        max_features=200,
        max_iter=5,
        random_state=42,
    )

    comparison = json.loads(
        (output_dir / "model_comparison.json").read_text(encoding="utf-8")
    )
    model_keys = {
        "baseline_logreg",
        "mlp_A_shallow",
        "mlp_B_medium",
        "mlp_C_deep",
    }

    assert model_keys <= comparison.keys()
    assert comparison["winner"] in {
        "mlp_A_shallow",
        "mlp_B_medium",
        "mlp_C_deep",
    }

    for model_key in model_keys:
        for split in ("train", "test"):
            metrics = comparison[model_key][split]
            assert "f1_macro" in metrics
            assert "f1_micro" in metrics
            assert "subset_accuracy" in metrics

    confusion = json.loads(
        (output_dir / "confusion_matrices.json").read_text(encoding="utf-8")
    )
    expected_test_size = 12
    assert set(confusion) == model_keys
    for model_key in model_keys:
        assert set(confusion[model_key]) == set(LABELS)
        for label in LABELS:
            cells = confusion[model_key][label]
            assert set(cells) == {"tn", "fp", "fn", "tp"}
            assert all(isinstance(value, int) and value >= 0 for value in cells.values())
            assert sum(cells.values()) == expected_test_size
