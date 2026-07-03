import json

import joblib
import pytest

nltk = pytest.importorskip("nltk")
from ml.text_preprocessing import NltkPreprocessor, ensure_nltk_data

try:
    ensure_nltk_data()
except Exception:
    pytest.skip("NLTK data no disponible (sin red)", allow_module_level=True)

from ml.train_mlp_model import train
from tests.ml.test_mlp_train_smoke import write_synthetic_jigsaw_csv


def test_mlp_vectorizer_uses_nltk_preprocessor(tmp_path):
    csv_path = write_synthetic_jigsaw_csv(tmp_path)
    output_dir = tmp_path / "models"

    train(
        str(csv_path),
        output_dir=output_dir,
        max_features=200,
        max_iter=5,
        random_state=42,
    )

    vectorizer = joblib.load(output_dir / "tfidf_vectorizer.joblib")
    assert isinstance(vectorizer.tokenizer, NltkPreprocessor)
    assert vectorizer.tokenizer.mode == "stem"

    meta = json.loads((output_dir / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["nlp_pipeline"] == "nltk"
    assert meta["nlp_mode"] == "stem"

    vector = vectorizer.transform(["you are an idiot"])
    assert vector.nnz >= 1
