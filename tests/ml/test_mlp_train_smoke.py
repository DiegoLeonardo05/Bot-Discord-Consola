import json
from pathlib import Path

import pandas as pd
import pytest

nltk = pytest.importorskip("nltk")
from ml.text_preprocessing import ensure_nltk_data

try:
    ensure_nltk_data()
except Exception:
    pytest.skip("NLTK data no disponible (sin red)", allow_module_level=True)

from ml.train_jigsaw_model import LABELS
from ml.train_mlp_model import train


def write_synthetic_jigsaw_csv(tmp_path: Path, rows: int = 60) -> Path:
    records = []
    templates = [
        ("friendly clean message thanks", [0, 0, 0, 0, 0, 0]),
        ("you are toxic rude insult idiot", [1, 0, 0, 0, 1, 0]),
        ("obscene toxic garbage words", [1, 0, 1, 0, 0, 0]),
        ("severe toxic obscene attack", [1, 1, 1, 0, 0, 0]),
        ("threat toxic hurt now", [1, 0, 0, 1, 0, 0]),
        ("identity hate toxic slur", [1, 0, 0, 0, 0, 1]),
        ("calm school project discussion", [0, 0, 0, 0, 0, 0]),
        ("insult obscene toxic comment", [1, 0, 1, 0, 1, 0]),
        ("threat identity hate toxic", [1, 0, 0, 1, 0, 1]),
        ("clean helpful neutral reply", [0, 0, 0, 0, 0, 0]),
    ]
    for idx in range(rows):
        text, labels = templates[idx % len(templates)]
        record = {"id": idx, "comment_text": f"{text} sample {idx % 3}"}
        record.update(dict(zip(LABELS, labels)))
        records.append(record)

    csv_path = tmp_path / "synthetic_jigsaw.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return csv_path


def test_mlp_train_smoke(tmp_path):
    csv_path = write_synthetic_jigsaw_csv(tmp_path)
    output_dir = tmp_path / "models"

    result = train(
        str(csv_path),
        output_dir=output_dir,
        max_features=200,
        max_iter=5,
        random_state=42,
    )

    assert result["winner_key"].startswith("mlp_")

    expected_files = {
        "toxic_classifier.joblib",
        "tfidf_vectorizer.joblib",
        "model_meta.json",
        "model_comparison.json",
        "confusion_matrices.json",
        "classification_report.txt",
    }
    assert expected_files == {path.name for path in output_dir.iterdir()}

    meta = json.loads((output_dir / "model_meta.json").read_text(encoding="utf-8"))
    assert meta["model_type"] == "tfidf_mlp_jigsaw"
    assert meta["nlp_pipeline"] == "nltk"
    assert meta["nlp_mode"] == "stem"
