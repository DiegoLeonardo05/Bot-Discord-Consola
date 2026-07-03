import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from ml.eda import NUMERIC_FEATURES, derive_numeric_features
from ml.train_jigsaw_model import LABELS
from ml.train_numeric_demo import train


def _write_numeric_csv(tmp_path: Path, rows: int = 60) -> Path:
    templates = [
        ("friendly clean message thanks", [0, 0, 0, 0, 0, 0]),
        ("calm school project discussion", [0, 0, 0, 0, 0, 0]),
        ("clean helpful neutral reply", [0, 0, 0, 0, 0, 0]),
        ("TOXIC RUDE INSULT IDIOT!!!", [1, 0, 0, 0, 1, 0]),
        ("OBSCENE TOXIC GARBAGE WORDS!!", [1, 0, 1, 0, 0, 0]),
        ("THREAT TOXIC HURT NOW!!!", [1, 0, 0, 1, 0, 0]),
        ("IDENTITY HATE TOXIC SLUR!!", [1, 0, 0, 0, 0, 1]),
        ("SEVERE TOXIC OBSCENE ATTACK!!!", [1, 1, 1, 0, 0, 0]),
        ("clean meeting notes and context", [0, 0, 0, 0, 0, 0]),
        ("INSULT OBSCENE TOXIC COMMENT!!", [1, 0, 1, 0, 1, 0]),
    ]
    records = []
    for idx in range(rows):
        text, labels = templates[idx % len(templates)]
        record = {"id": idx, "comment_text": f"{text} sample {idx}"}
        record.update(dict(zip(LABELS, labels)))
        records.append(record)

    csv_path = tmp_path / "numeric_synthetic.csv"
    pd.DataFrame(records).to_csv(csv_path, index=False)
    return csv_path


def test_es_toxico_target_logic():
    df = pd.DataFrame(
        [
            dict(zip(LABELS, [1, 0, 0, 0, 0, 0])),
            dict(zip(LABELS, [0, 0, 0, 0, 0, 0])),
            dict(zip(LABELS, [0, 0, 0, 1, 0, 0])),
        ]
    )

    y = (df[LABELS].sum(axis=1) > 0).astype(int)

    assert y.tolist() == [1, 0, 1]


def test_train_numeric_demo_generates_artifacts_and_pipeline(tmp_path):
    csv_path = _write_numeric_csv(tmp_path)
    output_dir = tmp_path / "numeric_demo"

    metrics = train(str(csv_path), output_dir=output_dir)

    assert {
        "numeric_model.joblib",
        "metrics.json",
        "confusion_matrix.json",
        "classification_report.txt",
    } == {path.name for path in output_dir.iterdir()}

    saved_metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model_type"] == "numeric_mlp_5features"
    assert saved_metrics["model_type"] == "numeric_mlp_5features"
    assert saved_metrics["features"] == NUMERIC_FEATURES

    confusion = json.loads(
        (output_dir / "confusion_matrix.json").read_text(encoding="utf-8")
    )
    assert set(confusion) == {"tn", "fp", "fn", "tp"}
    assert all(isinstance(value, int) and value >= 0 for value in confusion.values())
    assert sum(confusion.values()) == saved_metrics["test_size"]

    model = joblib.load(output_dir / "numeric_model.joblib")
    assert isinstance(model, Pipeline)
    assert list(model.named_steps) == ["scaler", "mlp"]

    source_df = pd.read_csv(csv_path)
    x = pd.DataFrame(
        [derive_numeric_features(text) for text in source_df["comment_text"]],
        columns=NUMERIC_FEATURES,
    )
    predictions = model.predict(x.head(5))
    assert set(predictions).issubset({0, 1})
