import json
from pathlib import Path

import pandas as pd

from ml.eda import derive_numeric_features, run_eda
from ml.train_jigsaw_model import LABELS


def _write_eda_csv(tmp_path: Path) -> Path:
    rows = [
        ("1", "HOLA mundo!!", [1, 0, 0, 0, 0, 0]),
        ("2", "clean friendly text", [0, 0, 0, 0, 0, 0]),
        ("3", "toxic insult here", [1, 0, 0, 0, 1, 0]),
        ("4", "obscene toxic text", [1, 0, 1, 0, 0, 0]),
        ("5", "threat text now", [1, 0, 0, 1, 0, 0]),
        ("6", "identity hate text", [0, 0, 0, 0, 0, 1]),
        ("7", "severe toxic text", [1, 1, 0, 0, 0, 0]),
        ("8", "another clean row", [0, 0, 0, 0, 0, 0]),
        ("9", "mixed insult obscene", [0, 0, 1, 0, 1, 0]),
        ("10", "duplicate text", [0, 0, 0, 0, 0, 0]),
        ("10", "duplicate text", [0, 0, 0, 0, 0, 0]),
        ("11", None, [0, 0, 0, 0, 0, 0]),
        ("12", "   ", [0, 0, 0, 0, 0, 0]),
    ]
    records = []
    for row_id, text, labels in rows:
        record = {"id": row_id, "comment_text": text}
        record.update(dict(zip(LABELS, labels)))
        records.append(record)

    path = tmp_path / "eda_synthetic.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def test_run_eda_generates_report_and_artifacts(tmp_path):
    csv_path = _write_eda_csv(tmp_path)
    output_dir = tmp_path / "eda"

    report = run_eda(str(csv_path), output_dir=output_dir)

    expected_keys = {
        "n_rows",
        "n_cols",
        "nulls",
        "empty_comment",
        "duplicates",
        "label_balance",
        "cooccurrence",
        "numeric_features_stats",
        "n_outliers_longitud",
        "train_size",
        "test_size",
        "representatividad",
    }
    assert expected_keys <= report.keys()

    assert {
        "eda_report.json",
        "label_balance.csv",
        "numeric_features_stats.csv",
        "label_cooccurrence.csv",
        "eda_summary.txt",
    } == {path.name for path in output_dir.iterdir()}

    loaded = json.loads((output_dir / "eda_report.json").read_text(encoding="utf-8"))
    assert loaded["n_rows"] == 13
    assert report["nulls"]["comment_text"] == 1
    assert report["empty_comment"] == 1
    assert report["duplicates"]["full_rows"] == 1
    assert report["duplicates"]["comment_text"] == 1
    assert report["rows_removed_by_cleaning"] == 2
    assert report["train_size"] + report["test_size"] == 11


def test_known_numeric_features():
    features = derive_numeric_features("HOLA mundo!!")

    assert features["len_chars"] == 12
    assert features["n_palabras"] == 2
    assert features["n_mayusculas"] == 4
    assert features["n_signos"] == 2
    assert features["ratio_mayus"] == 4 / 9


def test_label_balance_and_cooccurrence_are_consistent(tmp_path):
    report = run_eda(str(_write_eda_csv(tmp_path)), output_dir=tmp_path / "eda")

    for label in LABELS:
        values = report["label_balance"][label]
        assert isinstance(values["positivos"], int)
        assert values["positivos"] >= 0
        assert 0 <= values["proporcion"] <= 1

    cooccurrence = report["cooccurrence"]
    for label in LABELS:
        assert cooccurrence[label][label] == report["label_balance"][label]["positivos"]
        for other in LABELS:
            assert cooccurrence[label][other] == cooccurrence[other][label]
