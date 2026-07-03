import pytest
import tempfile
from pathlib import Path

from ml.train_jigsaw_model import load_and_clean, validate_columns, LABELS


def _write_csv(tmp_path: Path, name: str, content: str) -> str:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return str(p)


class TestCSVValidation:
    def test_missing_columns_raises(self, tmp_path):
        csv_path = _write_csv(tmp_path, "bad.csv", "id,comment_text\n1,hello\n")
        with pytest.raises(ValueError, match="missing required columns"):
            load_and_clean(csv_path)

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            load_and_clean("/nonexistent/path.csv")

    def test_empty_comment_text_cleaned(self, tmp_path):
        header = "id,comment_text," + ",".join(LABELS)
        rows = "1,," + ",".join(["0"] * 6)
        csv_path = _write_csv(tmp_path, "empty.csv", f"{header}\n{rows}\n")
        with pytest.raises(ValueError, match="no valid rows"):
            load_and_clean(csv_path)

    def test_null_comment_text_cleaned(self, tmp_path):
        header = "id,comment_text," + ",".join(LABELS)
        rows = "1,," + ",".join(["0"] * 6)
        csv_path = _write_csv(tmp_path, "null.csv", f"{header}\n{rows}\n")
        with pytest.raises(ValueError, match="no valid rows"):
            load_and_clean(csv_path)

    def test_validate_columns_missing(self):
        import pandas as pd
        df = pd.DataFrame({"id": [1], "comment_text": ["hi"]})
        with pytest.raises(ValueError, match="missing required columns"):
            validate_columns(df)

    def test_validate_columns_ok(self):
        import pandas as pd
        data = {"id": [1], "comment_text": ["hi"]}
        for label in LABELS:
            data[label] = [0]
        df = pd.DataFrame(data)
        validate_columns(df)
