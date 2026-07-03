import pickle

import joblib
import pytest

nltk = pytest.importorskip("nltk")
from ml.text_preprocessing import (
    NltkPreprocessor,
    clean_text,
    ensure_nltk_data,
    pipeline_stages,
)

try:
    ensure_nltk_data()
except Exception:
    pytest.skip("NLTK data no disponible (sin red)", allow_module_level=True)


def test_clean_text_removes_noise_and_collapses_spaces():
    result = clean_text("HELLO @User!! visita https://x.test/a?q=1   YA...")

    assert result == "hello visita ya"


def test_stem_preprocessor_removes_spanish_and_english_stopwords():
    tokens = NltkPreprocessor("stem")("la casa is on the table")

    assert "la" not in tokens
    assert "is" not in tokens
    assert "on" not in tokens
    assert "the" not in tokens


def test_spanish_stemming_shares_root():
    processed = pipeline_stages(
        "corriendo corremos", mode="stem", stem_lang="spanish"
    )["procesado"]

    assert len(processed) == 2
    assert processed[0].startswith("corr")
    assert processed[0] == processed[1]


def test_english_stemming_shares_root():
    processed = pipeline_stages(
        "running runs", mode="stem", stem_lang="english"
    )["procesado"]

    assert processed == ["run", "run"]


def test_english_lemmatization_reduces_plural():
    tokens = NltkPreprocessor("lemma")("cats running")

    assert "cat" in tokens


def test_nltk_preprocessor_pickle_and_joblib_round_trip(tmp_path):
    original = NltkPreprocessor("stem")
    text = "Running cats are toxic"

    restored_pickle = pickle.loads(pickle.dumps(original))
    assert restored_pickle(text) == original(text)
    assert set(restored_pickle.__dict__) == {"mode", "stem_lang"}

    path = tmp_path / "preprocessor.joblib"
    joblib.dump(original, path)
    restored_joblib = joblib.load(path)
    assert restored_joblib(text) == original(text)
    assert set(restored_joblib.__dict__) == {"mode", "stem_lang"}


def test_preprocessor_handles_empty_and_none():
    assert NltkPreprocessor("stem")("") == []
    assert isinstance(NltkPreprocessor("stem")(None), list)
