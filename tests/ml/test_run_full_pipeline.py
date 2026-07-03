import pytest

nltk = pytest.importorskip("nltk")
from ml.text_preprocessing import ensure_nltk_data

try:
    ensure_nltk_data()
    NLTK_READY = True
except Exception:
    NLTK_READY = False

from ml import predictor
from ml.run_full_pipeline import _synthetic_csv, run_pipeline


@pytest.mark.integration
def test_run_pipeline_all_links_ok(tmp_path):
    if not NLTK_READY:
        pytest.skip("NLTK data no disponible (sin red)")
    try:
        csv_path = _synthetic_csv(tmp_path / "synthetic_jigsaw.csv")
        result = run_pipeline(
            csv_path=csv_path,
            sandbox_dir=tmp_path,
            max_features=200,
            max_iter=5,
        )

        assert result == {
            "eda": True,
            "train": True,
            "predict": True,
            "analyze": True,
        }
    finally:
        predictor._load_artifacts.cache_clear()
        predictor._load_model_type.cache_clear()
