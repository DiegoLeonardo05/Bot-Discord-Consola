import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tests.runtime_isolation import apply_runtime_isolation


def _runtime_snapshot():
    runtime_dir = Path(__file__).resolve().parent.parent / "data" / "runtime"
    snapshot = {}
    for path in runtime_dir.glob("*"):
        if path.is_file():
            snapshot[path] = path.read_bytes()
    return snapshot


@pytest.fixture(autouse=True)
def isolated_runtime(tmp_path):
    before = _runtime_snapshot()
    apply_runtime_isolation(tmp_path)
    yield
    after = _runtime_snapshot()
    assert after == before, "A test wrote to data/runtime instead of isolated tmp_path"


@pytest.fixture(autouse=True)
def _isolate_ml_model(tmp_path, monkeypatch):
    """Aísla los tests de un modelo entrenado localmente.

    Los artefactos de `models/` están en `.gitignore` y el motor solo los usa
    si existen (`is_available()`). Si alguien entrena el modelo en su máquina,
    el motor empezaría a fusionar scores reales y cambiaría el resultado
    determinista que fija el golden set. Este fixture apunta el predictor a
    rutas inexistentes para que `is_available()` sea False durante las pruebas,
    sin importar si hay modelo entrenado. Los tests de integración reapuntan sus
    propias rutas (a un modelo temporal) después de este fixture, por lo que no
    se ven afectados.
    """
    from ml import predictor

    fake_dir = tmp_path / "no_models"
    monkeypatch.setattr(predictor, "VECTORIZER_PATH", fake_dir / "tfidf_vectorizer.joblib")
    monkeypatch.setattr(predictor, "CLASSIFIER_PATH", fake_dir / "toxic_classifier.joblib")
    monkeypatch.setattr(predictor, "MODEL_META_PATH", fake_dir / "model_meta.json")
    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()
    yield
    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()


@pytest.fixture
def sample_user():
    return {
        "user_id": "test_user_001",
        "username": "tester",
        "channel_id": "test_channel_001",
        "channel_name": "general",
    }


@pytest.fixture
def frozen_clock(monkeypatch):
    import datetime

    class FrozenDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.datetime(2026, 1, 1, 0, 0, 0)

    monkeypatch.setattr(datetime, "datetime", FrozenDateTime)
    yield


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: prueba end-to-end que entrena un modelo real y valida toda la cadena",
    )
