import hashlib
from pathlib import Path

import pytest

from storage.paths import BASE_DIR


CORE_DIR = BASE_DIR / "core"
STORAGE_DIR = BASE_DIR / "storage"


def get_file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_expected_hashes():
    """Hashes esperados de los archivos del motor (generados después de SPEC_05)."""
    return {
        "core/__init__.py": None,
        "core/models.py": None,
        "core/nlp.py": None,
        "core/classifier.py": None,
        "core/risk.py": None,
        "core/analyzer.py": None,
        "storage/__init__.py": None,
        "storage/paths.py": None,
        "storage/json_store.py": None,
    }


def test_core_files_exist():
    core_files = [
        CORE_DIR / "__init__.py",
        CORE_DIR / "models.py",
        CORE_DIR / "nlp.py",
        CORE_DIR / "classifier.py",
        CORE_DIR / "risk.py",
        CORE_DIR / "analyzer.py",
    ]
    for f in core_files:
        assert f.exists(), f"Archivo faltante: {f}"


def test_storage_files_exist():
    storage_files = [
        STORAGE_DIR / "__init__.py",
        STORAGE_DIR / "paths.py",
        STORAGE_DIR / "json_store.py",
    ]
    for f in storage_files:
        assert f.exists(), f"Archivo faltante: {f}"


def test_core_files_are_valid_python():
    import ast

    for py_file in CORE_DIR.rglob("*.py"):
        if "__pycache__" in str(py_file):
            continue
        content = py_file.read_text(encoding="utf-8")
        try:
            ast.parse(content)
        except SyntaxError as e:
            pytest.fail(f"Syntax error in {py_file}: {e}")


def test_storage_files_are_valid_python():
    import ast

    for py_file in STORAGE_DIR.rglob("*.py"):
        if "__pycache__" in str(py_file):
            continue
        content = py_file.read_text(encoding="utf-8")
        try:
            ast.parse(content)
        except SyntaxError as e:
            pytest.fail(f"Syntax error in {py_file}: {e}")


def test_core_constants_preserved():
    from core.risk import (
        UMBRAL_TOXICO,
        UMBRAL_REVISION,
        UMBRAL_CRITICO,
        UMBRAL_ADVERTENCIA_MIN,
        UMBRAL_ADVERTENCIA_MAX,
        MAX_ADVERTENCIAS,
    )
    from core.classifier import UMBRAL_APRENDIZAJE_FREQ, UMBRAL_APRENDIZAJE_SCORE

    assert UMBRAL_TOXICO == 0.50
    assert UMBRAL_REVISION == 0.70
    assert UMBRAL_CRITICO == 0.90
    assert UMBRAL_ADVERTENCIA_MIN == 0.30
    assert UMBRAL_ADVERTENCIA_MAX == 0.50
    assert MAX_ADVERTENCIAS == 3
    assert UMBRAL_APRENDIZAJE_FREQ == 3
    assert UMBRAL_APRENDIZAJE_SCORE == 0.50


def test_core_levels_preserved():
    from core.risk import ETIQUETAS_RIESGO

    expected = {"NULO", "ADVERTENCIA", "BAJO", "MEDIO", "ALTO", "CRÍTICO"}
    assert set(ETIQUETAS_RIESGO.keys()) == expected


def test_core_categories_preserved():
    from core.classifier import CATEGORIAS

    expected = {"toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"}
    assert set(CATEGORIAS) == expected
