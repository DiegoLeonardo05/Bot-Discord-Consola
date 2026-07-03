import ast
import re
from pathlib import Path

import pytest

from storage.paths import BASE_DIR


CORE_DIR = BASE_DIR / "core"
STORAGE_DIR = BASE_DIR / "storage"
APP_DIR = BASE_DIR / "app"

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "env",
    "__pycache__",
    ".pytest_cache",
    ".git",
    ".idea",
    ".vscode",
    "site-packages",
}

IMPLEMENTATION_FILES = [
    *CORE_DIR.rglob("*.py"),
    *STORAGE_DIR.rglob("*.py"),
    *APP_DIR.rglob("*.py"),
    BASE_DIR / "simulacion_sistema_hibrido.py",
]


def get_python_files(directory: Path):
    return [
        path
        for path in directory.rglob("*.py")
        if not any(part in EXCLUDED_DIRS for part in path.parts)
    ]


def test_no_database_dependencies():
    db_keywords = [
        "sqlite", "sqlite3", "sqlalchemy", "psycopg", "pymongo",
        "mysql", "mongodb", "mongo", "redis"
    ]

    for py_file in get_python_files(BASE_DIR):
        content = py_file.read_text(encoding="utf-8")
        for keyword in db_keywords:
            pattern = rf"^\s*(import|from)\s+.*{keyword}"
            if re.search(pattern, content, re.MULTILINE | re.IGNORECASE):
                pytest.fail(f"Database dependency found: {keyword} in {py_file}")


def test_no_database_artifacts():
    forbidden_suffixes = {".db", ".sqlite", ".sqlite3", ".mdb"}
    for path in BASE_DIR.rglob("*"):
        if any(part in EXCLUDED_DIRS for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in forbidden_suffixes:
            pytest.fail(f"Database artifact found: {path}")


def test_core_no_usa_print():
    for py_file in get_python_files(CORE_DIR):
        content = py_file.read_text(encoding="utf-8")
        tree = ast.parse(content)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "print":
                    pytest.fail(f"print() found in {py_file} at line {node.lineno}")


def test_core_no_usa_input():
    for py_file in get_python_files(CORE_DIR):
        content = py_file.read_text(encoding="utf-8")
        tree = ast.parse(content)

        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "input":
                    pytest.fail(f"input() found in {py_file} at line {node.lineno}")


def test_core_no_importa_discord():
    for py_file in get_python_files(CORE_DIR):
        content = py_file.read_text(encoding="utf-8")

        if re.search(r"^\s*(import|from)\s+discord", content, re.MULTILINE):
            pytest.fail(f"discord import found in {py_file}")


def test_no_discord_or_streamlit_implemented_yet():
    forbidden = {"discord", "streamlit"}

    for py_file in IMPLEMENTATION_FILES:
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = {alias.name.split(".", 1)[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported = {node.module.split(".", 1)[0]}
            else:
                continue

            blocked = forbidden & imported
            if blocked:
                pytest.fail(f"{blocked} import found in {py_file}")


def test_storage_no_importa_dominio():
    for py_file in get_python_files(STORAGE_DIR):
        content = py_file.read_text(encoding="utf-8")

        if re.search(r"^\s*(import|from)\s+core", content, re.MULTILINE):
            pytest.fail(f"core import found in {py_file} (storage should not import core)")


def test_solo_pathlib_para_rutas():
    for directory in [CORE_DIR, STORAGE_DIR]:
        for py_file in get_python_files(directory):
            content = py_file.read_text(encoding="utf-8")

            if "os.path.join" in content:
                pytest.fail(f"os.path.join found in {py_file}")


def test_archivos_persistentes_son_csv_json_jsonl():
    paths_file = STORAGE_DIR / "paths.py"
    content = paths_file.read_text(encoding="utf-8")

    path_assignments = re.findall(r'\w+_PATH\s*=\s*.*?["\']([^"\']+)["\']', content)
    for path_str in path_assignments:
        if not path_str.endswith((".json", ".jsonl", ".csv")):
            pytest.fail(f"Path does not end with .json/.jsonl/.csv: {path_str}")


def test_constantes_no_alteradas():
    from core.risk import (
        UMBRAL_TOXICO,
        UMBRAL_REVISION,
        UMBRAL_CRITICO,
        UMBRAL_ADVERTENCIA_MIN,
        UMBRAL_ADVERTENCIA_MAX,
        MAX_ADVERTENCIAS,
    )
    from core.classifier import (
        UMBRAL_APRENDIZAJE_FREQ,
        UMBRAL_APRENDIZAJE_SCORE,
    )

    assert UMBRAL_TOXICO == 0.50
    assert UMBRAL_REVISION == 0.70
    assert UMBRAL_CRITICO == 0.90
    assert UMBRAL_ADVERTENCIA_MIN == 0.30
    assert UMBRAL_ADVERTENCIA_MAX == 0.50
    assert MAX_ADVERTENCIAS == 3
    assert UMBRAL_APRENDIZAJE_FREQ == 3
    assert UMBRAL_APRENDIZAJE_SCORE == 0.50


def test_niveles_de_severidad_no_alterados():
    from core.risk import ETIQUETAS_RIESGO

    niveles_esperados = {"NULO", "ADVERTENCIA", "BAJO", "MEDIO", "ALTO", "CRÍTICO"}
    niveles_actuales = set(ETIQUETAS_RIESGO.keys())

    assert niveles_actuales == niveles_esperados, (
        f"Niveles alterados.\n"
        f"Esperados: {niveles_esperados}\n"
        f"Actuales:  {niveles_actuales}"
    )


def test_categorias_jigsaw_no_alteradas():
    from core.classifier import CATEGORIAS

    categorias_esperadas = {
        "toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"
    }
    categorias_actuales = set(CATEGORIAS)

    assert categorias_actuales == categorias_esperadas, (
        f"Categorías Jigsaw alteradas.\n"
        f"Esperadas: {categorias_esperadas}\n"
        f"Actuales:  {categorias_actuales}"
    )


def test_niveles_no_sustituidos_por_ingles():
    risk_file = CORE_DIR / "risk.py"
    content = risk_file.read_text(encoding="utf-8")

    english_levels_in_context = []
    for line_num, line in enumerate(content.splitlines(), 1):
        line_stripped = line.strip()

        if line_stripped.startswith("#") or line_stripped.startswith('"""') or line_stripped.startswith("'''"):
            continue

        if re.search(r'\b(none|low|medium|high|critical)\b', line_stripped, re.IGNORECASE):
            if "ETIQUETAS_RIESGO" in line or "nivel" in line.lower():
                english_levels_in_context.append((line_num, line_stripped))

    if english_levels_in_context:
        details = "\n".join(f"  Line {n}: {l}" for n, l in english_levels_in_context)
        pytest.fail(f"English levels found in risk context:\n{details}")
