import re
from pathlib import Path

import pytest

from storage.paths import BASE_DIR


BOT_DIR = BASE_DIR / "bot"


def get_python_files(directory: Path):
    return list(directory.rglob("*.py"))


def test_no_database_dependencies_in_bot():
    db_keywords = [
        "sqlite", "sqlite3", "sqlalchemy", "psycopg", "pymongo",
        "mysql", "mongodb", "mongo", "redis"
    ]

    for py_file in get_python_files(BOT_DIR):
        if "__pycache__" in str(py_file):
            continue
        content = py_file.read_text(encoding="utf-8")
        for keyword in db_keywords:
            pattern = rf"^\s*(import|from)\s+.*{keyword}"
            if re.search(pattern, content, re.MULTILINE | re.IGNORECASE):
                pytest.fail(f"Database dependency found: {keyword} in {py_file}")


def test_bot_does_not_modify_core():
    core_dir = BASE_DIR / "core"
    for py_file in get_python_files(BOT_DIR):
        if "__pycache__" in str(py_file):
            continue
        content = py_file.read_text(encoding="utf-8")

        if re.search(r"^\s*from\s+core\.\w+\s+import.*\b(write|save|update|delete|modify)\b", content, re.MULTILINE):
            pytest.fail(f"Bot appears to modify core: {py_file}")


def test_bot_uses_pathlib():
    for py_file in get_python_files(BOT_DIR):
        if "__pycache__" in str(py_file):
            continue
        content = py_file.read_text(encoding="utf-8")

        if "os.path.join" in content:
            pytest.fail(f"os.path.join found in {py_file}")
