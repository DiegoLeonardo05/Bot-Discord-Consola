import json
from pathlib import Path

import pytest

from storage.paths import (
    BASE_DIR,
    DATA_DIR,
    RUNTIME_DIR,
    CONFIG_DIR,
    INCIDENTS_PATH,
    WARNINGS_PATH,
    REPORTS_PATH,
    LEARNED_LEXICON_PATH,
    CUSTOM_LEXICON_PATH,
    ensure_dirs,
)
from storage.json_store import load_json, save_json, append_jsonl, read_jsonl


def test_paths_usan_pathlib():
    assert isinstance(BASE_DIR, Path)
    assert isinstance(DATA_DIR, Path)
    assert isinstance(RUNTIME_DIR, Path)
    assert isinstance(CONFIG_DIR, Path)
    assert isinstance(INCIDENTS_PATH, Path)
    assert isinstance(WARNINGS_PATH, Path)
    assert isinstance(REPORTS_PATH, Path)
    assert isinstance(LEARNED_LEXICON_PATH, Path)
    assert isinstance(CUSTOM_LEXICON_PATH, Path)


def test_ensure_dirs_crea_directorios(tmp_path, monkeypatch):
    import storage.paths as paths_module

    test_data = tmp_path / "data"
    test_runtime = test_data / "runtime"
    test_config = test_data / "config"

    monkeypatch.setattr(paths_module, "DATA_DIR", test_data)
    monkeypatch.setattr(paths_module, "RUNTIME_DIR", test_runtime)
    monkeypatch.setattr(paths_module, "CONFIG_DIR", test_config)

    paths_module.ensure_dirs()

    assert test_runtime.exists()
    assert test_config.exists()


def test_load_json_archivo_inexistente(tmp_path):
    path = tmp_path / "no_existe.json"
    result = load_json(path, default={"empty": True})
    assert result == {"empty": True}


def test_load_json_archivo_inexistente_default_none(tmp_path):
    path = tmp_path / "no_existe.json"
    result = load_json(path, default={})
    assert result == {}


def test_save_json_crea_archivo(tmp_path):
    path = tmp_path / "test.json"
    data = {"key": "value", "number": 42}
    save_json(path, data)
    assert path.exists()


def test_save_json_es_valido(tmp_path):
    path = tmp_path / "test.json"
    data = {"key": "value"}
    save_json(path, data)
    with open(path, encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded == data


def test_save_json_es_atomico(tmp_path):
    path = tmp_path / "test.json"
    data = {"key": "value"}
    save_json(path, data)

    tmp_file = path.with_suffix(path.suffix + ".tmp")
    assert not tmp_file.exists()
    assert path.exists()


def test_save_json_utf8(tmp_path):
    path = tmp_path / "test_utf8.json"
    data = {"texto": "niño 🌮 cállate ñ"}
    save_json(path, data)
    loaded = load_json(path)
    assert loaded["texto"] == "niño 🌮 cállate ñ"


def test_save_json_preserva_acentos(tmp_path):
    path = tmp_path / "test_acentos.json"
    data = {"mensaje": "cállate pendejo"}
    save_json(path, data)

    with open(path, encoding="utf-8") as f:
        content = f.read()
    assert "cállate" in content


def test_append_jsonl_agrega_linea(tmp_path):
    path = tmp_path / "test.jsonl"
    append_jsonl(path, {"id": 1, "text": "hola"})
    append_jsonl(path, {"id": 2, "text": "mundo"})

    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    assert len(lines) == 2


def test_append_jsonl_termina_con_newline(tmp_path):
    path = tmp_path / "test.jsonl"
    append_jsonl(path, {"id": 1})

    with open(path, encoding="utf-8") as f:
        content = f.read()
    assert content.endswith("\n")


def test_read_jsonl_lee_todos(tmp_path):
    path = tmp_path / "test.jsonl"
    append_jsonl(path, {"id": 1})
    append_jsonl(path, {"id": 2})
    append_jsonl(path, {"id": 3})

    items = read_jsonl(path)
    assert len(items) == 3
    assert items[0]["id"] == 1
    assert items[2]["id"] == 3


def test_read_jsonl_archivo_inexistente(tmp_path):
    path = tmp_path / "no_existe.jsonl"
    items = read_jsonl(path)
    assert items == []


def test_read_jsonl_ignora_lineas_vacias(tmp_path):
    path = tmp_path / "test.jsonl"
    append_jsonl(path, {"id": 1})

    with open(path, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write("   \n")

    append_jsonl(path, {"id": 2})

    items = read_jsonl(path)
    assert len(items) == 2


def test_jsonl_cada_linea_es_json_valido(tmp_path):
    path = tmp_path / "test.jsonl"
    append_jsonl(path, {"id": 1, "text": "hola"})
    append_jsonl(path, {"id": 2, "text": "mundo"})

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parsed = json.loads(line)
                assert isinstance(parsed, dict)


def test_paths_son_relativas_a_base_dir():
    assert DATA_DIR.is_relative_to(BASE_DIR)
    assert RUNTIME_DIR.is_relative_to(BASE_DIR)
    assert CONFIG_DIR.is_relative_to(BASE_DIR)


def test_incidents_jsonl_cada_linea_es_json_valido(sample_user):
    from core import analyzer
    from core.analyzer import analyze_message

    analyze_message(
        text="eres un pendejo",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )

    incidents_path = analyzer.INCIDENTS_PATH
    assert incidents_path.exists()

    with open(incidents_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                parsed = json.loads(line)
                assert isinstance(parsed, dict)
                assert "timestamp" in parsed
                assert "user_id" in parsed


def test_read_jsonl_falla_si_linea_corrupta(tmp_path):
    path = tmp_path / "corrupto.jsonl"
    path.write_text('{"ok": true}\n{no es json}\n', encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        read_jsonl(path)
