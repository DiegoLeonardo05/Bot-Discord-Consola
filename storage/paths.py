from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RUNTIME_DIR = DATA_DIR / "runtime"
CONFIG_DIR = DATA_DIR / "config"

INCIDENTS_PATH = RUNTIME_DIR / "incidents.jsonl"
WARNINGS_PATH = RUNTIME_DIR / "advertencias_usuarios.json"
REPORTS_PATH = RUNTIME_DIR / "reportes_pendientes.json"
LEARNED_LEXICON_PATH = RUNTIME_DIR / "vocabulario_aprendido.json"
CUSTOM_LEXICON_PATH = CONFIG_DIR / "lexico_personalizado.json"


def ensure_dirs() -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
