from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def apply_runtime_isolation(base_dir: Path) -> None:
    from core import analyzer, classifier
    import storage.paths as paths
    from storage.json_store import load_json
    from storage.paths import BASE_DIR

    runtime_dir = base_dir / "runtime"
    config_dir = base_dir / "config"

    paths.DATA_DIR = base_dir / "data"
    paths.RUNTIME_DIR = runtime_dir
    paths.CONFIG_DIR = config_dir
    paths.INCIDENTS_PATH = runtime_dir / "incidents.jsonl"
    paths.WARNINGS_PATH = runtime_dir / "advertencias_usuarios.json"
    paths.REPORTS_PATH = runtime_dir / "reportes_pendientes.json"
    paths.LEARNED_LEXICON_PATH = runtime_dir / "vocabulario_aprendido.json"
    paths.CUSTOM_LEXICON_PATH = config_dir / "lexico_personalizado.json"

    analyzer.INCIDENTS_PATH = runtime_dir / "incidents.jsonl"
    analyzer.WARNINGS_PATH = runtime_dir / "advertencias_usuarios.json"
    classifier.LEARNED_LEXICON_PATH = runtime_dir / "vocabulario_aprendido.json"
    classifier.CUSTOM_LEXICON_PATH = config_dir / "lexico_personalizado.json"

    classifier.LEXICO_PLANO.clear()
    classifier._construir_indice_plano()

    seed_learned = load_json(
        BASE_DIR / "data" / "runtime" / "vocabulario_aprendido.json",
        {},
    )
    analyzer.aprendizaje.candidatos.clear()
    analyzer.aprendizaje.vocabulario_aprendido = seed_learned
    for tok, datos in seed_learned.items():
        classifier.LEXICO_PLANO[tok] = (tok, datos)

    analyzer.gestor_advertencias.advertencias = {}
    analyzer.gestor_lexico.lexico_personal = {}
    analyzer.gestor_lexico.palabras_suspendidas = set()


@contextmanager
def isolated_runtime_context():
    from core import analyzer, classifier
    import storage.paths as paths

    original_paths = {
        "paths.DATA_DIR": paths.DATA_DIR,
        "paths.RUNTIME_DIR": paths.RUNTIME_DIR,
        "paths.CONFIG_DIR": paths.CONFIG_DIR,
        "paths.INCIDENTS_PATH": paths.INCIDENTS_PATH,
        "paths.WARNINGS_PATH": paths.WARNINGS_PATH,
        "paths.REPORTS_PATH": paths.REPORTS_PATH,
        "paths.LEARNED_LEXICON_PATH": paths.LEARNED_LEXICON_PATH,
        "paths.CUSTOM_LEXICON_PATH": paths.CUSTOM_LEXICON_PATH,
        "analyzer.INCIDENTS_PATH": analyzer.INCIDENTS_PATH,
        "analyzer.WARNINGS_PATH": analyzer.WARNINGS_PATH,
        "classifier.LEARNED_LEXICON_PATH": classifier.LEARNED_LEXICON_PATH,
        "classifier.CUSTOM_LEXICON_PATH": classifier.CUSTOM_LEXICON_PATH,
    }

    with TemporaryDirectory() as tmp:
        apply_runtime_isolation(Path(tmp))
        try:
            yield
        finally:
            paths.DATA_DIR = original_paths["paths.DATA_DIR"]
            paths.RUNTIME_DIR = original_paths["paths.RUNTIME_DIR"]
            paths.CONFIG_DIR = original_paths["paths.CONFIG_DIR"]
            paths.INCIDENTS_PATH = original_paths["paths.INCIDENTS_PATH"]
            paths.WARNINGS_PATH = original_paths["paths.WARNINGS_PATH"]
            paths.REPORTS_PATH = original_paths["paths.REPORTS_PATH"]
            paths.LEARNED_LEXICON_PATH = original_paths["paths.LEARNED_LEXICON_PATH"]
            paths.CUSTOM_LEXICON_PATH = original_paths["paths.CUSTOM_LEXICON_PATH"]
            analyzer.INCIDENTS_PATH = original_paths["analyzer.INCIDENTS_PATH"]
            analyzer.WARNINGS_PATH = original_paths["analyzer.WARNINGS_PATH"]
            classifier.LEARNED_LEXICON_PATH = original_paths["classifier.LEARNED_LEXICON_PATH"]
            classifier.CUSTOM_LEXICON_PATH = original_paths["classifier.CUSTOM_LEXICON_PATH"]
