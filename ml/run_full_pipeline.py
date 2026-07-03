import argparse
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from ml.train_jigsaw_model import LABELS


def _synthetic_csv(path: Path, rows: int = 60) -> Path:
    templates = [
        ("friendly clean message thanks", [0, 0, 0, 0, 0, 0]),
        ("you are toxic rude insult idiot", [1, 0, 0, 0, 1, 0]),
        ("obscene toxic garbage words", [1, 0, 1, 0, 0, 0]),
        ("severe toxic obscene attack", [1, 1, 1, 0, 0, 0]),
        ("threat toxic hurt now", [1, 0, 0, 1, 0, 0]),
        ("identity hate toxic slur", [1, 0, 0, 0, 0, 1]),
        ("calm school project discussion", [0, 0, 0, 0, 0, 0]),
        ("insult obscene toxic comment", [1, 0, 1, 0, 1, 0]),
        ("threat identity hate toxic", [1, 0, 0, 1, 0, 1]),
        ("clean helpful neutral reply", [0, 0, 0, 0, 0, 0]),
    ]
    records = []
    for idx in range(rows):
        text, labels = templates[idx % len(templates)]
        record = {"id": idx, "comment_text": f"{text} sample {idx % 3}"}
        record.update(dict(zip(LABELS, labels)))
        records.append(record)

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)
    return path


def _ok(link: str, message: str = "") -> None:
    suffix = f" {message}" if message else ""
    print(f"[ok] {link}{suffix}")


def _fail(link: str, exc: Exception) -> None:
    print(f"[FAIL] {link}: {exc}")


def _clear_predictor_caches(predictor: Any) -> None:
    predictor._load_artifacts.cache_clear()
    predictor._load_model_type.cache_clear()


def _point_predictor_to_models(predictor: Any, models_dir: Path) -> dict[str, Path]:
    original = {
        "VECTORIZER_PATH": predictor.VECTORIZER_PATH,
        "CLASSIFIER_PATH": predictor.CLASSIFIER_PATH,
        "MODEL_META_PATH": predictor.MODEL_META_PATH,
    }
    predictor.VECTORIZER_PATH = models_dir / "tfidf_vectorizer.joblib"
    predictor.CLASSIFIER_PATH = models_dir / "toxic_classifier.joblib"
    predictor.MODEL_META_PATH = models_dir / "model_meta.json"
    _clear_predictor_caches(predictor)
    return original


def _restore_predictor_paths(predictor: Any, original: dict[str, Path]) -> None:
    predictor.VECTORIZER_PATH = original["VECTORIZER_PATH"]
    predictor.CLASSIFIER_PATH = original["CLASSIFIER_PATH"]
    predictor.MODEL_META_PATH = original["MODEL_META_PATH"]
    _clear_predictor_caches(predictor)


def run_pipeline(
    csv_path: str | Path | None,
    sandbox_dir: str | Path,
    nlp_mode: str = "stem",
    max_features: int = 200,
    max_iter: int = 5,
) -> dict[str, bool]:
    sandbox = Path(sandbox_dir)
    sandbox.mkdir(parents=True, exist_ok=True)
    csv = Path(csv_path) if csv_path else _synthetic_csv(sandbox / "synthetic_jigsaw.csv")
    results = {"eda": False, "train": False, "predict": False, "analyze": False}
    models_dir = sandbox / "models"

    try:
        from ml.eda import run_eda

        report = run_eda(str(csv), output_dir=sandbox / "eda")
        results["eda"] = all(key in report for key in ("n_rows", "label_balance", "train_size"))
        if not results["eda"]:
            raise RuntimeError("reporte EDA incompleto")
        _ok("EDA")
    except Exception as exc:
        _fail("EDA", exc)

    try:
        from ml.train_mlp_model import train

        trained = train(
            str(csv),
            output_dir=models_dir,
            max_features=max_features,
            max_iter=max_iter,
            nlp_mode=nlp_mode,
        )
        expected = {
            "tfidf_vectorizer.joblib",
            "toxic_classifier.joblib",
            "model_meta.json",
        }
        results["train"] = trained["winner_key"].startswith("mlp_") and all(
            (models_dir / name).exists() for name in expected
        )
        if not results["train"]:
            raise RuntimeError("artefactos de entrenamiento incompletos")
        _ok("train", trained["winner_key"])
    except LookupError as exc:
        _fail("train", exc)
        print("ERROR: faltan corpora NLTK. Ejecuta: python -m ml.text_preprocessing --setup")
    except Exception as exc:
        _fail("train", exc)

    predictor_original = None
    try:
        from ml import predictor

        predictor_original = _point_predictor_to_models(predictor, models_dir)
        scores = predictor.predict_toxicity_scores("you are an idiot")
        results["predict"] = (
            predictor.is_available()
            and scores.get("model_available") is True
            and scores.get("model_type") == "tfidf_mlp_jigsaw"
        )
        if not results["predict"]:
            raise RuntimeError("predictor no cargo el modelo temporal")
        _ok("predict")
    except Exception as exc:
        _fail("predict", exc)

    try:
        from core.analyzer import ModerationResult, analyze_message
        from ml import predictor
        from tests.runtime_isolation import isolated_runtime_context

        if not predictor.is_available():
            raise RuntimeError("predictor no disponible para analyze")
        with isolated_runtime_context():
            result = analyze_message(
                "you are an idiot",
                "u1",
                "tester",
                "c1",
                "general",
            )
        results["analyze"] = isinstance(result, ModerationResult) and bool(result.scores)
        if not results["analyze"]:
            raise RuntimeError("analyze no devolvio ModerationResult valido")
        _ok("analyze")
    except Exception as exc:
        _fail("analyze", exc)
    finally:
        if predictor_original is not None:
            from ml import predictor

            _restore_predictor_paths(predictor, predictor_original)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA -> train -> predict -> analyze")
    parser.add_argument("--csv", type=str, default=None)
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--nlp-mode", choices=["stem", "lemma"], default="stem")
    parser.add_argument("--max-features", type=int, default=200)
    parser.add_argument("--max-iter", type=int, default=5)
    args = parser.parse_args()

    sandbox = Path(tempfile.mkdtemp(prefix="ml_pipeline_"))
    try:
        results = run_pipeline(
            csv_path=args.csv,
            sandbox_dir=sandbox,
            nlp_mode=args.nlp_mode,
            max_features=args.max_features,
            max_iter=args.max_iter,
        )
        print("\nPipeline links:")
        for link, ok in results.items():
            print(f"{link:<8} {'[ok]' if ok else '[FAIL]'}")
        success = all(results.values())
        print("PIPELINE OK" if success else "PIPELINE CON FALLOS")
        if args.keep:
            print(f"Sandbox conservado: {sandbox}")
        sys.exit(0 if success else 1)
    finally:
        if not args.keep:
            shutil.rmtree(sandbox, ignore_errors=True)


if __name__ == "__main__":
    main()
