import json
import logging
import sys
from functools import lru_cache
from typing import Dict

from ml.paths import VECTORIZER_PATH, CLASSIFIER_PATH, MODEL_META_PATH

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

MAX_INPUT_CHARS = 5000
DEFAULT_MODEL_TYPE = "tfidf_mlp_jigsaw"
logger = logging.getLogger(__name__)

_EMPTY_RESULT: Dict = {
    "toxic": 0.0,
    "severe_toxic": 0.0,
    "obscene": 0.0,
    "threat": 0.0,
    "insult": 0.0,
    "identity_hate": 0.0,
    "model_available": False,
    "model_type": DEFAULT_MODEL_TYPE,
}


@lru_cache(maxsize=1)
def _load_artifacts():
    # Carga diferida + caché: lee los artefactos una vez en la primera llamada
    # y reutiliza la misma pareja vectorizer/classifier en llamadas posteriores.
    import joblib

    if not VECTORIZER_PATH.exists() or not CLASSIFIER_PATH.exists():
        return None, None
    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    return vectorizer, classifier


def is_available() -> bool:
    try:
        vectorizer, classifier = _load_artifacts()
        return vectorizer is not None and classifier is not None
    except Exception as exc:
        logger.warning(
            "ml.predictor: fallo verificando disponibilidad del modelo ML: %s",
            exc,
            exc_info=True,
        )
        return False


@lru_cache(maxsize=1)
def _load_model_type() -> str:
    try:
        if MODEL_META_PATH.exists():
            meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
            model_type = meta.get("model_type")
            if isinstance(model_type, str) and model_type:
                return model_type
    except Exception as exc:
        logger.warning(
            "ml.predictor: fallo cargando metadata del modelo ML: %s",
            exc,
            exc_info=True,
        )
    return DEFAULT_MODEL_TYPE


def predict_toxicity_scores(text: str) -> Dict:
    try:
        vectorizer, classifier = _load_artifacts()
        if vectorizer is None or classifier is None:
            return dict(_EMPTY_RESULT)

        safe_text = str(text) if text is not None else ""
        safe_text = safe_text[:MAX_INPUT_CHARS]

        vec = vectorizer.transform([safe_text])
        probs = classifier.predict_proba(vec)

        scores: Dict = {}
        for i, label in enumerate(LABELS):
            if hasattr(probs, "__getitem__"):
                if isinstance(probs, list):
                    col = probs[i]
                else:
                    col = probs[:, i] if probs.ndim > 1 else probs
            else:
                col = probs

            if hasattr(col, "shape") and len(col.shape) > 1 and col.shape[1] > 1:
                val = float(col[0, 1])
            elif hasattr(col, "__getitem__"):
                val = float(col[1]) if len(col) > 1 else float(col[0])
            else:
                val = float(col)

            scores[label] = round(max(0.0, min(1.0, val)), 4)

        scores["model_available"] = True
        scores["model_type"] = _load_model_type()
        return scores

    except Exception as exc:
        logger.warning(
            "ml.predictor: fallo ejecutando inferencia del modelo ML: %s",
            exc,
            exc_info=True,
        )
        return dict(_EMPTY_RESULT)


def fuse_scores_max(current_scores: Dict, real_ml_scores: Dict) -> Dict:
    result = dict(current_scores)
    for label in LABELS:
        a = current_scores.get(label)
        b = real_ml_scores.get(label)
        try:
            a_val = float(a) if a is not None else 0.0
        except (TypeError, ValueError):
            a_val = 0.0
        try:
            b_val = float(b) if b is not None else 0.0
        except (TypeError, ValueError):
            b_val = 0.0
        result[label] = max(a_val, b_val)
    return result


def main() -> None:
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "you are an idiot"
    result = predict_toxicity_scores(text)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
