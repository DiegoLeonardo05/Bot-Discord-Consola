import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier

from ml.paths import DEFAULT_DATASET_PATH, MODELS_DIR
from ml.text_preprocessing import NltkPreprocessor, ensure_nltk_data
from ml.train_jigsaw_model import LABELS, load_and_clean, validate_columns

MODEL_TYPE = "tfidf_mlp_jigsaw"

MLP_BASE_PARAMS = {
    "activation": "relu",
    "solver": "adam",
    "alpha": 1e-4,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 5,
    "max_iter": 30,
    "random_state": 42,
}

MODEL_SPECS = {
    "baseline_logreg": {
        "type": "logreg",
        "hidden_layer_sizes": None,
    },
    "mlp_A_shallow": {
        "type": "mlp",
        "hidden_layer_sizes": (64,),
    },
    "mlp_B_medium": {
        "type": "mlp",
        "hidden_layer_sizes": (128, 64),
    },
    "mlp_C_deep": {
        "type": "mlp",
        "hidden_layer_sizes": (256, 128, 64),
    },
}


def _round_metric(value: float) -> float:
    return round(float(value), 4)


def _metrics(y_true, y_pred) -> dict[str, Any]:
    report = classification_report(
        y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0
    )
    per_label = {}
    for label in LABELS:
        label_report = report.get(label, {})
        per_label[label] = {
            "precision": _round_metric(label_report.get("precision", 0.0)),
            "recall": _round_metric(label_report.get("recall", 0.0)),
            "f1": _round_metric(label_report.get("f1-score", 0.0)),
            "support": int(label_report.get("support", 0)),
        }

    return {
        "subset_accuracy": _round_metric(accuracy_score(y_true, y_pred)),
        "precision_micro": _round_metric(
            precision_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "recall_micro": _round_metric(
            recall_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "f1_micro": _round_metric(
            f1_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "precision_macro": _round_metric(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": _round_metric(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": _round_metric(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "per_label": per_label,
    }


def _confusion_matrix_by_label(y_true, y_pred) -> dict[str, dict[str, int]]:
    matrices = multilabel_confusion_matrix(y_true, y_pred)
    result = {}
    for label, matrix in zip(LABELS, matrices):
        result[label] = {
            "tn": int(matrix[0, 0]),
            "fp": int(matrix[0, 1]),
            "fn": int(matrix[1, 0]),
            "tp": int(matrix[1, 1]),
        }
    return result


def _build_model(model_key: str, max_iter: int, random_state: int):
    spec = MODEL_SPECS[model_key]
    if spec["type"] == "logreg":
        return OneVsRestClassifier(
            LogisticRegression(max_iter=1000, solver="liblinear", C=1.0)
        )

    params = {
        **MLP_BASE_PARAMS,
        "hidden_layer_sizes": spec["hidden_layer_sizes"],
        "max_iter": max_iter,
        "random_state": random_state,
    }
    return MLPClassifier(**params)


def _select_winner(comparison: dict[str, Any]) -> str:
    mlp_keys = [key for key in MODEL_SPECS if key.startswith("mlp_")]

    def sort_key(model_key: str) -> tuple[float, float, int, int]:
        spec = MODEL_SPECS[model_key]
        hidden_layers = spec["hidden_layer_sizes"] or ()
        return (
            comparison[model_key]["test"]["f1_macro"],
            -comparison[model_key]["overfit_gap_f1_macro"],
            -len(hidden_layers),
            -sum(hidden_layers),
        )

    return max(mlp_keys, key=sort_key)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _print_comparison_table(comparison: dict[str, Any], winner_key: str) -> None:
    print("model_key          f1_macro_test  f1_micro_test  subset_acc_test  overfit_gap")
    for model_key in MODEL_SPECS:
        row = comparison[model_key]
        marker = " <-" if model_key == winner_key else ""
        print(
            f"{model_key:<18} "
            f"{row['test']['f1_macro']:<14.4f} "
            f"{row['test']['f1_micro']:<13.4f} "
            f"{row['test']['subset_accuracy']:<16.4f} "
            f"{row['overfit_gap_f1_macro']:.4f}"
            f"{marker}"
        )


def train(
    csv_path: str,
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    max_features: int = 20_000,
    ngram_max: int = 2,
    random_state: int = 42,
    max_iter: int = 30,
    nlp_mode: str = "stem",
) -> dict[str, Any]:
    ensure_nltk_data()
    df = load_and_clean(csv_path)
    validate_columns(df)

    x = df["comment_text"].astype(str)
    y = df[LABELS].values

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    vectorizer = TfidfVectorizer(
        tokenizer=NltkPreprocessor(mode=nlp_mode, stem_lang="english"),
        token_pattern=None,
        lowercase=False,
        preprocessor=None,
        max_features=max_features,
        ngram_range=(1, ngram_max),
        min_df=2,
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)

    trained_models = {}
    predictions = {}
    comparison: dict[str, Any] = {}
    confusion_matrices: dict[str, Any] = {}

    for model_key, spec in MODEL_SPECS.items():
        model = _build_model(model_key, max_iter=max_iter, random_state=random_state)
        model.fit(x_train_vec, y_train)
        trained_models[model_key] = model

        y_pred_train = model.predict(x_train_vec)
        y_pred_test = model.predict(x_test_vec)
        predictions[model_key] = y_pred_test

        train_metrics = _metrics(y_train, y_pred_train)
        test_metrics = _metrics(y_test, y_pred_test)
        overfit_gap = _round_metric(
            train_metrics["f1_macro"] - test_metrics["f1_macro"]
        )

        comparison[model_key] = {
            "model_type": spec["type"],
            "hidden_layer_sizes": list(spec["hidden_layer_sizes"])
            if spec["hidden_layer_sizes"]
            else None,
            "train": train_metrics,
            "test": test_metrics,
            "overfit_gap_f1_macro": overfit_gap,
        }
        confusion_matrices[model_key] = _confusion_matrix_by_label(
            y_test, y_pred_test
        )

    winner_key = _select_winner(comparison)
    winner_spec = MODEL_SPECS[winner_key]
    winner_hidden_layers = winner_spec["hidden_layer_sizes"] or ()
    trained_at = datetime.now(timezone.utc).isoformat()

    out_dir = Path(output_dir) if output_dir else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(vectorizer, out_dir / "tfidf_vectorizer.joblib")
    joblib.dump(trained_models[winner_key], out_dir / "toxic_classifier.joblib")

    meta = {
        "model_type": MODEL_TYPE,
        "winner_key": winner_key,
        "hidden_layer_sizes": list(winner_hidden_layers),
        "vectorizer_max_features": max_features,
        "ngram_range": [1, ngram_max],
        "dataset_size": len(df),
        "train_size": len(x_train),
        "test_size": len(x_test),
        "f1_macro_test": comparison[winner_key]["test"]["f1_macro"],
        "overfit_gap_f1_macro": comparison[winner_key]["overfit_gap_f1_macro"],
        "nlp_pipeline": "nltk",
        "nlp_mode": nlp_mode,
        "nlp_stem_lang": "english",
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
    }

    comparison_report = {"winner": winner_key, **comparison}

    _write_json(out_dir / "model_meta.json", meta)
    _write_json(out_dir / "model_comparison.json", comparison_report)
    _write_json(out_dir / "confusion_matrices.json", confusion_matrices)

    report_text = classification_report(
        y_test,
        predictions[winner_key],
        target_names=LABELS,
        zero_division=0,
    )
    (out_dir / "classification_report.txt").write_text(
        f"winner_key: {winner_key}\n"
        f"trained_at: {trained_at}\n\n"
        f"{report_text}\n",
        encoding="utf-8",
    )

    _print_comparison_table(comparison, winner_key)
    print(f"Artefacts saved: {out_dir}")

    return {
        "winner_key": winner_key,
        "model_meta": meta,
        "model_comparison": comparison_report,
        "confusion_matrices": confusion_matrices,
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare TF-IDF MLPClassifier models on Jigsaw CSV"
    )
    parser.add_argument("--csv", type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=str(MODELS_DIR))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--nlp-mode", choices=["stem", "lemma"], default="stem")

    args = parser.parse_args()

    try:
        train(
            csv_path=args.csv,
            output_dir=args.output_dir,
            test_size=args.test_size,
            max_features=args.max_features,
            ngram_max=args.ngram_max,
            random_state=args.random_state,
            max_iter=args.max_iter,
            nlp_mode=args.nlp_mode,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
