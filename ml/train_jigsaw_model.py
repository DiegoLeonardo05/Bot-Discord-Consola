import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier

import sklearn

from ml.paths import (
    DEFAULT_DATASET_PATH,
    MODELS_DIR,
    VECTORIZER_PATH,
    CLASSIFIER_PATH,
    METRICS_PATH,
)

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

REQUIRED_COLUMNS = {"id", "comment_text"} | set(LABELS)


def validate_columns(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV missing required columns: {sorted(missing)}. "
            f"Expected: {sorted(REQUIRED_COLUMNS)}"
        )


def load_and_clean(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(path)
    validate_columns(df)

    df = df.dropna(subset=["comment_text"])
    df = df[df["comment_text"].astype(str).str.strip() != ""]
    df = df.reset_index(drop=True)

    if df.empty:
        raise ValueError("CSV has no valid rows after cleaning empty comment_text.")

    return df


def train(
    csv_path: str,
    output_dir: str | None = None,
    test_size: float = 0.2,
    max_features: int = 50_000,
    ngram_max: int = 2,
    random_state: int = 42,
) -> dict:
    df = load_and_clean(csv_path)

    X = df["comment_text"].astype(str)
    Y = df[LABELS].values

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, ngram_max),
        lowercase=True,
        strip_accents="unicode",
        min_df=2,
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    classifier = OneVsRestClassifier(
        LogisticRegression(max_iter=1000, solver="liblinear", C=1.0)
    )
    classifier.fit(X_train_vec, Y_train)

    Y_pred = classifier.predict(X_test_vec)

    subset_acc = accuracy_score(Y_test, Y_pred)
    prec_micro = precision_score(Y_test, Y_pred, average="micro", zero_division=0)
    rec_micro = recall_score(Y_test, Y_pred, average="micro", zero_division=0)
    f1_micro = f1_score(Y_test, Y_pred, average="micro", zero_division=0)
    prec_macro = precision_score(Y_test, Y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(Y_test, Y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(Y_test, Y_pred, average="macro", zero_division=0)

    report = classification_report(
        Y_test, Y_pred, target_names=LABELS, output_dict=True, zero_division=0
    )
    per_label = {}
    for label in LABELS:
        if label in report:
            per_label[label] = {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            }

    out_dir = Path(output_dir) if output_dir else MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    vec_path = out_dir / "tfidf_vectorizer.joblib"
    clf_path = out_dir / "toxic_classifier.joblib"
    met_path = out_dir / "training_metrics.json"

    joblib.dump(vectorizer, vec_path)
    joblib.dump(classifier, clf_path)

    metrics = {
        "model_type": "tfidf_logreg_jigsaw",
        "dataset_size": len(df),
        "train_size": len(X_train),
        "test_size": len(X_test),
        "hyperparameters": {
            "max_features": max_features,
            "ngram_range": [1, ngram_max],
            "lowercase": True,
            "strip_accents": "unicode",
            "min_df": 2,
            "solver": "liblinear",
            "max_iter": 1000,
            "C": 1.0,
            "test_size": test_size,
            "random_state": random_state,
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "subset_accuracy": round(subset_acc, 4),
        "precision_micro": round(prec_micro, 4),
        "recall_micro": round(rec_micro, 4),
        "f1_micro": round(f1_micro, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "per_label": per_label,
    }

    met_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Dataset rows   : {len(df)}")
    print(f"Train size     : {len(X_train)}")
    print(f"Test size      : {len(X_test)}")
    print(f"Subset accuracy: {subset_acc:.4f}")
    print(f"F1 micro       : {f1_micro:.4f}")
    print(f"F1 macro       : {f1_macro:.4f}")
    print(f"Artefacts saved: {out_dir}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train TF-IDF + LogisticRegression on Jigsaw CSV"
    )
    parser.add_argument("--csv", type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=50_000)
    parser.add_argument("--ngram-max", type=int, default=2)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()

    try:
        train(
            csv_path=args.csv,
            output_dir=args.output_dir,
            test_size=args.test_size,
            max_features=args.max_features,
            ngram_max=args.ngram_max,
            random_state=args.random_state,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
