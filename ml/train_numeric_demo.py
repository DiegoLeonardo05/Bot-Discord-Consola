import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.eda import NUMERIC_FEATURES, derive_numeric_features
from ml.paths import DEFAULT_DATASET_PATH, NUMERIC_DEMO_DIR
from ml.train_jigsaw_model import LABELS, validate_columns


def _load_numeric_frame(csv_path: str | Path) -> pd.DataFrame:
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


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [derive_numeric_features(text) for text in df["comment_text"]],
        columns=NUMERIC_FEATURES,
        index=df.index,
    )


def _binary_target(df: pd.DataFrame) -> pd.Series:
    labels = df[LABELS].apply(pd.to_numeric, errors="coerce").fillna(0)
    return (labels.sum(axis=1) > 0).astype(int)


def _split_train_test(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    try:
        return train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
    except ValueError:
        return train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=random_state,
        )


def _build_model(random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(16, 8),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=10,
                    max_iter=300,
                    random_state=random_state,
                ),
            ),
        ]
    )


def _artifact_paths(output_dir: str | Path | None) -> dict[str, Path]:
    out_dir = Path(output_dir) if output_dir else NUMERIC_DEMO_DIR
    return {
        "dir": out_dir,
        "model": out_dir / "numeric_model.joblib",
        "metrics": out_dir / "metrics.json",
        "confusion": out_dir / "confusion_matrix.json",
        "report": out_dir / "classification_report.txt",
    }


def _score_binary(y_true: Any, y_pred: Any) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        ),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def _print_summary(
    metrics: dict[str, Any],
    confusion: dict[str, int],
    output_dir: Path,
) -> None:
    print(f"Dataset rows   : {metrics['dataset_size']}")
    print(f"Train size     : {metrics['train_size']}")
    print(f"Test size      : {metrics['test_size']}")
    print(f"Positive ratio : {metrics['positives_ratio']:.4f}")
    print(f"Accuracy       : {metrics['accuracy']:.4f}")
    print(f"F1             : {metrics['f1']:.4f}")
    print(
        "Confusion      : "
        f"tn={confusion['tn']} fp={confusion['fp']} "
        f"fn={confusion['fn']} tp={confusion['tp']}"
    )
    print(f"Artefacts saved: {output_dir}")


def train(
    csv_path: str | Path,
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    df = _load_numeric_frame(csv_path)
    x = _feature_frame(df)
    y = _binary_target(df)

    if y.nunique() < 2:
        raise ValueError("CSV must contain both clean and toxic rows.")

    x_train, x_test, y_train, y_test = _split_train_test(
        x, y, test_size=test_size, random_state=random_state
    )

    model = _build_model(random_state=random_state)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    y_train_pred = model.predict(x_train)

    test_scores = _score_binary(y_test, y_pred)
    train_scores = _score_binary(y_train, y_train_pred)
    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    confusion = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}

    trained_at = datetime.now(timezone.utc).isoformat()
    metrics = {
        "model_type": "numeric_mlp_5features",
        "features": list(NUMERIC_FEATURES),
        "target": "es_toxico (cualquier etiqueta activa)",
        "dataset_size": int(len(df)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
        "positives_ratio": round(float(y.mean()), 4),
        "accuracy": round(test_scores["accuracy"], 4),
        "precision": round(test_scores["precision"], 4),
        "recall": round(test_scores["recall"], 4),
        "f1": round(test_scores["f1"], 4),
        "overfit_gap_f1": round(train_scores["f1"] - test_scores["f1"], 4),
        "hidden_layer_sizes": [16, 8],
        "trained_at": trained_at,
        "sklearn_version": sklearn.__version__,
    }

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["limpio", "toxico"],
        zero_division=0,
    )

    paths = _artifact_paths(output_dir)
    paths["dir"].mkdir(parents=True, exist_ok=True)
    joblib.dump(model, paths["model"])
    paths["metrics"].write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    paths["confusion"].write_text(
        json.dumps(confusion, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    paths["report"].write_text(
        f"Numeric demo trained_at: {trained_at}\n\n{report}",
        encoding="utf-8",
    )

    _print_summary(metrics, confusion, paths["dir"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train isolated numeric MLP demo on Jigsaw CSV"
    )
    parser.add_argument("--csv", type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=str(NUMERIC_DEMO_DIR))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        train(
            csv_path=args.csv,
            output_dir=args.output_dir,
            test_size=args.test_size,
            random_state=args.random_state,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
