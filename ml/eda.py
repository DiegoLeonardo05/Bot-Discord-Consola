import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.paths import DEFAULT_DATASET_PATH, EDA_DIR
from ml.train_jigsaw_model import LABELS, validate_columns

SIGN_RE = re.compile(r"[^\w\s]")

NUMERIC_FEATURES = [
    "len_chars",
    "n_palabras",
    "n_mayusculas",
    "ratio_mayus",
    "n_signos",
]


def derive_numeric_features(text: Any) -> dict[str, float | int]:
    value = "" if pd.isna(text) else str(text)
    n_mayusculas = sum(1 for char in value if char.isupper())
    n_letras = sum(1 for char in value if char.isalpha())
    return {
        "len_chars": len(value),
        "n_palabras": len(value.split()),
        "n_mayusculas": n_mayusculas,
        "ratio_mayus": n_mayusculas / n_letras if n_letras else 0.0,
        "n_signos": len(SIGN_RE.findall(value)),
    }


def _valid_comment_mask(df: pd.DataFrame) -> pd.Series:
    comments = df["comment_text"]
    return comments.notna() & (comments.astype(str).str.strip() != "")


def _label_frame(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df[LABELS].apply(pd.to_numeric, errors="coerce").fillna(0)
    return (numeric == 1).astype(int)


def _label_balance(label_df: pd.DataFrame, n_rows: int) -> dict[str, dict[str, float | int]]:
    result = {}
    denominator = n_rows if n_rows else 1
    for label in LABELS:
        positives = int(label_df[label].sum())
        result[label] = {
            "positivos": positives,
            "proporcion": round(positives / denominator, 4),
        }
    clean_rows = int((label_df.sum(axis=1) == 0).sum())
    result["comentarios_limpios"] = {
        "positivos": clean_rows,
        "proporcion": round(clean_rows / denominator, 4),
    }
    return result


def _cooccurrence(label_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    matrix = label_df.T.dot(label_df)
    return {
        row_label: {
            col_label: int(matrix.loc[row_label, col_label]) for col_label in LABELS
        }
        for row_label in LABELS
    }


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [derive_numeric_features(text) for text in df["comment_text"]],
        index=df.index,
    )


def _feature_stats(features: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats = {}
    for feature in NUMERIC_FEATURES:
        series = features[feature]
        stats[feature] = {
            "mean": round(float(series.mean()), 4),
            "std": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "p25": round(float(series.quantile(0.25)), 4),
            "p50": round(float(series.quantile(0.50)), 4),
            "p75": round(float(series.quantile(0.75)), 4),
            "max": round(float(series.max()), 4),
        }
    return stats


def _length_outliers(features: pd.DataFrame) -> int:
    len_chars = features["len_chars"]
    q1 = len_chars.quantile(0.25)
    q3 = len_chars.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return int(((len_chars < lower) | (len_chars > upper)).sum())


def _split_report(
    valid_df: pd.DataFrame,
    test_size: float,
    random_state: int,
) -> tuple[int, int, dict[str, dict[str, float]]]:
    x = valid_df["comment_text"].astype(str)
    y = _label_frame(valid_df)
    _, _, y_train, y_test = train_test_split(
        x, y.values, test_size=test_size, random_state=random_state
    )

    train_size = int(len(y_train))
    test_size_count = int(len(y_test))
    representatividad = {}
    for idx, label in enumerate(LABELS):
        train_prop = float(y_train[:, idx].mean()) if train_size else 0.0
        test_prop = float(y_test[:, idx].mean()) if test_size_count else 0.0
        representatividad[label] = {
            "train_proporcion": round(train_prop, 4),
            "test_proporcion": round(test_prop, 4),
            "diferencia_abs": round(abs(train_prop - test_prop), 4),
        }
    return train_size, test_size_count, representatividad


def _write_artifacts(report: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eda_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    balance_rows = [
        {"label": label, **values}
        for label, values in report["label_balance"].items()
    ]
    pd.DataFrame(balance_rows).to_csv(output_dir / "label_balance.csv", index=False)

    pd.DataFrame.from_dict(
        report["numeric_features_stats"], orient="index"
    ).to_csv(output_dir / "numeric_features_stats.csv")

    pd.DataFrame.from_dict(
        report["cooccurrence"], orient="index"
    )[LABELS].to_csv(output_dir / "label_cooccurrence.csv")

    (output_dir / "eda_summary.txt").write_text(_summary_text(report), encoding="utf-8")


def _summary_text(report: dict[str, Any]) -> str:
    top_labels = sorted(
        (
            (label, values["positivos"], values["proporcion"])
            for label, values in report["label_balance"].items()
            if label in LABELS
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    top_lines = "\n".join(
        f"- {label}: {positives} ({proportion:.4f})"
        for label, positives, proportion in top_labels
    )
    nulls_total = sum(report["nulls"].values())
    return (
        "EDA Jigsaw Toxic Comment\n"
        f"Filas: {report['n_rows']}\n"
        f"Columnas: {report['n_cols']}\n"
        f"Cumple minimo 1000: {report['cumple_minimo_1000']}\n"
        f"Nulos totales: {nulls_total}\n"
        f"Comentarios vacios: {report['empty_comment']}\n"
        f"Duplicados completos: {report['duplicates']['full_rows']}\n"
        f"Duplicados comment_text: {report['duplicates']['comment_text']}\n"
        f"Filas que limpiaria: {report['rows_removed_by_cleaning']}\n"
        f"Comentarios limpios: {report['label_balance']['comentarios_limpios']['positivos']} "
        f"({report['label_balance']['comentarios_limpios']['proporcion']:.4f})\n"
        f"Train/Test: {report['train_size']} / {report['test_size']}\n\n"
        "Balance por etiqueta:\n"
        f"{top_lines}\n"
    )


def _print_console_summary(report: dict[str, Any]) -> None:
    clean = report["label_balance"]["comentarios_limpios"]
    labels = [
        (label, values["positivos"])
        for label, values in report["label_balance"].items()
        if label in LABELS
    ]
    top_labels = sorted(labels, key=lambda item: item[1], reverse=True)[:3]
    print(f"Dataset rows : {report['n_rows']}")
    print(f"Columns      : {report['n_cols']}")
    print(f"Clean rows   : {clean['positivos']} ({clean['proporcion']:.4f})")
    print(f"Train/Test   : {report['train_size']} / {report['test_size']}")
    print("Top labels   : " + ", ".join(f"{label}={count}" for label, count in top_labels))


def run_eda(
    csv_path: str,
    output_dir: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(path)
    validate_columns(df)

    n_rows = int(len(df))
    valid_mask = _valid_comment_mask(df)
    valid_df = df.loc[valid_mask].reset_index(drop=True)
    if valid_df.empty:
        raise ValueError("CSV has no valid rows after cleaning empty comment_text.")

    label_df = _label_frame(df)
    features = _feature_frame(df)
    train_size, test_size_count, representatividad = _split_report(
        valid_df, test_size=test_size, random_state=random_state
    )

    report = {
        "n_rows": n_rows,
        "n_cols": int(len(df.columns)),
        "cumple_minimo_1000": bool(n_rows >= 1000),
        "nulls": {column: int(value) for column, value in df.isna().sum().items()},
        "empty_comment": int(
            (
                df["comment_text"].notna()
                & (df["comment_text"].astype(str).str.strip() == "")
            ).sum()
        ),
        "duplicates": {
            "full_rows": int(df.duplicated().sum()),
            "comment_text": int(df["comment_text"].duplicated().sum()),
        },
        "rows_removed_by_cleaning": int(n_rows - len(valid_df)),
        "label_balance": _label_balance(label_df, n_rows),
        "cooccurrence": _cooccurrence(label_df),
        "numeric_features_stats": _feature_stats(features),
        "n_outliers_longitud": _length_outliers(features),
        "train_size": train_size,
        "test_size": test_size_count,
        "representatividad": representatividad,
        "dataset_size": n_rows,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pandas_version": pd.__version__,
    }

    out_dir = Path(output_dir) if output_dir else EDA_DIR
    _write_artifacts(report, out_dir)
    _print_console_summary(report)
    print(f"EDA artefacts saved: {out_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate EDA report for Jigsaw CSV")
    parser.add_argument("--csv", type=str, default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--output-dir", type=str, default=str(EDA_DIR))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    try:
        run_eda(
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
