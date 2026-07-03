from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "dataset" / "jigsaw_train.csv"

MODELS_DIR = PROJECT_ROOT / "models"

VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
CLASSIFIER_PATH = MODELS_DIR / "toxic_classifier.joblib"
METRICS_PATH = MODELS_DIR / "training_metrics.json"
MODEL_META_PATH = MODELS_DIR / "model_meta.json"
COMPARISON_REPORT_PATH = MODELS_DIR / "model_comparison.json"
CONFUSION_MATRICES_PATH = MODELS_DIR / "confusion_matrices.json"
CLASSIFICATION_REPORT_PATH = MODELS_DIR / "classification_report.txt"

EDA_DIR = PROJECT_ROOT / "data" / "eda"
EDA_REPORT_PATH = EDA_DIR / "eda_report.json"
EDA_LABEL_BALANCE_PATH = EDA_DIR / "label_balance.csv"
EDA_NUMERIC_STATS_PATH = EDA_DIR / "numeric_features_stats.csv"
EDA_COOCCURRENCE_PATH = EDA_DIR / "label_cooccurrence.csv"
EDA_SUMMARY_PATH = EDA_DIR / "eda_summary.txt"

NUMERIC_DEMO_DIR = MODELS_DIR / "numeric_demo"
NUMERIC_MODEL_PATH = NUMERIC_DEMO_DIR / "numeric_model.joblib"
NUMERIC_METRICS_PATH = NUMERIC_DEMO_DIR / "metrics.json"
NUMERIC_CONFUSION_PATH = NUMERIC_DEMO_DIR / "confusion_matrix.json"
NUMERIC_REPORT_PATH = NUMERIC_DEMO_DIR / "classification_report.txt"
