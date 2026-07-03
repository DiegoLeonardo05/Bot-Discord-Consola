import argparse
import json
import re
import sys
import unicodedata
from functools import lru_cache
from typing import Any

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
NONALPHA_RE = re.compile(r"[^a-záéíóúñü\s]")
WS_RE = re.compile(r"\s+")

MAX_INPUT_CHARS = 5000

_BASE_REQUIRED = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
]

_WORDNET_REQUIRED = [
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
]

_BASE_CRITICAL = [
    "tokenizers/punkt",
    "corpora/stopwords",
]


def _nltk():
    import nltk

    return nltk


def clean_text(text: str) -> str:
    """Regex cleanup before NLTK tokenization.

    Order: cast/truncate, lowercase, remove URLs and mentions, normalize Unicode,
    keep alphabetic Spanish/English characters, then collapse whitespace.
    """
    value = str(text)[:MAX_INPUT_CHARS].lower()
    value = URL_RE.sub(" ", value)
    value = MENTION_RE.sub(" ", value)

    value = value.replace("ñ", "__enie__").replace("ü", "__uuml__")
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.replace("__enie__", "ñ").replace("__uuml__", "u")

    value = NONALPHA_RE.sub(" ", value)
    return WS_RE.sub(" ", value).strip()


def ensure_nltk_data(require_wordnet: bool = True) -> None:
    nltk = _nltk()
    required = list(_BASE_REQUIRED)
    if require_wordnet:
        required.extend(_WORDNET_REQUIRED)

    for path, package in required:
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(package, quiet=True)
            except Exception:
                pass

    missing = []
    critical = list(_BASE_CRITICAL)
    if require_wordnet:
        critical.append("corpora/wordnet")

    for path in critical:
        try:
            nltk.data.find(path)
        except LookupError:
            missing.append(path)

    try:
        from nltk.tokenize import word_tokenize

        word_tokenize("nltk setup test")
    except LookupError as exc:
        missing.append(str(exc))

    if missing:
        raise LookupError(f"Missing NLTK data: {', '.join(missing)}")


@lru_cache(maxsize=None)
def _stopwords(lang_key: str = "es_en") -> frozenset[str]:
    ensure_nltk_data(require_wordnet=False)
    from nltk.corpus import stopwords

    if lang_key != "es_en":
        raise ValueError(f"Unsupported stopwords key: {lang_key}")

    words = set(stopwords.words("spanish")) | set(stopwords.words("english"))
    return frozenset(words)


@lru_cache(maxsize=4)
def _stemmer(lang: str):
    ensure_nltk_data(require_wordnet=False)
    from nltk.stem import SnowballStemmer

    if lang not in {"spanish", "english"}:
        raise ValueError(f"Unsupported stemmer language: {lang}")
    return SnowballStemmer(lang)


@lru_cache(maxsize=1)
def _lemmatizer():
    ensure_nltk_data()
    from nltk.stem import WordNetLemmatizer

    return WordNetLemmatizer()


def _word_tokenize(text: str) -> list[str]:
    ensure_nltk_data(require_wordnet=False)
    from nltk.tokenize import word_tokenize

    return word_tokenize(text)


class NltkPreprocessor:
    """Picklable tokenizer for TfidfVectorizer.

    The instance stores only mode and stem_lang. NLTK objects live in module
    caches so joblib can serialize and load the vectorizer safely.
    """

    def __init__(self, mode: str = "stem", stem_lang: str = "english"):
        if mode not in {"stem", "lemma"}:
            raise ValueError("mode must be 'stem' or 'lemma'")
        if stem_lang not in {"spanish", "english"}:
            raise ValueError("stem_lang must be 'spanish' or 'english'")
        self.mode = mode
        self.stem_lang = stem_lang

    def __call__(self, text: str) -> list[str]:
        cleaned = clean_text(text)
        tokens = _word_tokenize(cleaned) if cleaned else []
        stop_words = _stopwords()
        tokens = [t for t in tokens if t.isalpha() and t not in stop_words and len(t) > 1]

        if self.mode == "stem":
            stemmer = _stemmer(self.stem_lang)
            return [stemmer.stem(t) for t in tokens]

        lemmatizer = _lemmatizer()
        return [lemmatizer.lemmatize(t) for t in tokens]

    def __getstate__(self) -> dict[str, str]:
        return {"mode": self.mode, "stem_lang": self.stem_lang}

    def __setstate__(self, state: dict[str, str]) -> None:
        self.mode = state["mode"]
        self.stem_lang = state["stem_lang"]


def pipeline_stages(
    text: str, mode: str = "stem", stem_lang: str = "english"
) -> dict[str, Any]:
    cleaned = clean_text(text)
    tokens = _word_tokenize(cleaned) if cleaned else []
    tokens = [t for t in tokens if t.isalpha() and len(t) > 1]
    stop_words = _stopwords()
    without_stopwords = [t for t in tokens if t not in stop_words]

    if mode == "stem":
        stemmer = _stemmer(stem_lang)
        processed = [stemmer.stem(t) for t in without_stopwords]
    elif mode == "lemma":
        lemmatizer = _lemmatizer()
        processed = [lemmatizer.lemmatize(t) for t in without_stopwords]
    else:
        raise ValueError("mode must be 'stem' or 'lemma'")

    return {
        "raw": text,
        "cleaned": cleaned,
        "tokens": tokens,
        "sin_stopwords": without_stopwords,
        "procesado": processed,
    }


def preprocess_to_string(
    text: str, mode: str = "stem", stem_lang: str = "english"
) -> str:
    return " ".join(NltkPreprocessor(mode=mode, stem_lang=stem_lang)(text))


def _vectorizer_demo(text: str) -> dict[str, int] | None:
    try:
        import joblib

        from ml.paths import VECTORIZER_PATH

        if not VECTORIZER_PATH.exists():
            return None
        vectorizer = joblib.load(VECTORIZER_PATH)
        vector = vectorizer.transform([text])
        return {"shape": list(vector.shape), "nonzero": int(vector.nnz)}
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo del pipeline NLP con NLTK")
    parser.add_argument("text", nargs="*", help="Texto a preprocesar")
    parser.add_argument("--setup", action="store_true", help="Descarga corpora NLTK")
    parser.add_argument("--mode", choices=["stem", "lemma"], default="stem")
    parser.add_argument("--stem-lang", choices=["spanish", "english"], default="english")
    args = parser.parse_args()

    if args.setup:
        ensure_nltk_data()
        print("NLTK data listo")
        return

    text = " ".join(args.text)
    if not text:
        print("ERROR: falta texto o --setup", file=sys.stderr)
        sys.exit(1)

    stages = pipeline_stages(text, mode=args.mode, stem_lang=args.stem_lang)
    demo = _vectorizer_demo(text)
    if demo is not None:
        stages["tfidf_vector"] = demo
    print(json.dumps(stages, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
