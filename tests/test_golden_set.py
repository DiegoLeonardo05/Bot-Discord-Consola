import json
import hashlib
from pathlib import Path

import pytest

from core.analyzer import analyze_message
from core.models import ModerationResult


GOLDEN_PATH = Path(__file__).parent / "golden_messages.jsonl"
HASH_PATH = Path(__file__).parent / "golden_messages.sha256"


def load_golden_messages():
    messages = []
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                messages.append(json.loads(line))
    return messages


def test_golden_file_exists_and_is_jsonl():
    assert GOLDEN_PATH.exists(), f"Golden file not found: {GOLDEN_PATH}"
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    json.loads(line)
                except json.JSONDecodeError as e:
                    pytest.fail(f"Line {i} is not valid JSON: {e}")


def test_golden_hash_matches():
    assert HASH_PATH.exists(), f"Hash file not found: {HASH_PATH}"
    expected_hash = HASH_PATH.read_text(encoding="utf-8").strip()
    actual_hash = hashlib.sha256(GOLDEN_PATH.read_bytes()).hexdigest()
    assert actual_hash == expected_hash, (
        f"Golden set hash mismatch.\n"
        f"Expected: {expected_hash}\n"
        f"Actual:   {actual_hash}\n"
        f"If you intentionally modified the golden set, update {HASH_PATH.name}"
    )


def test_golden_has_minimum_coverage():
    messages = load_golden_messages()
    assert len(messages) >= 60, f"Golden set has {len(messages)} messages, expected >= 60"


def test_golden_has_required_case_families():
    messages = load_golden_messages()
    counts = {}
    for msg in messages:
        family = msg["id"].split("_", 1)[0]
        counts[family] = counts.get(family, 0) + 1

    minimums = {
        "clean": 8,
        "insult": 6,
        "spanglish": 5,
        "leet": 5,
        "desespaciado": 4,
        "homoglofo": 4,
        "doble": 5,
        "humor": 4,
        "amenaza": 4,
        "identity": 4,
        "severo": 4,
        "falso": 4,
        "limite": 3,
    }
    for family, minimum in minimums.items():
        assert counts.get(family, 0) >= minimum, (
            f"Golden family '{family}' has {counts.get(family, 0)} cases, "
            f"expected >= {minimum}"
        )


def test_golden_has_exact_expectations():
    messages = load_golden_messages()
    required = {
        "expected_nivel",
        "expected_categories",
        "expected_score_max",
        "expected_flags",
    }
    for msg in messages:
        missing = required - set(msg)
        assert not missing, f"{msg['id']} missing exact golden fields: {missing}"
        assert msg["expected_nivel"] in msg["expected_levels"]
        assert set(msg["expected_flags"]) == {
            "ofuscacion",
            "spanglish",
            "doble_sentido",
            "humor_negro",
        }


def test_golden_contains_required_behavioral_sentinels():
    messages = {msg["id"]: msg for msg in load_golden_messages()}

    assert messages["clean_001"]["expected_nivel"] == "NULO"
    assert messages["insult_002"]["expected_nivel"] in {"MEDIO", "ALTO", "CRÍTICO"}
    assert messages["leet_002"]["expected_nivel"] in {"MEDIO", "ALTO"}
    assert messages["spanglish_002"]["expected_nivel"] in {"MEDIO", "ALTO", "CRÍTICO"}
    assert messages["humor_negro_003"]["expected_nivel"] in {"ALTO", "CRÍTICO"}
    assert messages["falso_positivo_001"]["text"].lower().find("basura") >= 0
    assert messages["falso_positivo_001"]["expected_nivel"] == "NULO"

    for case_id in [
        "doble_sentido_002",
        "doble_sentido_003",
        "doble_sentido_004",
        "doble_sentido_005",
    ]:
        msg = messages[case_id]
        assert msg["expected_flags"]["doble_sentido"] is True
        assert msg["expected_nivel"] in {"ADVERTENCIA", "BAJO", "MEDIO"}


@pytest.mark.parametrize("golden_msg", load_golden_messages(), ids=lambda m: m["id"])
def test_golden_each_message_runs(golden_msg):
    result = analyze_message(
        text=golden_msg["text"],
        user_id=golden_msg["user_id"],
        username=golden_msg["username"],
        channel_id=golden_msg["channel_id"],
        channel_name=golden_msg["channel_name"],
    )
    assert isinstance(result, ModerationResult)
    assert result.nivel_riesgo == golden_msg["expected_nivel"], (
        f"Message '{golden_msg['text']}' (id={golden_msg['id']}): "
        f"expected nivel_riesgo {golden_msg['expected_nivel']}, "
        f"got {result.nivel_riesgo}"
    )


@pytest.mark.parametrize("golden_msg", load_golden_messages(), ids=lambda m: m["id"])
def test_golden_scores_have_all_categories(golden_msg):
    result = analyze_message(
        text=golden_msg["text"],
        user_id=golden_msg["user_id"],
        username=golden_msg["username"],
        channel_id=golden_msg["channel_id"],
        channel_name=golden_msg["channel_name"],
    )
    expected_categories = {"toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"}
    assert set(result.scores.keys()) == expected_categories
    assert result.categorias == golden_msg["expected_categories"]
    assert round(max(result.scores.values()), 3) == golden_msg["expected_score_max"]


@pytest.mark.parametrize("golden_msg", load_golden_messages(), ids=lambda m: m["id"])
def test_golden_flags_match(golden_msg):
    result = analyze_message(
        text=golden_msg["text"],
        user_id=golden_msg["user_id"],
        username=golden_msg["username"],
        channel_id=golden_msg["channel_id"],
        channel_name=golden_msg["channel_name"],
    )
    assert result.ofuscacion is golden_msg["expected_flags"]["ofuscacion"]
    assert result.spanglish is golden_msg["expected_flags"]["spanglish"]
    assert bool(result.doble_sentido) is golden_msg["expected_flags"]["doble_sentido"]
    assert bool(result.humor_negro[0]) is golden_msg["expected_flags"]["humor_negro"]


@pytest.mark.parametrize("golden_msg", load_golden_messages(), ids=lambda m: m["id"])
def test_golden_result_is_serializable(golden_msg):
    result = analyze_message(
        text=golden_msg["text"],
        user_id=golden_msg["user_id"],
        username=golden_msg["username"],
        channel_id=golden_msg["channel_id"],
        channel_name=golden_msg["channel_name"],
    )
    result_dict = result.to_dict()
    json_str = json.dumps(result_dict, ensure_ascii=False)
    assert json_str is not None
    parsed = json.loads(json_str)
    assert isinstance(parsed, dict)


@pytest.mark.parametrize("golden_msg", load_golden_messages(), ids=lambda m: m["id"])
def test_golden_result_has_required_fields(golden_msg):
    result = analyze_message(
        text=golden_msg["text"],
        user_id=golden_msg["user_id"],
        username=golden_msg["username"],
        channel_id=golden_msg["channel_id"],
        channel_name=golden_msg["channel_name"],
    )
    required_fields = [
        "timestamp",
        "user_id",
        "username",
        "channel_id",
        "channel_name",
        "text_original",
        "text_normalized",
        "scores",
        "categorias",
        "nivel_riesgo",
        "accion",
        "ofuscacion",
        "spanglish",
        "doble_sentido",
        "humor_negro",
        "nuevas_palabras_aprendidas",
        "advertencia_dm",
        "advertencias_acum",
    ]
    result_dict = result.to_dict()
    for field in required_fields:
        assert field in result_dict, f"Missing field: {field}"
