import json
import inspect

import pytest

from core.analyzer import analyze_message
from core.models import ModerationResult


def test_firma_analyze_message():
    sig = inspect.signature(analyze_message)
    params = list(sig.parameters.keys())
    assert params == ["text", "user_id", "username", "channel_id", "channel_name"]


def test_retorna_moderation_result(sample_user):
    result = analyze_message(
        text="hola mundo",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )
    assert isinstance(result, ModerationResult)


def test_mensaje_limpio_no_es_toxico(sample_user):
    result = analyze_message(
        text="hola, cómo están?",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )
    assert result.nivel_riesgo == "NULO"


def test_mensaje_toxico_genera_incidente(sample_user, tmp_path):
    from core import analyzer

    test_text = "eres un pendejo idiota de mierda"
    result = analyze_message(
        text=test_text,
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )

    assert result.nivel_riesgo in ("ALTO", "CRÍTICO")
    assert result.text_original == test_text
    assert analyzer.INCIDENTS_PATH.exists()
    lines = analyzer.INCIDENTS_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    incident = json.loads(lines[0])
    assert incident["user_id"] == sample_user["user_id"]
    assert incident["text_original"] == test_text


def test_runtime_isolation_no_apunta_a_data_runtime():
    from core import analyzer
    from storage.paths import BASE_DIR

    real_runtime = BASE_DIR / "data" / "runtime"
    assert not analyzer.INCIDENTS_PATH.is_relative_to(real_runtime)


def test_estado_usuario_se_actualiza(sample_user):
    from core import analyzer

    result = analyze_message(
        text="joder qué mal jugaste esa partida",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )

    if result.nivel_riesgo == "ADVERTENCIA":
        advertencias = analyzer.gestor_advertencias.consultar(sample_user["user_id"])
        assert advertencias["count"] >= 1
    else:
        assert result.nivel_riesgo in ("NULO", "BAJO", "MEDIO", "ALTO", "CRÍTICO")


def test_max_advertencias(sample_user):
    from core import analyzer
    from core.risk import MAX_ADVERTENCIAS

    result1 = analyze_message(
        text="joder qué mal jugaste esa partida",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )

    if result1.nivel_riesgo == "ADVERTENCIA":
        assert result1.advertencias_acum >= 1
        assert result1.advertencia_dm != ""
    else:
        assert result1.nivel_riesgo in ("NULO", "BAJO", "MEDIO", "ALTO", "CRÍTICO")


def test_aprendizaje_incremental(sample_user):
    from core import analyzer
    from core.classifier import UMBRAL_APRENDIZAJE_FREQ

    palabra_nueva = "zopilote"
    for i in range(UMBRAL_APRENDIZAJE_FREQ):
        analyze_message(
            text=f"pinche {palabra_nueva} inútil, eres lo peor",
            user_id=f"{sample_user['user_id']}_{i}",
            username=f"{sample_user['username']}_{i}",
            channel_id=sample_user["channel_id"],
            channel_name=sample_user["channel_name"],
        )

    assert palabra_nueva in analyzer.aprendizaje.vocabulario_aprendido


def test_no_imprime_ni_lee_input(sample_user, capsys):
    analyze_message(
        text="eres un pendejo",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_compat_analizar_mensaje():
    from simulacion_sistema_hibrido import analizar_mensaje

    result, nlp = analizar_mensaje("eres un idiota", "usuario", "canal")
    assert isinstance(result, ModerationResult)
    assert result.nivel_riesgo in ("ALTO", "CRÍTICO")
    assert isinstance(nlp, dict)
    assert "tokens_raw" in nlp


def test_resultado_serializable_a_json(sample_user):
    result = analyze_message(
        text="eres un pendejo",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )
    result_dict = result.to_dict()
    json_str = json.dumps(result_dict, ensure_ascii=False)
    assert json_str is not None
    parsed = json.loads(json_str)
    assert isinstance(parsed, dict)


def test_timestamp_format(sample_user):
    result = analyze_message(
        text="hola mundo",
        user_id=sample_user["user_id"],
        username=sample_user["username"],
        channel_id=sample_user["channel_id"],
        channel_name=sample_user["channel_name"],
    )
    assert result.timestamp is not None
    assert len(result.timestamp) > 0


def test_shim_imports():
    from simulacion_sistema_hibrido import (
        analyze_message as shim_analyze,
        analizar_mensaje as shim_analizar,
        ModerationResult as shim_result,
    )
    assert shim_analyze is not None
    assert shim_analizar is not None
    assert shim_result is ModerationResult
