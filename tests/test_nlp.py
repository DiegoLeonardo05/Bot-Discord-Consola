import pytest

from core.nlp import (
    normalizar_unicode,
    desofuscar_leet,
    desespaciar,
    levenshtein,
    buscar_en_lexico,
    preprocesar_nlp,
)
from core.classifier import LEXICO_PLANO, GROSERIAS_MEXICANAS, GROSERIAS_SPANGLISH
from core.risk import detectar_doble_sentido, detectar_humor_negro


def test_normaliza_acentos():
    result = normalizar_unicode("Pútó")
    assert result == "puto"


def test_normaliza_mayusculas():
    result = normalizar_unicode("PÉNDEJO")
    assert result == "pendejo"


def test_normaliza_mixto():
    result = normalizar_unicode("Cállate")
    assert result == "callate"


def test_quita_zero_width():
    text = "hola\u200bmundo"
    result = normalizar_unicode(text)
    assert "hola" in result
    assert "mundo" in result


def test_desleet_basico():
    assert desofuscar_leet("pu70") == "puto"


def test_desleet_idiota():
    assert desofuscar_leet("1d10ta") == "idiota"


def test_desleet_pinche():
    assert desofuscar_leet("p1nch3") == "pinche"


def test_desleet_cabron():
    result = desofuscar_leet("k4br0n")
    assert result == "kabron"


def test_desespaciado_simple():
    result = desespaciar("p u t o")
    assert result == "puto"


def test_desespaciado_verga():
    result = desespaciar("v e r g a")
    assert result == "verga"


def test_levenshtein_distancia_cero():
    assert levenshtein("puto", "puto") == 0


def test_levenshtein_distancia_uno():
    assert levenshtein("puto", "putu") == 1


def test_levenshtein_distancia_dos():
    assert levenshtein("pendejo", "pendeja") == 1


def test_levenshtein_palabras_diferentes():
    dist = levenshtein("hola", "mundo")
    assert dist > 2


def test_buscar_en_lexico_exacto():
    lema, datos, metodo = buscar_en_lexico("pendejo", LEXICO_PLANO, GROSERIAS_MEXICANAS)
    assert lema == "pendejo"
    assert datos is not None
    assert metodo == "exacto"


def test_buscar_en_lexico_leet():
    lema, datos, metodo = buscar_en_lexico("p3nd3jo", LEXICO_PLANO, GROSERIAS_MEXICANAS)
    assert lema == "pendejo"
    assert datos is not None
    assert metodo in ("leet", "exacto")


def test_buscar_en_lexico_variante():
    lema, datos, metodo = buscar_en_lexico("pndj", LEXICO_PLANO, GROSERIAS_MEXICANAS)
    assert lema == "pendejo"
    assert datos is not None


def test_buscar_en_lexico_no_encontrado():
    lema, datos, metodo = buscar_en_lexico("palabraquenoexiste", LEXICO_PLANO, GROSERIAS_MEXICANAS)
    assert lema == ""
    assert datos is None


def test_preprocesar_nlp_devuelve_tokens():
    result = preprocesar_nlp(
        "eres un idiota",
        LEXICO_PLANO,
        GROSERIAS_MEXICANAS,
        GROSERIAS_SPANGLISH,
        detectar_doble_sentido,
        detectar_humor_negro,
    )
    assert "tokens_raw" in result
    assert "tokens_sin_stopwords" in result
    assert len(result["tokens_raw"]) > 0


def test_preprocesar_nlp_detecta_match_lexico():
    result = preprocesar_nlp(
        "eres un idiota",
        LEXICO_PLANO,
        GROSERIAS_MEXICANAS,
        GROSERIAS_SPANGLISH,
        detectar_doble_sentido,
        detectar_humor_negro,
    )
    assert len(result["matches_lexico"]) > 0
    assert any(m["lema"] == "idiota" for m in result["matches_lexico"])


def test_preprocesar_nlp_detecta_spanglish():
    result = preprocesar_nlp(
        "wtf wey eres un noob",
        LEXICO_PLANO,
        GROSERIAS_MEXICANAS,
        GROSERIAS_SPANGLISH,
        detectar_doble_sentido,
        detectar_humor_negro,
    )
    assert result["es_spanglish"] is True


def test_preprocesar_nlp_mensaje_limpio():
    result = preprocesar_nlp(
        "hola mundo",
        LEXICO_PLANO,
        GROSERIAS_MEXICANAS,
        GROSERIAS_SPANGLISH,
        detectar_doble_sentido,
        detectar_humor_negro,
    )
    assert len(result["matches_lexico"]) == 0
    assert result["es_spanglish"] is False


def test_nlp_es_idempotente():
    text = "Pútó PÉNDEJO"
    first = normalizar_unicode(text)
    second = normalizar_unicode(first)
    assert first == second


def test_nlp_no_modifica_string_limpio():
    text = "hola mundo"
    result = normalizar_unicode(text)
    assert result == text
