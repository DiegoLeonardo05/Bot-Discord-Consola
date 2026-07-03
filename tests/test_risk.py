import pytest

from core.risk import (
    detectar_doble_sentido,
    detectar_humor_negro,
    calcular_nivel_riesgo,
    UMBRAL_TOXICO,
    UMBRAL_REVISION,
    UMBRAL_CRITICO,
    UMBRAL_ADVERTENCIA_MIN,
    UMBRAL_ADVERTENCIA_MAX,
    MAX_ADVERTENCIAS,
    ETIQUETAS_RIESGO,
)


RISK_CATEGORIES = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


def scores_con(**overrides):
    scores = {cat: 0.0 for cat in RISK_CATEGORIES}
    scores.update(overrides)
    return scores


def test_doble_sentido_positivo():
    matches = detectar_doble_sentido("te la meti por detras")
    assert len(matches) > 0


def test_doble_sentido_penetracion():
    matches = detectar_doble_sentido("te la voy a meter hasta el fondo")
    assert len(matches) > 0


def test_doble_sentido_negativo():
    matches = detectar_doble_sentido("hola, cómo estás?")
    assert len(matches) == 0


def test_doble_sentido_neutro():
    matches = detectar_doble_sentido("el servidor está laggeado")
    assert len(matches) == 0


def test_humor_negro_positivo():
    tokens = ["jugada", "suicida", "jajaja"]
    texto = "ese movimiento fue una jugada suicida jajaja"
    es_humor, tema = detectar_humor_negro(tokens, texto)
    assert es_humor is True
    assert tema != ""


def test_humor_negro_cancer():
    tokens = ["cancer", "xd", "wey"]
    texto = "xd ojalá te dé cancer wey"
    es_humor, tema = detectar_humor_negro(tokens, texto)
    assert es_humor is True


def test_humor_negro_no_falso_positivo():
    tokens = ["servidor", "laggeado", "hoy"]
    texto = "el servidor está laggeado hoy"
    es_humor, tema = detectar_humor_negro(tokens, texto)
    assert es_humor is False


def test_humor_negro_sin_marcador():
    tokens = ["suicidio", "tragedia"]
    texto = "el suicidio es una tragedia"
    es_humor, tema = detectar_humor_negro(tokens, texto)
    assert es_humor is False


def test_severidad_nula():
    scores = {
        "toxic": 0.10,
        "severe_toxic": 0.05,
        "obscene": 0.08,
        "threat": 0.02,
        "insult": 0.15,
        "identity_hate": 0.01,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel == "NULO"
    assert len(categorias) == 0


def test_severidad_advertencia():
    scores = {
        "toxic": 0.35,
        "severe_toxic": 0.10,
        "obscene": 0.15,
        "threat": 0.05,
        "insult": 0.20,
        "identity_hate": 0.02,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel == "ADVERTENCIA"


def test_severidad_media():
    scores = {
        "toxic": 0.60,
        "severe_toxic": 0.30,
        "obscene": 0.40,
        "threat": 0.10,
        "insult": 0.55,
        "identity_hate": 0.05,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel == "MEDIO"


def test_severidad_alta():
    scores = {
        "toxic": 0.85,
        "severe_toxic": 0.75,
        "obscene": 0.60,
        "threat": 0.20,
        "insult": 0.80,
        "identity_hate": 0.10,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel == "ALTO"


def test_severidad_critica_threat():
    scores = {
        "toxic": 0.95,
        "severe_toxic": 0.90,
        "obscene": 0.50,
        "threat": 0.95,
        "insult": 0.80,
        "identity_hate": 0.30,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel == "CRÍTICO"
    assert "threat" in categorias


def test_severidad_critica_identity_hate():
    scores = {
        "toxic": 0.95,
        "severe_toxic": 0.85,
        "obscene": 0.60,
        "threat": 0.40,
        "insult": 0.90,
        "identity_hate": 0.95,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel == "CRÍTICO"
    assert "identity_hate" in categorias


def test_severidad_combinada():
    scores = {
        "toxic": 0.80,
        "severe_toxic": 0.70,
        "obscene": 0.65,
        "threat": 0.30,
        "insult": 0.75,
        "identity_hate": 0.20,
    }
    nivel, categorias = calcular_nivel_riesgo(scores)
    assert nivel in ("ALTO", "MEDIO")
    assert len(categorias) >= 3


def test_umbrales_valores_exactos():
    assert UMBRAL_TOXICO == 0.50
    assert UMBRAL_REVISION == 0.70
    assert UMBRAL_CRITICO == 0.90
    assert UMBRAL_ADVERTENCIA_MIN == 0.30
    assert UMBRAL_ADVERTENCIA_MAX == 0.50
    assert MAX_ADVERTENCIAS == 3


@pytest.mark.parametrize(
    ("score", "nivel_esperado", "categorias_esperadas"),
    [
        (0.30, "ADVERTENCIA", []),
        (0.50, "MEDIO", ["toxic"]),
        (0.70, "ALTO", ["toxic"]),
        (0.90, "ALTO", ["toxic"]),
    ],
)
def test_calcular_nivel_riesgo_bordes_exactos_no_criticos(
    score,
    nivel_esperado,
    categorias_esperadas,
):
    nivel, categorias = calcular_nivel_riesgo(scores_con(toxic=score))

    assert nivel == nivel_esperado
    assert categorias == categorias_esperadas


@pytest.mark.parametrize("categoria_critica", ["threat", "identity_hate"])
def test_calcular_nivel_riesgo_borde_critico_requiere_categoria_critica(
    categoria_critica,
):
    nivel, categorias = calcular_nivel_riesgo(
        scores_con(**{categoria_critica: UMBRAL_CRITICO})
    )

    assert nivel == "CRÍTICO"
    assert categorias == [categoria_critica]


def test_calcular_nivel_riesgo_advertencia_puede_no_tener_categorias():
    nivel, categorias = calcular_nivel_riesgo(
        scores_con(toxic=UMBRAL_ADVERTENCIA_MIN, obscene=UMBRAL_ADVERTENCIA_MAX - 0.01)
    )

    assert nivel == "ADVERTENCIA"
    assert categorias == []


def test_calcular_nivel_riesgo_medio_incluye_categoria_que_dispara_max_score():
    nivel, categorias = calcular_nivel_riesgo(
        scores_con(toxic=0.10, insult=UMBRAL_ADVERTENCIA_MAX)
    )

    assert nivel == "MEDIO"
    assert categorias == ["insult"]


def test_calcular_nivel_riesgo_alto_incluye_categoria_que_dispara_max_score():
    nivel, categorias = calcular_nivel_riesgo(
        scores_con(obscene=0.20, insult=UMBRAL_REVISION)
    )

    assert nivel == "ALTO"
    assert categorias == ["insult"]


@pytest.mark.parametrize(
    "texto",
    [
        "el examen está muy duro",
        "el pan quedó duro",
    ],
)
def test_patron_dureza_frases_inocentes_no_disparan_advertencia(texto):
    matches = detectar_doble_sentido(texto)
    scores = scores_con()
    for _descripcion, severidad, categorias in matches:
        for categoria in categorias:
            scores[categoria] = max(scores[categoria], severidad)

    nivel, categorias = calcular_nivel_riesgo(scores)

    assert matches == []
    assert nivel == "NULO"
    assert categorias == []


def test_patron_dureza_literal_ambiguo_documenta_severidad_baja_actual():
    matches = detectar_doble_sentido("el pan está duro")

    assert matches == [("doble sentido ambiguo (dureza)", 0.30, ["obscene"])]


def test_niveles_de_riesgo_definidos():
    niveles_esperados = {"NULO", "ADVERTENCIA", "BAJO", "MEDIO", "ALTO", "CRÍTICO"}
    assert set(ETIQUETAS_RIESGO.keys()) == niveles_esperados
