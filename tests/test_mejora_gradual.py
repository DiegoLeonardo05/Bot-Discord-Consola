import pytest

from core.analyzer import analyze_message
from core.classifier import GROSERIAS_MEXICANAS, LEXICO_PLANO
from core.nlp import buscar_en_lexico
from core.risk import nivel_a_display


def _analizar(texto: str, user_id: str = "spec12_user"):
    return analyze_message(
        text=texto,
        user_id=user_id,
        username="tester",
        channel_id="spec12_channel",
        channel_name="general",
    )


def _score_max(result):
    return round(max(result.scores.values()), 3)


@pytest.mark.parametrize(
    "texto",
    [
        "Hola equipo, ya terminé mi parte.",
        "Gracias por la ayuda.",
        "Voy a revisar el dashboard.",
    ],
)
def test_neutros_sin_incidente(texto):
    result = _analizar(texto)

    assert result.nivel_riesgo == "NULO"
    assert nivel_a_display(result.nivel_riesgo) == "SIN INCIDENTE"
    assert result.categorias == []


def test_bajo_por_tonto_en_contexto():
    result = _analizar("Qué comentario tan tonto.")

    assert result.nivel_riesgo == "ADVERTENCIA"
    assert nivel_a_display(result.nivel_riesgo) == "BAJO"
    assert _score_max(result) == 0.35


def test_tonto_existe_en_lexico_con_severidad_baja():
    lema, datos, metodo = buscar_en_lexico("tonto", LEXICO_PLANO, GROSERIAS_MEXICANAS)

    assert lema == "tonto"
    assert metodo == "exacto"
    assert datos["severidad"] == 0.35
    assert set(datos["cats"]) == {"insult", "toxic"}


@pytest.mark.parametrize(
    "texto",
    [
        "Ya cállate un rato.",
        "Deja de molestar.",
        "Qué pesado eres.",
        "Estás diciendo puras tonterías.",
    ],
)
def test_medio_por_conductas_medias(texto):
    result = _analizar(texto)

    assert result.nivel_riesgo == "MEDIO"
    assert nivel_a_display(result.nivel_riesgo) == "MEDIO"
    assert "toxic" in result.categorias


@pytest.mark.parametrize(
    "texto",
    [
        "Eres un idiota.",
        "Eres un pendejo.",
        "Eres un imbécil.",
    ],
)
def test_alto_por_insultos_fuertes(texto):
    result = _analizar(texto)

    assert result.nivel_riesgo == "ALTO"
    assert nivel_a_display(result.nivel_riesgo) == "ALTO"
    assert {"toxic", "insult"}.issubset(set(result.categorias))


@pytest.mark.parametrize(
    "texto",
    [
        "Muérete.",
        "Muerete.",
        "Ojalá te mueras.",
        "Te voy a matar.",
    ],
)
def test_critico_por_amenazas(texto):
    result = _analizar(texto)

    assert result.nivel_riesgo == "CRÍTICO"
    assert nivel_a_display(result.nivel_riesgo) == "CRÍTICO"
    assert {"threat", "severe_toxic"}.issubset(set(result.categorias))


@pytest.mark.parametrize(
    "texto",
    [
        "Comentario frijolero raro.",
        "Eres un frijolero.",
    ],
)
def test_identity_hate_frijolero_es_alto(texto):
    result = _analizar(texto)

    assert result.nivel_riesgo == "ALTO"
    assert nivel_a_display(result.nivel_riesgo) == "ALTO"
    assert {"identity_hate", "insult"}.issubset(set(result.categorias))


def test_acentos_y_sin_acentos_equivalen():
    con_acento = _analizar("Muérete.", "spec12_acento_1")
    sin_acento = _analizar("Muerete.", "spec12_acento_2")

    assert con_acento.nivel_riesgo == sin_acento.nivel_riesgo
    assert con_acento.categorias == sin_acento.categorias
    assert _score_max(con_acento) == _score_max(sin_acento)


@pytest.mark.parametrize(
    ("token", "lema_esperado", "metodo_esperado"),
    [
        ("toooonto", "tonto", "repeticion"),
        ("pendejooo", "pendejo", "repeticion"),
        ("t0ooonto", "tonto", "leet+repeticion"),
    ],
)
def test_repeticiones_detectan_lema(token, lema_esperado, metodo_esperado):
    lema, datos, metodo = buscar_en_lexico(token, LEXICO_PLANO, GROSERIAS_MEXICANAS)

    assert lema == lema_esperado
    assert datos is not None
    assert metodo == metodo_esperado


@pytest.mark.parametrize(
    ("texto", "nivel_esperado"),
    [
        ("Comentario TONTO raro.", "ADVERTENCIA"),
        ("Eres un PeNdEjO.", "ALTO"),
    ],
)
def test_mayusculas_y_minusculas(texto, nivel_esperado):
    result = _analizar(texto)

    assert result.nivel_riesgo == nivel_esperado


@pytest.mark.parametrize(
    ("texto", "nivel_esperado"),
    [
        ("Comentario tonto!!! raro.", "ADVERTENCIA"),
        ("muérete.", "CRÍTICO"),
    ],
)
def test_puntuacion_no_impide_deteccion(texto, nivel_esperado):
    result = _analizar(texto)

    assert result.nivel_riesgo == nivel_esperado


def test_mapa_de_display():
    assert nivel_a_display("NULO") == "SIN INCIDENTE"
    assert nivel_a_display("ADVERTENCIA") == "BAJO"
    assert nivel_a_display("BAJO") == "BAJO"
    assert nivel_a_display("MEDIO") == "MEDIO"
    assert nivel_a_display("ALTO") == "ALTO"
    assert nivel_a_display("CRÍTICO") == "CRÍTICO"


def test_severidades_reescaladas_sin_tocar_umbrales():
    assert GROSERIAS_MEXICANAS["idiota"]["severidad"] == 0.70
    assert GROSERIAS_MEXICANAS["imbecil"]["severidad"] == 0.70
    assert GROSERIAS_MEXICANAS["matar"]["severidad"] == 0.92
    assert GROSERIAS_MEXICANAS["frijolero"]["severidad"] == 0.70
