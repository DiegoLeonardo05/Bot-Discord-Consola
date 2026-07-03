"""
Shim de compatibilidad para el sistema híbrido monolítico original.
Este archivo re-exporta las funciones principales del motor modular
para mantener compatibilidad con código existente.
"""

from core.models import ModerationResult
from core.analyzer import (
    analyze_message,
    aprendizaje,
    gestor_lexico,
    gestor_advertencias,
)
from core.classifier import (
    CATEGORIAS,
    GROSERIAS_MEXICANAS,
    GROSERIAS_SPANGLISH,
    LEXICO_PLANO,
    clasificar_ml,
    AprendizajeIncremental,
    GestorLexico,
)
from core.risk import (
    UMBRAL_TOXICO,
    UMBRAL_REVISION,
    UMBRAL_CRITICO,
    UMBRAL_ADVERTENCIA_MIN,
    UMBRAL_ADVERTENCIA_MAX,
    MAX_ADVERTENCIAS,
    ETIQUETAS_RIESGO,
    PATRONES_DOBLE_SENTIDO,
    TEMAS_SENSIBLES_HUMOR_NEGRO,
    MARCADORES_HUMOR,
    detectar_doble_sentido,
    detectar_humor_negro,
    calcular_nivel_riesgo,
    ejecutar_accion_bot,
)
from core.nlp import (
    normalizar_unicode,
    desofuscar_leet,
    desespaciar,
    levenshtein,
    buscar_en_lexico,
    preprocesar_nlp,
    STOPWORDS_ES,
    STOPWORDS_EN,
    LEET_MAP,
)
from storage.paths import ensure_dirs


def analizar_mensaje(texto: str, usuario: str = "anonimo",
                     canal: str = "general"):
    """
    Wrapper de compatibilidad para la función original analizar_mensaje.
    Retorna una tupla (ModerationResult, dict_nlp) para mantener la firma original.
    """
    result = analyze_message(texto, usuario, usuario, canal, canal)
    nlp = preprocesar_nlp(
        texto,
        LEXICO_PLANO,
        GROSERIAS_MEXICANAS,
        GROSERIAS_SPANGLISH,
        detectar_doble_sentido,
        detectar_humor_negro,
    )
    return result, nlp


__all__ = [
    "ModerationResult",
    "analyze_message",
    "analizar_mensaje",
    "aprendizaje",
    "gestor_lexico",
    "gestor_advertencias",
    "CATEGORIAS",
    "GROSERIAS_MEXICANAS",
    "GROSERIAS_SPANGLISH",
    "LEXICO_PLANO",
    "clasificar_ml",
    "AprendizajeIncremental",
    "GestorLexico",
    "UMBRAL_TOXICO",
    "UMBRAL_REVISION",
    "UMBRAL_CRITICO",
    "UMBRAL_ADVERTENCIA_MIN",
    "UMBRAL_ADVERTENCIA_MAX",
    "MAX_ADVERTENCIAS",
    "ETIQUETAS_RIESGO",
    "PATRONES_DOBLE_SENTIDO",
    "TEMAS_SENSIBLES_HUMOR_NEGRO",
    "MARCADORES_HUMOR",
    "detectar_doble_sentido",
    "detectar_humor_negro",
    "calcular_nivel_riesgo",
    "ejecutar_accion_bot",
    "normalizar_unicode",
    "desofuscar_leet",
    "desespaciar",
    "levenshtein",
    "buscar_en_lexico",
    "preprocesar_nlp",
    "STOPWORDS_ES",
    "STOPWORDS_EN",
    "LEET_MAP",
    "ensure_dirs",
]


if __name__ == "__main__":
    from app.console_runner import main
    main()
