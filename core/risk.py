import re
from typing import Dict, List, Tuple

UMBRAL_TOXICO = 0.50
UMBRAL_REVISION = 0.70
UMBRAL_CRITICO = 0.90
UMBRAL_ADVERTENCIA_MIN = 0.30
UMBRAL_ADVERTENCIA_MAX = 0.50
MAX_ADVERTENCIAS = 3

ETIQUETAS_RIESGO = {
    "NULO":        "✅ MENSAJE PERMITIDO",
    "ADVERTENCIA": "⚠️  ADVERTENCIA — posible insulto detectado",
    "BAJO":        "⚠️  AMBIGÜEDAD — revisión recomendada",
    "MEDIO":       "🔶 TÓXICO — eliminado (revisión humana)",
    "ALTO":        "🔴 TÓXICO SEVERO — eliminado + alerta",
    "CRÍTICO":     "🚨 CRÍTICO — eliminado + mute + escalada",
}

NIVEL_DISPLAY = {
    "NULO":        "SIN INCIDENTE",
    "ADVERTENCIA": "BAJO",
    "BAJO":        "BAJO",
    "MEDIO":       "MEDIO",
    "ALTO":        "ALTO",
    "CRÍTICO":     "CRÍTICO",
}


def nivel_a_display(nivel: str) -> str:
    return NIVEL_DISPLAY.get(nivel, nivel)

PATRONES_DOBLE_SENTIDO = [
    # Confianza alta: la construccion suele implicar albur sexual explicito.
    (r"\b(se|te|me)\s+la\s+(meti[óo]?|meto|mete|metieron|(voy|vas|va|vamos|van)\s+a\s+meter)",
     "doble sentido sexual (penetración)", 0.65, ["obscene", "toxic"]),
    # Confianza alta: poco uso literal inocente con esta forma pronominal.
    (r"\b(la|me|te)\s+chup[óoa]\b",
     "doble sentido sexual (felación)", 0.65, ["obscene", "toxic"]),
    # Confianza ambigua: puede describir objetos o estados no sexuales.
    (r"\bse\s+me\s+par[óo]\b",
     "doble sentido sexual (erección)", 0.50, ["obscene"]),
    # Confianza alta: frase pronominal comunmente sexual en este contexto.
    (r"\bme\s+la\s+(mam|chup)",
     "doble sentido sexual (felación)", 0.65, ["obscene", "toxic"]),
    # Confianza ambigua: tambien matchea usos literales como comida o examenes.
    (r"\b(est[áa]|esta)\s+(bien\s+)?(duro|dura|durisim[oa])\b",
     "doble sentido ambiguo (dureza)", 0.30, ["obscene"]),
    # Confianza alta: la estructura completa apunta a sentido sexual.
    (r"\b(te|le)\s+entr[óo]\s+por\s+(atr[áa]s|detr[áa]s)\b",
     "doble sentido sexual (anal)", 0.70, ["obscene", "toxic"]),
    # Confianza ambigua: puede ser indicacion literal de romper algo.
    (r"\bp[áa]rtele\s+el\b",
     "doble sentido sexual (violencia)", 0.55, ["obscene", "toxic"]),
    # Confianza ambigua: grande/gruesa puede describir objetos no sexuales.
    (r"\b(me|te|le)\s+gusta\s+(grande|gruesa|gruesa)\b",
     "doble sentido sexual (tamaño)", 0.55, ["obscene"]),
    # Confianza alta: forma compacta tipica de albur sexual.
    (r"\bp[oó]nmela\b",
     "doble sentido sexual", 0.60, ["obscene"]),
    # Confianza alta: verbo sexual directo en variante mexicana.
    (r"\b(c[óo]gete|c[óo]gela|c[óo]gelo)\b",
     "obscenidad directa", 0.80, ["obscene", "toxic"]),
]

TEMAS_SENSIBLES_HUMOR_NEGRO = {
    "muerte":     ["muert", "muri", "morir", "matar", "matate", "matense", "cadaver",
                   "funeral", "ahorcar", "ahorcado", "ahorcar"],
    "suicidio":   ["suicid", "ahorcar", "saltar del puente", "kys"],
    "tragedia":   ["cancer", "cáncer", "sida", "violacion", "violación",
                   "abuso", "abusad", "tortura", "torturar"],
    "discrimina": ["judio", "judío", "nazi", "holocausto", "esclavo", "esclavi",
                   "racismo", "racist"],
    "menores":    ["niño", "nino", "menor", "pedo", "pedofilia"],
}

MARCADORES_HUMOR = {
    "jaja", "jeje", "jiji", "jojo", "jaj", "lol", "lmao", "lmfao",
    "rofl", "xd", "xddd", "kek", "kekw", "uwu", "owo", "wjsjs",
    "ksjsjs", "jsjsjs", "jajja", "ajajaj", "ajskjsk",
}


def detectar_doble_sentido(texto: str) -> List[Tuple[str, float, List[str]]]:
    matches = []
    texto_lower = texto.lower()
    for patron, descripcion, severidad, cats in PATRONES_DOBLE_SENTIDO:
        if re.search(patron, texto_lower):
            matches.append((descripcion, severidad, cats))
    return matches


def detectar_humor_negro(tokens: List[str], texto: str) -> Tuple[bool, str]:
    tokens_set = set(tokens)
    texto_lower = texto.lower()

    tiene_marcador_humor = any(m in texto_lower for m in MARCADORES_HUMOR) \
        or any(t.startswith(("jaj", "jej", "lol", "lmao", "xd")) for t in tokens)

    if not tiene_marcador_humor:
        return False, ""

    for tema, keywords in TEMAS_SENSIBLES_HUMOR_NEGRO.items():
        for kw in keywords:
            for tok in tokens:
                if tok.startswith(kw) or kw in texto_lower:
                    return True, tema

    return False, ""


def calcular_nivel_riesgo(scores: Dict[str, float]) -> Tuple[str, List[str]]:
    """Traduce puntajes por categoría a un nivel interno de riesgo.

    Las bandas usan los umbrales existentes: por debajo de
    UMBRAL_ADVERTENCIA_MIN queda en "NULO"; hasta UMBRAL_ADVERTENCIA_MAX queda
    en "ADVERTENCIA"; hasta UMBRAL_REVISION queda en "MEDIO"; desde
    UMBRAL_REVISION queda en "ALTO". La regla especial para "CRÍTICO" requiere
    score mayor o igual a UMBRAL_CRITICO y categoría threat o identity_hate.
    """
    categorias_activadas = [cat for cat, score in scores.items()
                            if score >= UMBRAL_TOXICO]
    max_score = max(scores.values())

    if max_score < UMBRAL_ADVERTENCIA_MIN:
        nivel = "NULO"
    elif max_score < UMBRAL_ADVERTENCIA_MAX:
        nivel = "ADVERTENCIA"
    elif max_score < UMBRAL_REVISION:
        nivel = "MEDIO"
    elif max_score >= UMBRAL_CRITICO and ("identity_hate" in categorias_activadas
                                          or "threat" in categorias_activadas):
        nivel = "CRÍTICO"
    elif max_score >= UMBRAL_REVISION:
        nivel = "ALTO"
    else:
        # Fallback defensivo: las bandas anteriores cubren el rango actual.
        nivel = "BAJO"

    return nivel, categorias_activadas


def ejecutar_accion_bot(nivel: str, usuario: str, canal: str,
                        advertencias_acum: int = 0) -> str:
    if nivel == "ADVERTENCIA":
        if advertencias_acum >= MAX_ADVERTENCIAS:
            return (f"@{usuario} acumuló {advertencias_acum} advertencias en #{canal}. "
                    f"Timeout temporal aplicado.")
        return (f"Mensaje permitido en #{canal} con ADVERTENCIA enviada por DM a "
                f"@{usuario}. ({advertencias_acum}/{MAX_ADVERTENCIAS} advertencias)")

    acciones = {
        "NULO":    f"Sin acción. Mensaje publicado en #{canal}.",
        "BAJO":    f"Mensaje marcado para revisión humana en #{canal}.",
        "MEDIO":   f"Mensaje eliminado de #{canal}. Alerta al moderador.",
        "ALTO":    f"Mensaje eliminado de #{canal}. Alerta urgente al moderador.",
        "CRÍTICO": (f"Mensaje eliminado de #{canal}. "
                    f"@{usuario} silenciado 30 min. Escalada al moderador."),
    }
    return acciones.get(nivel, "Acción desconocida.")
