from typing import Any, Dict


def analyze_message(text: str) -> Dict[str, Any]:
    try:
        from core.nlp import preprocesar_nlp
        from core.classifier import (
            clasificar_ml,
            LEXICO_PLANO,
            GROSERIAS_MEXICANAS,
            GROSERIAS_SPANGLISH,
        )
        from core.risk import (
            detectar_doble_sentido,
            detectar_humor_negro,
            calcular_nivel_riesgo,
            ejecutar_accion_bot,
            nivel_a_display,
        )

        nlp = preprocesar_nlp(
            text,
            LEXICO_PLANO,
            GROSERIAS_MEXICANAS,
            GROSERIAS_SPANGLISH,
            detectar_doble_sentido,
            detectar_humor_negro,
        )
        scores = clasificar_ml(nlp)
        nivel, categorias = calcular_nivel_riesgo(scores)
        decision = ejecutar_accion_bot(nivel, "dashboard_user", "dashboard", 0)

        return {
            "nlp": {
                "texto_normalizado": nlp["texto_normalizado"],
                "tokens_raw": nlp["tokens_raw"],
                "tokens_sin_stopwords": nlp["tokens_sin_stopwords"],
                "matches_lexico": nlp["matches_lexico"],
                "doble_sentido": [
                    {"descripcion": d, "severidad": s, "categorias": c}
                    for d, s, c in nlp["doble_sentido"]
                ],
                "es_humor_negro": nlp["es_humor_negro"],
                "tema_humor_negro": nlp["tema_humor_negro"],
                "es_spanglish": nlp["es_spanglish"],
            },
            "ml_scores": scores,
            "categories": categorias,
            "risk": nivel,
            "risk_display": nivel_a_display(nivel),
            "decision": f"[SIMULACION] {decision}",
            "dry_run": True,
        }
    except Exception as e:
        return {"error": str(e)}
