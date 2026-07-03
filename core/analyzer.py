import datetime
import logging
import threading
from typing import Dict, Tuple, List
from .models import ModerationResult
from .nlp import preprocesar_nlp
from .classifier import (
    clasificar_ml,
    AprendizajeIncremental,
    GestorLexico,
    LEXICO_PLANO,
    GROSERIAS_MEXICANAS,
    GROSERIAS_SPANGLISH,
)
from .risk import (
    detectar_doble_sentido,
    detectar_humor_negro,
    calcular_nivel_riesgo,
    ejecutar_accion_bot,
    MAX_ADVERTENCIAS,
)
from storage.paths import WARNINGS_PATH, INCIDENTS_PATH
from storage.json_store import load_json, save_json, append_jsonl

aprendizaje = AprendizajeIncremental()
gestor_lexico = GestorLexico()
logger = logging.getLogger(__name__)
_STATE_LOCK = threading.RLock()


class GestorAdvertencias:
    def __init__(self):
        self.advertencias: Dict[str, Dict] = {}
        self._cargar()

    def _cargar(self):
        self.advertencias = load_json(WARNINGS_PATH, {})

    def _guardar(self):
        save_json(WARNINGS_PATH, self.advertencias)

    def registrar(self, user_id: str, username: str, texto: str,
                  score_max: float) -> Tuple[int, str]:
        key = str(user_id)
        display_name = username or key
        if key not in self.advertencias:
            self.advertencias[key] = {
                "username": display_name,
                "count": 0,
                "mensajes": [],
            }
        else:
            self.advertencias[key]["username"] = display_name

        self.advertencias[key]["count"] += 1
        count = self.advertencias[key]["count"]
        self.advertencias[key]["mensajes"].append({
            "texto":     texto,
            "fecha":     datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "score_max": round(score_max, 3),
        })
        self._guardar()

        if count == 1:
            dm = (f"⚠️  Hola @{display_name}, tu mensaje fue marcado como posible insulto. "
                  f"Por favor cuida tu lenguaje. (Advertencia 1/{MAX_ADVERTENCIAS})")
        elif count == 2:
            dm = (f"⚠️  @{display_name}, este es tu SEGUNDO aviso por lenguaje ambiguo. "
                  f"A la próxima se aplicará mute. (Advertencia 2/{MAX_ADVERTENCIAS})")
        elif count == 3:
            dm = (f"🚨 @{display_name}, alcanzaste {MAX_ADVERTENCIAS} advertencias. "
                  f"Se aplicará mute temporal de 15 minutos.")
        else:
            dm = (f"🚨 @{display_name}, ya superaste el límite de advertencias "
                  f"({count}/{MAX_ADVERTENCIAS}). Mute extendido.")
        return count, dm

    def consultar(self, user_id: str) -> Dict:
        return self.advertencias.get(str(user_id), {"count": 0, "mensajes": []})

    def resetear(self, user_id: str) -> str:
        key = str(user_id)
        if key in self.advertencias:
            display_name = self.advertencias[key].get("username", key)
            del self.advertencias[key]
            self._guardar()
            return f"✅ Advertencias de @{display_name} reseteadas."
        return f"⚠ @{key} no tiene advertencias registradas."

    def listar(self) -> str:
        if not self.advertencias:
            return "  (Ningún usuario con advertencias activas)"
        lineas = []
        for usr, datos in sorted(self.advertencias.items(),
                                 key=lambda x: -x[1]["count"]):
            display_name = datos.get("username", usr)
            indicador = "🚨" if datos["count"] >= MAX_ADVERTENCIAS else "⚠️ "
            lineas.append(f"  {indicador} @{display_name}: {datos['count']}/{MAX_ADVERTENCIAS} "
                          f"advertencias ({len(datos['mensajes'])} mensajes)")
        return "\n".join(lineas)


gestor_advertencias = GestorAdvertencias()


def analyze_message(
    text: str,
    user_id: str,
    username: str,
    channel_id: str,
    channel_name: str,
) -> ModerationResult:
    with _STATE_LOCK:
        nlp = preprocesar_nlp(
            text,
            LEXICO_PLANO,
            GROSERIAS_MEXICANAS,
            GROSERIAS_SPANGLISH,
            detectar_doble_sentido,
            detectar_humor_negro,
        )
        scores = clasificar_ml(nlp)

        try:
            from ml.predictor import is_available, predict_toxicity_scores, fuse_scores_max
            if is_available():
                ml_scores = predict_toxicity_scores(text)
                scores = fuse_scores_max(scores, ml_scores)
        except Exception as exc:
            logger.warning(
                "core.analyzer: fallo al fusionar scores del predictor ML: %s",
                exc,
                exc_info=True,
            )

        nivel, categorias = calcular_nivel_riesgo(scores)
        max_score = max(scores.values())

        advertencia_dm = ""
        advertencias_acum = 0
        if nivel == "ADVERTENCIA":
            advertencias_acum, advertencia_dm = gestor_advertencias.registrar(
                user_id, username, text, max_score)

        accion = ejecutar_accion_bot(nivel, username, channel_name, advertencias_acum)
        nuevas = aprendizaje.registrar(nlp, scores)

        result = ModerationResult(
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            user_id=user_id,
            username=username,
            channel_id=channel_id,
            channel_name=channel_name,
            text_original=text,
            text_normalized=nlp["texto_normalizado"],
            scores=scores,
            categorias=categorias,
            nivel_riesgo=nivel,
            accion=accion,
            ofuscacion=any(m["metodo"] != "exacto" for m in nlp["matches_lexico"]),
            spanglish=nlp["es_spanglish"],
            doble_sentido=nlp["doble_sentido"],
            humor_negro=(nlp["es_humor_negro"], nlp["tema_humor_negro"]),
            nuevas_palabras_aprendidas=nuevas,
            advertencia_dm=advertencia_dm,
            advertencias_acum=advertencias_acum,
        )

        append_jsonl(INCIDENTS_PATH, result.to_dict())

        return result
