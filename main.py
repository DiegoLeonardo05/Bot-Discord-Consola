"""Entrada de consola para la entrega final del bot moderador.

Este archivo narra el flujo de 5 pasos solicitado en la rubrica. El pipeline
NLP en espanol se usa para explicar la limpieza y el vector 5D semantico; la
prediccion real se delega a core.analyzer.analyze_message con la frase cruda.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from app.log_bridge import registrar_evento_dashboard
from app.pipeline_nlp_fase2 import (
    VECTOR_MAP,
    construir_stopwords,
    limpiar_con_regex,
    obtener_raices,
    preparar_nltk,
    tokenizar,
    vectorizar,
)
from core.analyzer import analyze_message
from core.risk import ETIQUETAS_RIESGO, nivel_a_display


USER_ID_DEMO = "demo-console"
USERNAME_DEMO = "evaluador"
CHANNEL_ID_DEMO = "offline"
CHANNEL_NAME_DEMO = "consola"


def _imprimir_scores(scores: dict[str, float]) -> None:
    for categoria, score in scores.items():
        barra = "#" * int(score * 20)
        print(f"           - {categoria:<15}: {score:.3f} {barra}")


def _imprimir_vector(vector: list[float], activaciones: dict[int, str]) -> None:
    print(f"           vector [X1..X5] = {vector}")
    for indice, config in VECTOR_MAP.items():
        activador = activaciones.get(indice, "sin activacion")
        print(f"           - {config['label']}: {vector[indice]} ({activador})")


def procesar_frase(frase_cruda: str, stopwords: set[str]) -> None:
    """Ejecuta y muestra los 5 pasos para una frase.

    La funcion levanta ValueError para entradas vacias o sin contenido util; el
    bucle interactivo captura cualquier excepcion y continua sin cerrar consola.
    """
    if not frase_cruda.strip():
        raise ValueError("Entrada vacia: escribe una frase con contenido.")

    print(f"\n> [Paso 1] entrada cruda del usuario  ->  {frase_cruda!r}")

    pasos_limpieza = limpiar_con_regex(frase_cruda)
    texto_limpio = pasos_limpieza[-1][1]
    if not texto_limpio:
        raise ValueError("Texto sin contenido analizable despues de la limpieza.")

    tokens = tokenizar(texto_limpio)
    pares_token_raiz = obtener_raices(tokens, stopwords)
    raices = [raiz for _, raiz in pares_token_raiz]

    print("  [Paso 2] limpieza NLP")
    print(f"           texto purificado: {texto_limpio!r}")
    print(f"           tokens          : {tokens}")
    print(f"           raices utiles   : {raices}")

    if not raices:
        raise ValueError("No quedaron raices utiles tras filtrar stopwords.")

    vector, activaciones = vectorizar(raices)
    print("  [Paso 3] vectorizacion 5D semantica")
    _imprimir_vector(vector, activaciones)

    resultado = analyze_message(
        frase_cruda,
        user_id=USER_ID_DEMO,
        username=USERNAME_DEMO,
        channel_id=CHANNEL_ID_DEMO,
        channel_name=CHANNEL_NAME_DEMO,
    )

    print("  [Paso 4] prediccion red neuronal")
    print("           predictor real : core.analyzer.analyze_message(frase_cruda)")
    print("           scores Jigsaw  :")
    _imprimir_scores(resultado.scores)
    print(f"           categorias     : {resultado.categorias or ['ninguna']}")
    print(
        "           nivel de riesgo: "
        f"{resultado.nivel_riesgo} ({nivel_a_display(resultado.nivel_riesgo)})"
    )

    etiqueta = ETIQUETAS_RIESGO.get(resultado.nivel_riesgo, resultado.nivel_riesgo)
    print("  [Paso 5] salida formateada amigable")
    print(f"           veredicto      : {etiqueta}")
    print(f"           accion         : {resultado.accion}")

    try:
        registrar_evento_dashboard(resultado)
        print("           dashboard      : incidente registrado (refresca el navegador)")
    except Exception as exc:
        print(f"           dashboard      : no se pudo registrar el evento ({exc})")


def _lanzar_dashboard() -> subprocess.Popen | None:
    """Levanta el dashboard Streamlit en segundo plano.

    Devuelve el proceso para cerrarlo al salir, o None si Streamlit no esta
    disponible; en ese caso la demo continua solo en consola sin crashear.
    """
    app_path = Path(__file__).resolve().parent / "dashboard" / "streamlit_app.py"
    try:
        proceso = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", str(app_path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print("[Dashboard] Abriendo en el navegador (http://localhost:8501)...")
        return proceso
    except Exception as exc:
        print(f"[Aviso] No se pudo iniciar el dashboard: {exc}")
        print("        La demo continua solo en consola.")
        return None


def _cerrar_dashboard(proceso: subprocess.Popen | None) -> None:
    if proceso is None:
        return
    proceso.terminate()
    try:
        proceso.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proceso.kill()


def main() -> None:
    preparar_nltk()
    stopwords = construir_stopwords()

    dashboard = _lanzar_dashboard()

    print("======== BOT MODERADOR - PIPELINE DE 5 PASOS ========")
    print("Escribe una frase (o 'salir'):")

    try:
        while True:
            try:
                frase = input("\n> ")
            except (KeyboardInterrupt, EOFError):
                print("\nSaliendo limpiamente.")
                break

            if frase.strip().lower() in {"salir", "exit", "quit"}:
                print("Saliendo limpiamente.")
                break

            try:
                procesar_frase(frase, stopwords)
            except Exception as exc:
                print(f"  [Aviso] No se pudo analizar esa entrada: {exc}")
                print("          Intenta con una frase con palabras analizables.")
    finally:
        _cerrar_dashboard(dashboard)


if __name__ == "__main__":
    main()
