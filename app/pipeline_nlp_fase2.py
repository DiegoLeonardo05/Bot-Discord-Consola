"""Demostracion autocontenida del pipeline NLP de Fase 2.

Este archivo no importa el motor real del bot. Su objetivo es mostrar, paso a
paso, como una frase ruidosa se transforma en un vector numerico para clase.
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer
from nltk.tokenize import word_tokenize


ORACIONES_PRUEBA = {
    "A": "¡¡Eres un imbécil!! 🤬 oye @usuario1 ya cállate, SIEMPRE fallas todo urgente!!! 💀",
    "B": "Hola!! por favor el sistema marca ALTA temperatura 🌡️ y falla urgente... revisar ya!!!!",
    "C": "jajaja eso 'no' es una amenaza... 😏 pero ya verás lo que te pasa si sigues así 🔪",
}

LETRAS_ESPANOL = "a-zA-ZáéíóúüñÁÉÍÓÚÜÑ"

VECTOR_MAP = {
    0: {
        "label": "X1 (toxicidad general)",
        "roots": {"imbecil", "idiot", "estup", "mald", "toxic", "basur"},
        "value": 1.0,
    },
    1: {
        "label": "X2 (obscenidad)",
        "roots": {"put", "cag", "mier", "pend", "cul", "zut"},
        "value": 1.0,
    },
    2: {
        "label": "X3 (amenaza explícita)",
        "roots": {"amenaz", "mat", "golp", "destruy", "muer", "veng"},
        "value": 1.0,
    },
    3: {
        "label": "X4 (falla técnica/temp)",
        "roots": {"temp", "fall", "error", "crit", "alt", "fal"},
        "value": 95.5,
    },
    4: {
        "label": "X5 (urgencia)",
        "roots": {"urg", "inmedi", "rapid", "ahor", "ya"},
        "value": 1.0,
    },
}


def preparar_nltk() -> None:
    """Descarga silenciosa de recursos usados por la demostracion."""
    recursos = {
        "punkt": "tokenizers/punkt",
        "punkt_tab": "tokenizers/punkt_tab",
        "stopwords": "corpora/stopwords",
    }

    for paquete, ruta in recursos.items():
        try:
            nltk.data.find(ruta)
        except LookupError:
            nltk.download(paquete, quiet=True)


def construir_stopwords() -> set[str]:
    stop_words_base = set(stopwords.words("spanish"))

    # Palabras vacias del dominio del bot moderador:
    # - saludos y muletillas: aparecen mucho en Discord, pero no expresan toxicidad.
    # - terminos operativos del bot: describen uso del sistema, no agresion.
    # - risas, verbos genericos y cuantificadores: aportan ruido conversacional.
    palabras_dominio_bot = {
        "hola",
        "oye",
        "favor",
        "usuario",
        "ayuda",
        "quiero",
        "sistema",
        "marca",
        "dar",
        "porfavor",
        "buenas",
        "hey",
        "jajaja",
        "jaja",
        "ja",
        "revisar",
        "ver",
        "mirar",
        "siempre",
        "todo",
        "solo",
        "bien",
    }

    return stop_words_base.union(palabras_dominio_bot)


def limpiar_con_regex(texto: str) -> list[tuple[str, str]]:
    pasos = []

    texto = texto.lower()
    pasos.append(("lowercase", texto))

    texto = re.sub(r"<@!?\d+>|@\w+", " ", texto)
    pasos.append(("eliminar menciones Discord", texto))

    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    pasos.append(("eliminar URLs", texto))

    texto = re.sub(rf"[^\x00-\x7FáéíóúüñÁÉÍÓÚÜÑ¿¡]", " ", texto)
    pasos.append(("eliminar emojis y Unicode no-alfanumérico", texto))

    texto = re.sub(rf"[^{LETRAS_ESPANOL}0-9\s]", " ", texto)
    texto = re.sub(r"\b\d+\b|_", " ", texto)
    pasos.append(("eliminar puntuación, símbolos y números sueltos", texto))

    texto = re.sub(rf"[^{LETRAS_ESPANOL}\s]", " ", texto)
    pasos.append(("conservar solo letras españolas y espacios", texto))

    texto = re.sub(r"\s+", " ", texto).strip()
    pasos.append(("eliminar espacios múltiples y trim", texto))

    return pasos


def tokenizar(texto_limpio: str) -> list[str]:
    return word_tokenize(texto_limpio, language="spanish")


def obtener_raices(tokens: list[str], todas_las_stopwords: set[str]) -> list[tuple[str, str]]:
    stemmer = SnowballStemmer("spanish")
    return [(token, stemmer.stem(token)) for token in tokens if token not in todas_las_stopwords]


def raiz_activa(raiz_generada: str, raices_objetivo: set[str]) -> str | None:
    for raiz_objetivo in sorted(raices_objetivo, key=len, reverse=True):
        if raiz_generada.startswith(raiz_objetivo):
            return raiz_objetivo
    return None


def vectorizar(raices: list[str]) -> tuple[list[float], dict[int, str]]:
    vector = [0.0, 0.0, 0.0, 0.0, 0.0]
    activaciones = {}

    for indice, config in VECTOR_MAP.items():
        for raiz in raices:
            activador = raiz_activa(raiz, config["roots"])
            if activador is not None:
                vector[indice] = config["value"]
                activaciones[indice] = activador
                break

    return vector, activaciones


def imprimir_encabezado() -> None:
    print("=" * 72)
    print("  PIPELINE NLP - BOT MODERADOR DE TOXICIDAD - FASE 2")
    print("=" * 72)


def imprimir_etapa(numero: int, nombre: str) -> None:
    print(f"\n── Etapa {numero}: {nombre} ──")


def imprimir_oracion(etiqueta: str, texto_crudo: str, todas_las_stopwords: set[str]) -> None:
    print("\n" + "=" * 72)
    print(f"[ORACIÓN {etiqueta}]")

    imprimir_etapa(1, "Oración de prueba")
    print(f'Texto crudo : "{texto_crudo}"')

    imprimir_etapa(2, "Limpieza con Regex")
    pasos_limpieza = limpiar_con_regex(texto_crudo)
    for nombre_paso, texto_paso in pasos_limpieza:
        print(f"{nombre_paso:<48}: \"{texto_paso}\"")
    texto_limpio = pasos_limpieza[-1][1]
    print(f'Texto limpio: "{texto_limpio}"')

    imprimir_etapa(3, "Tokenización")
    tokens = tokenizar(texto_limpio)
    print(f"Tokens ({len(tokens)}): {tokens}")

    imprimir_etapa(4, "Filtrado Stopwords")
    pares_token_raiz = obtener_raices(tokens, todas_las_stopwords)
    tokens_utiles = [token for token, _ in pares_token_raiz]
    print(f"Tokens útiles ({len(tokens_utiles)}): {tokens_utiles}")

    imprimir_etapa(5, "Stemming")
    raices = [raiz for _, raiz in pares_token_raiz]
    print(f"Raíces ({len(raices)}): {raices}")
    print("Tabla token → raíz:")
    for token, raiz in pares_token_raiz:
        print(f"  {token:<14} → {raiz}")

    imprimir_etapa(6, "Vectorización")
    vector, activaciones = vectorizar(raices)
    for indice, config in VECTOR_MAP.items():
        activado_por = activaciones.get(indice)
        detalle = f"   ← activado por: {activado_por}" if activado_por else ""
        print(f"{config['label']:<29} = {vector[indice]}{detalle}")
    print(f"\nVector final → {vector}")


def main() -> None:
    preparar_nltk()
    todas_las_stopwords = construir_stopwords()
    imprimir_encabezado()

    for etiqueta, texto_crudo in ORACIONES_PRUEBA.items():
        imprimir_oracion(etiqueta, texto_crudo, todas_las_stopwords)

    print("\n" + "=" * 72)


if __name__ == "__main__":
    main()
