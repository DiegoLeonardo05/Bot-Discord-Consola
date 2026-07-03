import re
import unicodedata
from typing import Dict, List, Tuple, Set

STOPWORDS_ES = {
    "a", "al", "ante", "bajo", "con", "de", "del", "desde", "el", "ella",
    "ello", "ellos", "ellas", "en", "entre", "era", "es", "esa", "ese",
    "eso", "esta", "este", "esto", "fue", "han", "has", "hay", "la", "las",
    "le", "les", "lo", "los", "me", "mi", "muy", "no", "nos", "o", "para",
    "pero", "por", "que", "se", "si", "sin", "sobre", "su", "sus", "te",
    "tu", "tus", "un", "una", "uno", "unos", "unas", "y", "ya", "yo",
}

STOPWORDS_EN = {
    "the", "is", "a", "an", "and", "or", "to", "of", "in", "for",
    "on", "at", "with", "i", "you", "he", "she", "we", "they", "it",
    "this", "that", "are", "was", "were", "be", "been", "being",
}

LEET_MAP = str.maketrans({"4": "a", "3": "e", "1": "i", "0": "o",
                          "5": "s", "7": "t", "$": "s", "@": "a"})


def normalizar_unicode(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    sin_tildes = "".join(c for c in nfkd if not unicodedata.combining(c))
    return sin_tildes.lower()


def desofuscar_leet(token: str) -> str:
    return token.translate(LEET_MAP)


def colapsar_repeticiones(token: str) -> str:
    return re.sub(r"(.)\1{2,}", r"\1", token)


def desespaciar(texto: str) -> str:
    return re.sub(r"\b((?:\w\s){2,}\w)\b",
                  lambda m: m.group(1).replace(" ", ""), texto)


def levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1,
                            prev[j] + (c1 != c2)))
        prev = curr
    return prev[len(s2)]


def buscar_en_lexico(token: str, lexico_plano: Dict, groserias_mexicanas: Dict) -> Tuple[str, dict, str]:
    """Busca un token en el léxico con una cascada estable de detección.

    El orden va de la coincidencia más confiable a la más aproximada:
    primero exacta, luego leet, después distancia de edición, después
    repetición y finalmente leet combinado con repetición. Ese orden importa
    porque evita que una aproximación gane cuando existe una coincidencia más
    precisa para el mismo token.
    """
    # 1. Exacto: el token ya está tal cual en el índice plano del léxico.
    if token in lexico_plano:
        lema, datos = lexico_plano[token]
        return lema, datos, "exacto"

    # 2. Leet: se deshacen sustituciones como 1/3/0 antes de buscar.
    desofuscado = desofuscar_leet(token)
    if desofuscado != token and desofuscado in lexico_plano:
        lema, datos = lexico_plano[desofuscado]
        return lema, datos, "leet"

    # 3. Levenshtein: tolera un error de tipeo en tokens y lemas largos.
    if len(token) >= 4:
        for lema in groserias_mexicanas:
            d = levenshtein(token, lema)
            if d <= 1 and len(lema) >= 5:
                return lema, groserias_mexicanas[lema], "levenshtein"
            d_des = levenshtein(desofuscado, lema)
            if d_des <= 1 and len(lema) >= 5:
                return lema, groserias_mexicanas[lema], "leet+lev"

    # 4. Repetición: colapsa letras repetidas solo para consultar el léxico.
    colapsado = colapsar_repeticiones(token)
    if colapsado != token and colapsado in lexico_plano:
        lema, datos = lexico_plano[colapsado]
        return lema, datos, "repeticion"

    # 5. Leet + repetición: combina ambas normalizaciones como último intento.
    colapsado_leet = colapsar_repeticiones(desofuscar_leet(token))
    if colapsado_leet != token and colapsado_leet in lexico_plano:
        lema, datos = lexico_plano[colapsado_leet]
        return lema, datos, "leet+repeticion"

    return "", None, ""


def preprocesar_nlp(texto: str, lexico_plano: Dict, groserias_mexicanas: Dict,
                    groserias_spanglish: Dict, detectar_doble_sentido_fn,
                    detectar_humor_negro_fn) -> Dict:
    texto_desespaciado = desespaciar(texto)
    texto_normalizado = normalizar_unicode(texto_desespaciado)
    texto_limpio = re.sub(r"@\w+", "", texto_normalizado)
    texto_limpio = re.sub(r"https?://\S+", "", texto_limpio)
    texto_para_tokens = re.sub(r"[^a-z0-9\s]", " ", texto_limpio)

    tokens_raw = [t for t in texto_para_tokens.split() if t]
    tokens_sin_sw = [t for t in tokens_raw
                     if t not in STOPWORDS_ES and t not in STOPWORDS_EN]

    matches_lexico = []
    tokens_canonicos = []
    metodos_deteccion = []

    for tok in tokens_sin_sw:
        lema, datos, metodo = buscar_en_lexico(tok, lexico_plano, groserias_mexicanas)
        if datos:
            matches_lexico.append({
                "original":  tok,
                "lema":      lema,
                "cats":      datos["cats"],
                "severidad": datos["severidad"],
                "metodo":    metodo,
            })
            tokens_canonicos.append(lema)
            metodos_deteccion.append(metodo)
        else:
            tokens_canonicos.append(tok)

    doble_sentido = detectar_doble_sentido_fn(texto)
    es_humor_negro, tema_humor = detectar_humor_negro_fn(tokens_sin_sw, texto)

    es_spanglish = bool(
        any(t in STOPWORDS_EN for t in tokens_raw)
        and any(t in STOPWORDS_ES for t in tokens_raw)
    ) or any(m["lema"] in groserias_spanglish for m in matches_lexico)

    return {
        "texto_original":      texto,
        "texto_normalizado":   texto_normalizado,
        "tokens_raw":          tokens_raw,
        "tokens_sin_stopwords": tokens_sin_sw,
        "matches_lexico":      matches_lexico,
        "tokens_canonicos":    tokens_canonicos,
        "metodos_deteccion":   metodos_deteccion,
        "doble_sentido":       doble_sentido,
        "es_humor_negro":      es_humor_negro,
        "tema_humor_negro":    tema_humor,
        "es_spanglish":        es_spanglish,
    }
