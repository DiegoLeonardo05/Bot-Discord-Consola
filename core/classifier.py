from typing import Dict, List, Tuple, Set
from collections import defaultdict
from storage.paths import LEARNED_LEXICON_PATH, CUSTOM_LEXICON_PATH
from storage.json_store import load_json, save_json

CATEGORIAS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

GROSERIAS_MEXICANAS = {
    "pendejo": {
        "cats": ["insult", "toxic"], "severidad": 0.85,
        "variantes": ["pendej", "pendeja", "pendejos", "pendejas",
                      "pendejada", "pendejear", "apendejar",
                      "pndj", "pndja", "pndjs", "p3nd3jo", "p3nd3j4",
                      "pndjazo", "pinchependejo"],
    },
    "cabron": {
        "cats": ["insult", "toxic"], "severidad": 0.70,
        "variantes": ["cabrón", "cabrona", "cabrones", "cabronazo",
                      "kabron", "kbrn", "kbron", "k4br0n", "c4br0n",
                      "cabronsisimo", "encabronar"],
    },
    "pinche": {
        "cats": ["insult", "toxic"], "severidad": 0.55,
        "variantes": ["pinchi", "pnche", "pnch", "p1nch3", "pinch3"],
    },
    "puto": {
        "cats": ["insult", "toxic", "identity_hate"], "severidad": 0.85,
        "variantes": ["puta", "putos", "putas", "putito", "putita",
                      "putiza", "putazo", "ptm", "ptms", "ptmre",
                      "p4ut0", "pvto", "pvta", "p_uto", "p u t o",
                      "putisima", "putisimo"],
    },
    "mierda": {
        "cats": ["obscene", "toxic"], "severidad": 0.55,
        "variantes": ["mierd", "mrd", "mrds", "m13rda", "miercoles",
                      "mierdita", "mierdero"],
    },
    "chinga": {
        "cats": ["obscene", "toxic"], "severidad": 0.70,
        "variantes": ["chingar", "chingada", "chingadazo", "chingado",
                      "chinge", "chingue", "chingar", "chingada madre",
                      "chinga tu madre", "chingatumadre", "ctm", "ctmre",
                      "chgada", "chgadera", "chingue su madre"],
    },
    "verga": {
        "cats": ["obscene", "toxic"], "severidad": 0.75,
        "variantes": ["vrga", "vrg", "v3rg4", "berga", "vergueada",
                      "vergaso", "verguiza", "vergero", "v_erga"],
    },
    "joto": {
        "cats": ["insult", "identity_hate", "toxic"], "severidad": 0.90,
        "variantes": ["jota", "jotos", "jotito", "jotear", "j0t0", "h0t0"],
    },
    "marica": {
        "cats": ["insult", "identity_hate", "toxic"], "severidad": 0.90,
        "variantes": ["maricon", "maricón", "maricones", "maricona",
                      "m4r1c0n", "marik", "marikon"],
    },
    "naco": {
        "cats": ["insult", "toxic"], "severidad": 0.55,
        "variantes": ["naca", "nacos", "nacas", "nacote", "nacaza"],
    },
    "tonto": {
        "cats": ["insult", "toxic"], "severidad": 0.35,
        "variantes": ["tonta", "tontos", "tontas", "tontito", "tontorron"],
    },
    "tonteria": {
        "cats": ["insult", "toxic"], "severidad": 0.50,
        "variantes": ["tonterias", "tontería", "tonterías", "puras tonterias"],
    },
    "callate": {
        "cats": ["toxic"], "severidad": 0.50,
        "variantes": ["cállate", "callense", "cállense", "callate ya",
                      "ya callate", "ya cállate", "cierra la boca"],
    },
    "molestar": {
        "cats": ["toxic"], "severidad": 0.50,
        "variantes": ["molesta", "molestas", "molestando", "deja de molestar"],
    },
    "fastidiar": {
        "cats": ["toxic"], "severidad": 0.50,
        "variantes": ["fastidias", "fastidio", "fastidioso"],
    },
    "pesado": {
        "cats": ["toxic"], "severidad": 0.50,
        "variantes": ["pesada", "pesados", "pesadas", "que pesado eres"],
    },
    "culero": {
        "cats": ["insult", "obscene", "toxic"], "severidad": 0.65,
        "variantes": ["culera", "culeros", "culeras", "culerada", "culerito"],
    },
    "mamada": {
        "cats": ["obscene", "toxic"], "severidad": 0.60,
        "variantes": ["mamadas", "mamado", "mamados", "mamon", "mamón",
                      "mamona", "mamones", "mamapinga", "mames",
                      "no mames", "nmms", "nmmes", "no maaames"],
    },
    "joder": {
        "cats": ["obscene", "toxic"], "severidad": 0.45,
        "variantes": ["jode", "jodida", "jodido", "jodete", "jodanse",
                      "jdr", "j0d3r", "jodes"],
    },
    "hijodeputa": {
        "cats": ["insult", "obscene", "toxic"], "severidad": 0.95,
        "variantes": ["hijo de puta", "hdp", "hdpta", "hijoeputa",
                      "hijoputa", "hijueputa", "h1j0d3puta", "hp",
                      "hijo de la chingada", "hijo de su puta madre"],
    },
    "perra": {
        "cats": ["insult", "obscene", "toxic"], "severidad": 0.65,
        "variantes": ["perr@", "perras", "perro de mierda", "perr4"],
    },
    "tarado": {
        "cats": ["insult", "toxic"], "severidad": 0.50,
        "variantes": ["tarada", "tarados", "taradas", "retrasado",
                      "retardado", "retard"],
    },
    "imbecil": {
        "cats": ["insult", "toxic"], "severidad": 0.70,
        "variantes": ["imbécil", "imbeciles", "imbécilada", "1mb3c1l"],
    },
    "estupido": {
        "cats": ["insult", "toxic"], "severidad": 0.60,
        "variantes": ["estúpido", "estupida", "estúpida", "estupidos",
                      "estupidez", "3stupido", "stupid"],
    },
    "idiota": {
        "cats": ["insult", "toxic"], "severidad": 0.70,
        "variantes": ["idiotas", "idiotez", "id10ta", "1d10ta"],
    },
    "baboso": {
        "cats": ["insult", "toxic"], "severidad": 0.45,
        "variantes": ["babosa", "babosos", "babosada"],
    },
    "menso": {
        "cats": ["insult", "toxic"], "severidad": 0.40,
        "variantes": ["mensa", "mensos", "mensada"],
    },
    "wey": {
        "cats": ["toxic"], "severidad": 0.20,
        "variantes": ["güey", "guey", "wei", "weey", "weyy"],
    },
    "ojete": {
        "cats": ["insult", "obscene", "toxic"], "severidad": 0.60,
        "variantes": ["ojetes", "ojeton", "ojeta"],
    },
    "pajero": {
        "cats": ["insult", "obscene", "toxic"], "severidad": 0.60,
        "variantes": ["pajera", "pajeros", "pajearse", "pajiza"],
    },
    "huevon": {
        "cats": ["insult", "toxic"], "severidad": 0.35,
        "variantes": ["huevón", "huevona", "wevon", "huevones"],
    },
    "gilipollas": {
        "cats": ["insult", "toxic"], "severidad": 0.55,
        "variantes": ["gilipollez", "gilipollazo"],
    },
    "panocha": {
        "cats": ["obscene", "toxic"], "severidad": 0.65,
        "variantes": ["panocho", "panochas", "p4n0ch4"],
    },
    "chichona": {
        "cats": ["obscene", "toxic"], "severidad": 0.55,
        "variantes": ["chichón", "chichis", "chichotas"],
    },
    "culo": {
        "cats": ["obscene", "toxic"], "severidad": 0.40,
        "variantes": ["culito", "culazo", "culon", "culos"],
    },
    "chingadera": {
        "cats": ["obscene", "toxic"], "severidad": 0.50,
        "variantes": ["chingaderas", "chingadita", "chinguero"],
    },
    "mames": {
        "cats": ["obscene", "toxic"], "severidad": 0.40,
        "variantes": ["mamen", "mamando", "mamando verga", "no me mames"],
    },
    "matar": {
        "cats": ["threat", "severe_toxic", "toxic"], "severidad": 0.92,
        "variantes": ["matate", "mátate", "matense", "muerete", "muere",
                      "mueras", "mueran", "te mato", "los mato", "te voy a matar",
                      "ojala te mueras", "ojalá te mueras", "ojala te mueran",
                      "ojalá te mueran"],
    },
    "violar": {
        "cats": ["threat", "severe_toxic", "obscene", "toxic"], "severidad": 0.98,
        "variantes": ["violacion", "violación", "violador", "violen", "violenla",
                      "te voy a violar", "violadita"],
    },
    "suicidate": {
        "cats": ["threat", "severe_toxic", "toxic"], "severidad": 0.95,
        "variantes": ["suicídate", "suicidense", "matate", "kys",
                      "kill yourself", "k.y.s."],
    },
    "hackear": {
        "cats": ["threat", "toxic"], "severidad": 0.55,
        "variantes": ["hackeo", "hackeamos", "hackear", "h4ck", "doxear", "doxeo"],
    },
    "negro": {
        "cats": ["identity_hate", "toxic"], "severidad": 0.70,
        "variantes": ["negrito", "negros", "negrata", "mayate"],
    },
    "indio": {
        "cats": ["identity_hate", "toxic"], "severidad": 0.60,
        "variantes": ["indios", "indígena", "naco indio"],
    },
    "frijolero": {
        "cats": ["identity_hate", "insult", "toxic"], "severidad": 0.70,
        "variantes": ["frijolera", "frijoleros", "frijoleras"],
    },
}

GROSERIAS_SPANGLISH = {
    "fuck":     {"cats": ["obscene", "toxic"], "severidad": 0.60,
                 "variantes": ["fucker", "fucking", "fuk", "fck", "f*ck",
                               "fkn", "fking", "fucks", "fak"]},
    "shit":     {"cats": ["obscene", "toxic"], "severidad": 0.45,
                 "variantes": ["shitty", "sh1t", "sht", "bullshit", "bs"]},
    "bitch":    {"cats": ["insult", "obscene", "toxic"], "severidad": 0.75,
                 "variantes": ["bitches", "b1tch", "bich", "biatch", "btch"]},
    "asshole":  {"cats": ["insult", "obscene", "toxic"], "severidad": 0.75,
                 "variantes": ["assholes", "a$$hole", "ass hole", "@sshole"]},
    "dick":     {"cats": ["obscene", "toxic"], "severidad": 0.55,
                 "variantes": ["dickhead", "d1ck", "dik", "dickface"]},
    "retard":   {"cats": ["insult", "toxic"], "severidad": 0.75,
                 "variantes": ["retarded", "retards", "r3t4rd"]},
    "nigga":    {"cats": ["identity_hate", "toxic"], "severidad": 0.95,
                 "variantes": ["nigger", "n1gg4", "n1gger", "nigs"]},
    "faggot":   {"cats": ["identity_hate", "insult", "toxic"], "severidad": 0.95,
                 "variantes": ["fag", "fags", "f4ggot", "faggit"]},
    "stfu":     {"cats": ["insult", "toxic"], "severidad": 0.50,
                 "variantes": ["shutup", "shut up", "shut the fuck up"]},
    "kys":      {"cats": ["threat", "severe_toxic", "toxic"], "severidad": 0.95,
                 "variantes": ["kill yourself", "k.y.s", "k y s"]},
    "wtf":      {"cats": ["obscene"], "severidad": 0.25,
                 "variantes": ["what the fuck", "wth"]},
    "noob":     {"cats": ["insult"], "severidad": 0.30,
                 "variantes": ["n00b", "newb", "noobs"]},
}

LEXICO_PLANO: Dict[str, Tuple[str, dict]] = {}


def _construir_indice_plano():
    for fuente in (GROSERIAS_MEXICANAS, GROSERIAS_SPANGLISH):
        for lema, datos in fuente.items():
            LEXICO_PLANO[lema] = (lema, datos)
            for var in datos["variantes"]:
                LEXICO_PLANO[var.lower()] = (lema, datos)


BLACKLIST_APRENDIZAJE = {
    "eres", "estas", "estoy", "somos", "sois", "siendo", "esta", "este",
    "callate", "calla", "calle", "cierra", "deja", "para", "ven", "vete",
    "nadie", "alguien", "todos", "nada", "algo", "siempre", "nunca",
    "aqui", "alli", "alla", "donde", "cuando", "como", "que", "quien",
    "voy", "vamos", "vas", "vienen", "venir", "ir", "ido", "fui", "fue",
    "hace", "haces", "hago", "haga", "hacer", "hecho", "tenia", "tener",
    "tiene", "tengo", "tenemos", "tienen", "puede", "pueden", "podemos",
    "sabe", "saben", "sabes", "sabia", "saber", "sabido",
    "quiere", "quieren", "quiero", "queremos", "querer", "querido",
    "dice", "dicen", "dijo", "dije", "decir", "dicho",
    "mejor", "peor", "bueno", "mala", "mucho", "poco", "tanto", "tan",
    "otra", "otro", "mismo", "misma", "tambien", "solo", "porque",
    "ya", "aun", "todavia", "ahora", "antes", "despues", "luego",
    "team", "equipo", "juego", "partida", "servidor", "canal",
    "broma", "chiste", "hermano", "amigo", "wey", "vato", "pana",
    "aporta", "aportas", "aguanta", "aguantar", "perdimos", "ganamos",
    "lerdo", "boludo",
}

UMBRAL_APRENDIZAJE_FREQ = 3
UMBRAL_APRENDIZAJE_SCORE = 0.50


class AprendizajeIncremental:
    def __init__(self):
        self.candidatos: Dict[str, Dict] = defaultdict(
            lambda: {"freq": 0, "scores": [], "ejemplos": []})
        self.vocabulario_aprendido: Dict[str, Dict] = {}
        self._cargar()

    def _cargar(self):
        self.vocabulario_aprendido = load_json(LEARNED_LEXICON_PATH, {})
        for tok, datos in self.vocabulario_aprendido.items():
            LEXICO_PLANO[tok] = (tok, datos)

    def _guardar(self):
        save_json(LEARNED_LEXICON_PATH, self.vocabulario_aprendido)

    def registrar(self, nlp_result: Dict, scores: Dict[str, float]) -> List[str]:
        max_score = max(scores.values())
        if max_score < UMBRAL_APRENDIZAJE_SCORE:
            return []

        nuevas = []
        for tok in nlp_result["tokens_sin_stopwords"]:
            if (tok in LEXICO_PLANO
                    or tok in BLACKLIST_APRENDIZAJE
                    or len(tok) < 4
                    or tok.isdigit()):
                continue

            self.candidatos[tok]["freq"] += 1
            self.candidatos[tok]["scores"].append(max_score)
            ejemplo = nlp_result["texto_original"][:80]
            if ejemplo not in self.candidatos[tok]["ejemplos"]:
                self.candidatos[tok]["ejemplos"].append(ejemplo)

            if (self.candidatos[tok]["freq"] >= UMBRAL_APRENDIZAJE_FREQ
                    and tok not in self.vocabulario_aprendido):
                severidad_estimada = round(
                    sum(self.candidatos[tok]["scores"])
                    / len(self.candidatos[tok]["scores"]) * 0.7, 2)
                datos = {
                    "cats":      ["toxic"],
                    "severidad": severidad_estimada,
                    "variantes": [],
                    "aprendida": True,
                    "freq":      self.candidatos[tok]["freq"],
                    "ejemplos":  self.candidatos[tok]["ejemplos"][:3],
                }
                self.vocabulario_aprendido[tok] = datos
                LEXICO_PLANO[tok] = (tok, datos)
                nuevas.append(tok)

        if nuevas:
            self._guardar()
        return nuevas

    def reporte(self) -> str:
        lineas = []
        lineas.append(f"  Candidatos en seguimiento: {len(self.candidatos)}")
        lineas.append(f"  Vocabulario aprendido    : {len(self.vocabulario_aprendido)}")
        if self.vocabulario_aprendido:
            lineas.append("\n  Palabras aprendidas:")
            for tok, datos in self.vocabulario_aprendido.items():
                lineas.append(f"    • {tok:<15} (freq={datos['freq']}, "
                              f"sev={datos['severidad']})")
        return "\n".join(lineas)


class GestorLexico:
    def __init__(self):
        self.lexico_personal: Dict[str, Dict] = {}
        self.palabras_suspendidas: Set[str] = set()
        self._cargar()

    def _cargar(self):
        data = load_json(CUSTOM_LEXICON_PATH, {"palabras": {}, "suspendidas": []})
        self.lexico_personal = data.get("palabras", {})
        self.palabras_suspendidas = set(data.get("suspendidas", []))
        for lema, datos in self.lexico_personal.items():
            if lema not in self.palabras_suspendidas:
                LEXICO_PLANO[lema] = (lema, datos)
                for var in datos.get("variantes", []):
                    LEXICO_PLANO[var.lower()] = (lema, datos)

    def _guardar(self):
        save_json(CUSTOM_LEXICON_PATH, {
            "palabras":    self.lexico_personal,
            "suspendidas": sorted(self.palabras_suspendidas),
        })

    def agregar(self, lema: str, categorias: List[str], severidad: float,
                variantes: List[str] = None, aprendizaje_ref=None) -> str:
        lema = lema.lower().strip()
        if not lema:
            return "❌ Lema vacío."
        if lema in LEXICO_PLANO and lema not in self.palabras_suspendidas:
            return f"⚠ '{lema}' ya existe en el léxico."

        cats_validas = [c for c in categorias if c in CATEGORIAS]
        if not cats_validas:
            return f"❌ Ninguna categoría válida. Usa: {', '.join(CATEGORIAS)}"
        severidad = max(0.0, min(1.0, severidad))

        datos = {
            "cats":       cats_validas,
            "severidad":  severidad,
            "variantes":  [v.lower().strip() for v in (variantes or []) if v.strip()],
            "personal":   True,
        }
        self.lexico_personal[lema] = datos
        self.palabras_suspendidas.discard(lema)
        LEXICO_PLANO[lema] = (lema, datos)
        for var in datos["variantes"]:
            LEXICO_PLANO[var] = (lema, datos)
        self._guardar()
        return (f"✅ '{lema}' agregada. Categorías: {cats_validas}. "
                f"Severidad: {severidad}. Variantes: {len(datos['variantes'])}")

    def suspender(self, lema: str) -> str:
        lema = lema.lower().strip()
        if lema not in LEXICO_PLANO:
            return f"❌ '{lema}' no está en el léxico."
        if lema in self.palabras_suspendidas:
            return f"⚠ '{lema}' ya está suspendida."

        _, datos = LEXICO_PLANO[lema]
        self.palabras_suspendidas.add(lema)
        LEXICO_PLANO.pop(lema, None)
        for var in datos.get("variantes", []):
            LEXICO_PLANO.pop(var.lower(), None)
        self._guardar()
        return f"⏸  '{lema}' suspendida. El bot dejará de detectarla."

    def reactivar(self, lema: str, aprendizaje_ref=None) -> str:
        lema = lema.lower().strip()
        if lema not in self.palabras_suspendidas:
            return f"⚠ '{lema}' no está suspendida."

        datos = None
        if lema in self.lexico_personal:
            datos = self.lexico_personal[lema]
        elif lema in GROSERIAS_MEXICANAS:
            datos = GROSERIAS_MEXICANAS[lema]
        elif lema in GROSERIAS_SPANGLISH:
            datos = GROSERIAS_SPANGLISH[lema]
        elif aprendizaje_ref and lema in aprendizaje_ref.vocabulario_aprendido:
            datos = aprendizaje_ref.vocabulario_aprendido[lema]

        if not datos:
            return f"❌ No se encontraron datos de '{lema}' para reactivar."

        self.palabras_suspendidas.discard(lema)
        LEXICO_PLANO[lema] = (lema, datos)
        for var in datos.get("variantes", []):
            LEXICO_PLANO[var.lower()] = (lema, datos)
        self._guardar()
        return f"▶  '{lema}' reactivada."

    def eliminar(self, lema: str, aprendizaje_ref=None) -> str:
        lema = lema.lower().strip()

        if lema in GROSERIAS_MEXICANAS or lema in GROSERIAS_SPANGLISH:
            return (f"⚠ '{lema}' es parte del léxico base. "
                    f"Solo puede suspenderse, no eliminarse.")

        elim = False
        if lema in self.lexico_personal:
            datos = self.lexico_personal.pop(lema)
            for var in datos.get("variantes", []):
                LEXICO_PLANO.pop(var.lower(), None)
            elim = True
        if aprendizaje_ref and lema in aprendizaje_ref.vocabulario_aprendido:
            del aprendizaje_ref.vocabulario_aprendido[lema]
            aprendizaje_ref._guardar()
            elim = True
        LEXICO_PLANO.pop(lema, None)
        self.palabras_suspendidas.discard(lema)

        if not elim:
            return f"❌ '{lema}' no existe en léxico personalizado ni aprendido."

        self._guardar()
        return f"🗑  '{lema}' eliminada permanentemente."

    def buscar(self, termino: str, aprendizaje_ref=None) -> str:
        termino = termino.lower().strip()
        encontrados = []

        if termino in LEXICO_PLANO:
            lema, datos = LEXICO_PLANO[termino]
            origen = self._origen(lema, aprendizaje_ref)
            encontrados.append((lema, datos, "activa", origen))

        if termino in self.palabras_suspendidas:
            datos = (self.lexico_personal.get(termino)
                     or GROSERIAS_MEXICANAS.get(termino)
                     or GROSERIAS_SPANGLISH.get(termino)
                     or (aprendizaje_ref.vocabulario_aprendido.get(termino, {}) if aprendizaje_ref else {}))
            encontrados.append((termino, datos, "suspendida", self._origen(termino, aprendizaje_ref)))

        if not encontrados:
            return f"❌ '{termino}' no se encontró."

        lineas = []
        for lema, datos, estado, origen in encontrados:
            lineas.append(f"  📌 {lema}  [{estado}, {origen}]")
            lineas.append(f"     Categorías: {datos.get('cats', [])}")
            lineas.append(f"     Severidad : {datos.get('severidad', '-')}")
            vars_ = datos.get("variantes", [])
            if vars_:
                lineas.append(f"     Variantes : {vars_[:8]}"
                              + (f" ...(+{len(vars_)-8} más)" if len(vars_) > 8 else ""))
        return "\n".join(lineas)

    def _origen(self, lema: str, aprendizaje_ref=None) -> str:
        if lema in GROSERIAS_MEXICANAS:        return "base MX"
        if lema in GROSERIAS_SPANGLISH:        return "base spanglish"
        if lema in self.lexico_personal:       return "personalizada"
        if aprendizaje_ref and lema in aprendizaje_ref.vocabulario_aprendido: return "aprendida"
        return "desconocido"

    def listar(self, filtro: str = "todas", aprendizaje_ref=None) -> str:
        lineas = []
        if filtro in ("todas", "base"):
            lineas.append(f"\n  🇲🇽 LÉXICO BASE MX ({len(GROSERIAS_MEXICANAS)}):")
            for lema in sorted(GROSERIAS_MEXICANAS):
                suspended = " [SUSPENDIDA]" if lema in self.palabras_suspendidas else ""
                lineas.append(f"     • {lema}{suspended}")
            lineas.append(f"\n  🌐 LÉXICO BASE SPANGLISH ({len(GROSERIAS_SPANGLISH)}):")
            for lema in sorted(GROSERIAS_SPANGLISH):
                suspended = " [SUSPENDIDA]" if lema in self.palabras_suspendidas else ""
                lineas.append(f"     • {lema}{suspended}")

        if filtro in ("todas", "personalizadas"):
            lineas.append(f"\n  ✏️  LÉXICO PERSONALIZADO ({len(self.lexico_personal)}):")
            for lema, datos in sorted(self.lexico_personal.items()):
                suspended = " [SUSPENDIDA]" if lema in self.palabras_suspendidas else ""
                lineas.append(f"     • {lema} (sev={datos['severidad']}){suspended}")

        if filtro in ("todas", "aprendidas"):
            vocab = aprendizaje_ref.vocabulario_aprendido if aprendizaje_ref else {}
            lineas.append(f"\n  📚 LÉXICO APRENDIDO ({len(vocab)}):")
            for lema, datos in sorted(vocab.items()):
                lineas.append(f"     • {lema} (freq={datos['freq']}, "
                              f"sev={datos['severidad']})")

        if filtro == "suspendidas":
            lineas.append(f"\n  ⏸  PALABRAS SUSPENDIDAS ({len(self.palabras_suspendidas)}):")
            for lema in sorted(self.palabras_suspendidas):
                lineas.append(f"     • {lema}")

        return "\n".join(lineas) if lineas else "  (vacío)"


def clasificar_ml(nlp_result: Dict) -> Dict[str, float]:
    scores = {cat: 0.01 for cat in CATEGORIAS}

    for match in nlp_result["matches_lexico"]:
        sev = match["severidad"]
        for cat in match["cats"]:
            if cat in scores:
                scores[cat] = max(scores[cat], sev)

    tokens_total = max(len(nlp_result["tokens_sin_stopwords"]), 1)
    densidad = len(nlp_result["matches_lexico"]) / tokens_total
    if densidad > 0.4:
        scores["toxic"] = min(scores["toxic"] + densidad * 0.3, 0.99)
        scores["severe_toxic"] = min(scores["severe_toxic"] + densidad * 0.4, 0.99)

    for descripcion, sev, cats in nlp_result["doble_sentido"]:
        for cat in cats:
            if cat in scores:
                scores[cat] = max(scores[cat], sev)

    if nlp_result["es_humor_negro"]:
        tema = nlp_result["tema_humor_negro"]
        amplificacion = {
            "muerte": 0.55, "suicidio": 0.75, "tragedia": 0.70,
            "discrimina": 0.85, "menores": 0.90,
        }.get(tema, 0.50)
        scores["toxic"] = max(scores["toxic"], amplificacion)
        if tema == "discrimina":
            scores["identity_hate"] = max(scores["identity_hate"], 0.75)
        if tema == "menores":
            scores["severe_toxic"] = max(scores["severe_toxic"], 0.85)
        if tema in ("suicidio", "muerte"):
            scores["threat"] = max(scores["threat"], 0.50)

    return {k: round(v, 3) for k, v in scores.items()}


_construir_indice_plano()
