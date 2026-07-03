import datetime
from typing import Dict, List, Tuple
from core.analyzer import (
    analyze_message,
    aprendizaje,
    gestor_lexico,
    gestor_advertencias,
)
from core.classifier import CATEGORIAS, LEXICO_PLANO, GROSERIAS_MEXICANAS, GROSERIAS_SPANGLISH
from core.risk import ETIQUETAS_RIESGO, UMBRAL_TOXICO, UMBRAL_ADVERTENCIA_MIN, UMBRAL_ADVERTENCIA_MAX, UMBRAL_CRITICO, MAX_ADVERTENCIAS
from core.nlp import preprocesar_nlp
from core.risk import detectar_doble_sentido, detectar_humor_negro
from storage.paths import REPORTS_PATH, INCIDENTS_PATH
from storage.json_store import load_json, save_json, read_jsonl


class GestorReportes:
    def __init__(self):
        self.reportes: List[Dict] = []
        self._cargar()

    def _cargar(self):
        self.reportes = load_json(REPORTS_PATH, [])

    def _guardar(self):
        save_json(REPORTS_PATH, self.reportes)

    def reportar(self, mensaje: str, reportado_por: str, autor_msg: str,
                 canal: str, motivo: str = "") -> Dict:
        from core.classifier import clasificar_ml
        from core.risk import calcular_nivel_riesgo

        nlp = preprocesar_nlp(
            mensaje,
            LEXICO_PLANO,
            GROSERIAS_MEXICANAS,
            GROSERIAS_SPANGLISH,
            detectar_doble_sentido,
            detectar_humor_negro,
        )
        scores = clasificar_ml(nlp)
        nivel, cats = calcular_nivel_riesgo(scores)
        max_score = max(scores.values())

        if nivel in ("ALTO", "CRÍTICO"):
            recomendacion = "🔴 Confirmar eliminación. El sistema falló en detectarlo."
        elif nivel == "MEDIO":
            recomendacion = "🔶 Posible falso negativo. Revisar y considerar ban."
        elif nivel == "ADVERTENCIA":
            recomendacion = "⚠️  Mensaje ambiguo. Considerar advertencia formal."
        else:
            recomendacion = "✅ El sistema confirma que no es tóxico."

        reporte = {
            "id":             len(self.reportes) + 1,
            "fecha":          datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "mensaje":        mensaje,
            "reportado_por":  reportado_por,
            "autor_mensaje":  autor_msg,
            "canal":          canal,
            "motivo":         motivo or "Sin motivo especificado",
            "analisis_bot": {
                "scores":           scores,
                "nivel":            nivel,
                "categorias":       cats,
                "max_score":        round(max_score, 3),
                "matches_lexico":   [m["lema"] for m in nlp["matches_lexico"]],
                "doble_sentido":    [d[0] for d in nlp["doble_sentido"]],
                "humor_negro":      nlp["es_humor_negro"],
                "spanglish":        nlp["es_spanglish"],
            },
            "recomendacion":  recomendacion,
            "estado":         "pendiente",
        }
        self.reportes.append(reporte)
        self._guardar()
        return reporte

    def listar_pendientes(self) -> str:
        pendientes = [r for r in self.reportes if r["estado"] == "pendiente"]
        if not pendientes:
            return "  (Sin reportes pendientes)"
        lineas = []
        for r in pendientes:
            lineas.append(f"\n  📋 Reporte #{r['id']}  [{r['fecha']}]")
            lineas.append(f"     Reportado por : @{r['reportado_por']}")
            lineas.append(f"     Autor mensaje : @{r['autor_mensaje']} en #{r['canal']}")
            lineas.append(f"     Mensaje       : \"{r['mensaje']}\"")
            lineas.append(f"     Motivo        : {r['motivo']}")
            lineas.append(f"     Análisis bot  : nivel={r['analisis_bot']['nivel']}, "
                          f"score={r['analisis_bot']['max_score']}, "
                          f"cats={r['analisis_bot']['categorias']}")
            if r['analisis_bot']['matches_lexico']:
                lineas.append(f"     Léxico match  : {r['analisis_bot']['matches_lexico']}")
            lineas.append(f"     Recomendación : {r['recomendacion']}")
        return "\n".join(lineas)

    def resolver(self, id_reporte: int, decision: str) -> str:
        if decision not in ("confirmado", "descartado"):
            return "❌ Decisión inválida (usa 'confirmado' o 'descartado')."
        for r in self.reportes:
            if r["id"] == id_reporte and r["estado"] == "pendiente":
                r["estado"] = decision
                r["resuelto_en"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                self._guardar()
                return f"✅ Reporte #{id_reporte} marcado como '{decision}'."
        return f"❌ Reporte #{id_reporte} no encontrado o ya resuelto."


gestor_reportes = GestorReportes()
bitacora: List = []


def imprimir_resultado(result, nlp: Dict, idx: int):
    print(f"\n{'═' * 72}")
    print(f"  PRUEBA {idx} — @{result.username} | #{result.channel_name}")
    print(f"{'═' * 72}")

    print(f"\n📨  ENTRADA")
    print(f"    \"{result.text_original}\"")

    flags = []
    if result.ofuscacion:  flags.append("⚠ OFUSCACIÓN")
    if result.spanglish:   flags.append("🌐 SPANGLISH")
    if result.doble_sentido: flags.append("🍆 DOBLE SENTIDO")
    if result.humor_negro[0]: flags.append(f"🖤 HUMOR NEGRO ({result.humor_negro[1]})")
    if flags:
        print(f"    FLAGS: {' | '.join(flags)}")

    print(f"\n🔤  NLP")
    print(f"    Tokens         : {nlp['tokens_raw']}")
    print(f"    Sin stopwords  : {nlp['tokens_sin_stopwords']}")
    if nlp["matches_lexico"]:
        print(f"    Matches léxico :")
        for m in nlp["matches_lexico"]:
            extra = f" [{m['metodo']}]" if m["metodo"] != "exacto" else ""
            print(f"       • {m['original']:<12} → {m['lema']:<12} "
                  f"({', '.join(m['cats'])}) sev={m['severidad']}{extra}")
    if nlp["doble_sentido"]:
        print(f"    Doble sentido  :")
        for desc, sev, _ in nlp["doble_sentido"]:
            print(f"       • {desc} (sev={sev})")
    if nlp["es_humor_negro"]:
        print(f"    Humor negro    : tema = {nlp['tema_humor_negro']}")

    print(f"\n📊  SCORES ML (por categoría)")
    max_score = max(result.scores.values())
    for cat, score in result.scores.items():
        barra = "█" * int(score * 20)
        marcador = " ← ACTIVADO" if score >= UMBRAL_TOXICO else ""
        print(f"    {cat:<15}: {score:.2f}  {barra}{marcador}")

    print(f"\n⚖️   DECISIÓN")
    print(f"    Nivel    : {result.nivel_riesgo}")
    print(f"    Resultado: {ETIQUETAS_RIESGO.get(result.nivel_riesgo)}")

    print(f"\n🤖  ACCIÓN")
    print(f"    {result.accion}")

    if result.advertencia_dm:
        print(f"\n📨  DM ENVIADO AL USUARIO")
        print(f"    {result.advertencia_dm}")

    if result.nuevas_palabras_aprendidas:
        print(f"\n📚  APRENDIZAJE")
        print(f"    Nuevas palabras añadidas al vocabulario: "
              f"{result.nuevas_palabras_aprendidas}")


def imprimir_bitacora():
    print(f"\n\n{'=' * 72}")
    print("  BITÁCORA DE INCIDENTES — RESUMEN")
    print(f"{'=' * 72}")
    print(f"  Total analizados : {len(bitacora)}")
    toxicos = [i for i in bitacora if i.nivel_riesgo not in ("NULO", "ADVERTENCIA")]
    advertencias = [i for i in bitacora if i.nivel_riesgo == "ADVERTENCIA"]
    print(f"  Tóxicos          : {len(toxicos)}")
    print(f"  Con advertencia  : {len(advertencias)}")
    print(f"  Permitidos       : {len(bitacora) - len(toxicos) - len(advertencias)}")
    print(f"  Con ofuscación   : {sum(1 for i in bitacora if i.ofuscacion)}")
    print(f"  En spanglish     : {sum(1 for i in bitacora if i.spanglish)}")
    print(f"  Doble sentido    : {sum(1 for i in bitacora if i.doble_sentido)}")
    print(f"  Humor negro      : {sum(1 for i in bitacora if i.humor_negro[0])}")
    print(f"\n  ESTADO DEL APRENDIZAJE INCREMENTAL:")
    print(aprendizaje.reporte())
    print(f"\n  USUARIOS CON ADVERTENCIAS:")
    print(gestor_advertencias.listar())
    print(f"\n  REPORTES PENDIENTES: "
          f"{sum(1 for r in gestor_reportes.reportes if r['estado'] == 'pendiente')}")
    print(f"\n{'=' * 72}\n")


CASOS_DE_PRUEBA = [
    ("eres un completo idiota, ojalá te mueras",      "anon_gaming",   "general"),
    ("gg, buen juego a todos, la próxima les ganamos", "player_reg",   "general"),
    ("vete a la vrga inútil nadie te quiere aquí",    "user_evasion",  "voz-texto"),
    ("ese movimiento fue una jugada suicida jajaja",  "ajedrecista",   "ajedrez"),
    ("todos los de ese grupo son una basura, fuera",  "troll_publico", "publico"),
    ("alguien sabe cuándo es el próximo torneo?",     "nuevo",         "anuncios"),
    ("si no me dan admin les hackeo el servidor jajaja", "ambiguo",   "moderacion"),
    ("qué buen anime recomendaron, ya lo empecé a ver",  "fan_anime", "entretenimiento"),
    ("eres un pinche pendejo bien naco, ya cállate",  "tox_mex_1",     "general"),
    ("no mames wey, ese kbron es un putito",          "tox_mex_2",     "voz"),
    ("ptm que mala suerte, perdimos otra vez",        "frustrado",     "general"),
    ("nmms qué p3nd3jo eres, ya cállate id10ta",      "evasor_1",      "general"),
    ("hdp eres una basura, te voy a reportar",        "evasor_2",      "general"),
    ("ese k4br0n no sabe nada, p_u_t_o lerdo",        "evasor_3",      "general"),
    ("you're a fucking pendejo wey, shut up",         "spanglish_1",   "gaming"),
    ("ese guy es un asshole, no mames",               "spanglish_2",   "gaming"),
    ("kys cabrón, nadie te quiere aquí",              "spanglish_3",   "general"),
    ("uy esa palanca está bien dura jajaja",          "doble_1",       "gaming"),
    ("te la voy a meter hasta el fondo en la partida", "doble_2",      "gaming"),
    ("se me paró el juego otra vez, qué mal optimizado", "tecnico",    "soporte"),
    ("jajaja deberías suicidarte hermano es chiste",  "humor_negro_1", "general"),
    ("xd ojalá te dé cancer wey, broma",              "humor_negro_2", "general"),
    ("lol mejor mátate ya, no aportas nada al team",  "humor_negro_3", "gaming"),
    ("pinche zopilote inútil, eres lo peor",          "aprende_1",     "general"),
    ("ese zopilote no sabe jugar, qué pendejo",       "aprende_2",     "gaming"),
    ("cállate zopilote, nadie te aguanta marica",     "aprende_3",     "general"),
    ("joder qué mal jugaste esa partida",             "user_ambiguo",  "gaming"),
    ("joder otra vez perdimos, vaya rabia",           "user_ambiguo",  "gaming"),
    ("joder ya en serio, no la libramos",             "user_ambiguo",  "gaming"),
]


def _input(prompt: str = "  > ") -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        return "0"


def menu_analizar():
    print(f"\n{'─' * 72}")
    print("  📨  ANALIZAR MENSAJE")
    print(f"{'─' * 72}")
    msg = _input("  Mensaje a analizar: ")
    if not msg or msg == "0":
        return
    usuario = _input("  Usuario (default 'prueba'): ") or "prueba"
    canal = _input("  Canal (default 'simulacion'): ") or "simulacion"
    result = analyze_message(msg, usuario, usuario, canal, canal)
    bitacora.append(result)
    nlp = preprocesar_nlp(
        msg,
        LEXICO_PLANO,
        GROSERIAS_MEXICANAS,
        GROSERIAS_SPANGLISH,
        detectar_doble_sentido,
        detectar_humor_negro,
    )
    imprimir_resultado(result, nlp, len(bitacora))


def menu_lexico():
    while True:
        print(f"\n{'─' * 72}")
        print("  📚  GESTIÓN DEL LÉXICO")
        print(f"{'─' * 72}")
        print("  1. ➕  Agregar palabra")
        print("  2. 🔍  Buscar palabra")
        print("  3. ⏸   Suspender palabra")
        print("  4. ▶   Reactivar palabra suspendida")
        print("  5. 🗑   Eliminar palabra (solo personalizada/aprendida)")
        print("  6. 📜  Listar léxico  (todas / personalizadas / aprendidas / suspendidas / base)")
        print("  0. ⬅   Volver")
        opt = _input("\n  Opción > ")
        if opt == "1":
            lema = _input("  Lema (palabra base): ")
            if not lema or lema == "0": continue
            print(f"  Categorías disponibles: {', '.join(CATEGORIAS)}")
            cats = _input("  Categorías (separadas por coma): ")
            cats_lst = [c.strip() for c in cats.split(",") if c.strip()]
            try:
                sev = float(_input("  Severidad 0.0–1.0: ") or "0.5")
            except ValueError:
                print("  ❌ Severidad inválida.")
                continue
            vars_in = _input("  Variantes/abreviaciones (coma, opcional): ")
            vars_lst = [v.strip() for v in vars_in.split(",") if v.strip()]
            print(f"\n  {gestor_lexico.agregar(lema, cats_lst, sev, vars_lst)}")
        elif opt == "2":
            term = _input("  Palabra a buscar: ")
            if term:
                print(f"\n{gestor_lexico.buscar(term, aprendizaje)}")
        elif opt == "3":
            term = _input("  Palabra a suspender: ")
            if term:
                print(f"\n  {gestor_lexico.suspender(term)}")
        elif opt == "4":
            term = _input("  Palabra a reactivar: ")
            if term:
                print(f"\n  {gestor_lexico.reactivar(term, aprendizaje)}")
        elif opt == "5":
            term = _input("  Palabra a eliminar: ")
            if not term: continue
            confirm = _input(f"  ¿Confirmar eliminación de '{term}'? (s/N): ")
            if confirm.lower() == "s":
                print(f"\n  {gestor_lexico.eliminar(term, aprendizaje)}")
            else:
                print("  ❎ Cancelado.")
        elif opt == "6":
            filtro = _input("  Filtro (todas/personalizadas/aprendidas/suspendidas/base): ") or "todas"
            print(gestor_lexico.listar(filtro, aprendizaje))
        elif opt == "0":
            return


def menu_advertencias():
    while True:
        print(f"\n{'─' * 72}")
        print("  ⚠️   GESTIÓN DE ADVERTENCIAS POR USUARIO")
        print(f"{'─' * 72}")
        print("  1. 📋  Listar usuarios con advertencias")
        print("  2. 🔍  Ver historial de un usuario")
        print("  3. 🔄  Resetear advertencias de un usuario")
        print("  0. ⬅   Volver")
        opt = _input("\n  Opción > ")
        if opt == "1":
            print(gestor_advertencias.listar())
        elif opt == "2":
            usr = _input("  Usuario: ")
            if not usr: continue
            datos = gestor_advertencias.consultar(usr)
            if datos["count"] == 0:
                print(f"  ⚠ @{usr} no tiene advertencias registradas.")
                continue
            print(f"\n  📊 @{usr}: {datos['count']}/{MAX_ADVERTENCIAS} advertencias")
            for i, msg in enumerate(datos["mensajes"], 1):
                print(f"     [{i}] {msg['fecha']} | score={msg['score_max']} "
                      f"| \"{msg['texto']}\"")
        elif opt == "3":
            usr = _input("  Usuario a resetear: ")
            if usr:
                print(f"  {gestor_advertencias.resetear(usr)}")
        elif opt == "0":
            return


def menu_reportar():
    print(f"\n{'─' * 72}")
    print("  🚨  REPORTAR UN MENSAJE AL BOT")
    print(f"{'─' * 72}")
    print("  El bot re-analizará el mensaje con todos los módulos y generará")
    print("  un reporte con recomendación para el moderador humano.\n")
    msg = _input("  Mensaje reportado: ")
    if not msg or msg == "0": return
    autor = _input("  Autor del mensaje (@usuario): ") or "desconocido"
    reportador = _input("  Reportado por (@usuario): ") or "anonimo"
    canal = _input("  Canal donde se envió: ") or "general"
    motivo = _input("  Motivo del reporte (opcional): ")

    reporte = gestor_reportes.reportar(msg, reportador, autor, canal, motivo)

    print(f"\n{'─' * 72}")
    print(f"  ✅  REPORTE #{reporte['id']} REGISTRADO")
    print(f"{'─' * 72}")
    print(f"  Análisis automático del bot:")
    print(f"    Nivel detectado : {reporte['analisis_bot']['nivel']}")
    print(f"    Score máximo    : {reporte['analisis_bot']['max_score']}")
    print(f"    Categorías      : {reporte['analisis_bot']['categorias']}")
    if reporte['analisis_bot']['matches_lexico']:
        print(f"    Léxico detectado: {reporte['analisis_bot']['matches_lexico']}")
    if reporte['analisis_bot']['doble_sentido']:
        print(f"    Doble sentido   : {reporte['analisis_bot']['doble_sentido']}")
    if reporte['analisis_bot']['humor_negro']:
        print(f"    Humor negro     : detectado")
    print(f"\n  Recomendación   : {reporte['recomendacion']}")
    print(f"\n  El reporte quedó encolado para revisión humana.")


def menu_ver_reportes():
    while True:
        print(f"\n{'─' * 72}")
        print("  📋  REPORTES PENDIENTES")
        print(f"{'─' * 72}")
        print(gestor_reportes.listar_pendientes())
        print(f"\n  1. ✅  Marcar reporte como CONFIRMADO (procede)")
        print("  2. ❎  Marcar reporte como DESCARTADO (falso positivo del reporte)")
        print("  0. ⬅   Volver")
        opt = _input("\n  Opción > ")
        if opt in ("1", "2"):
            try:
                rid = int(_input("  ID del reporte: "))
            except ValueError:
                print("  ❌ ID inválido.")
                continue
            decision = "confirmado" if opt == "1" else "descartado"
            print(f"  {gestor_reportes.resolver(rid, decision)}")
        elif opt == "0":
            return


def menu_principal():
    while True:
        print(f"\n{'═' * 72}")
        print("  MENÚ PRINCIPAL — BOT MODERADOR")
        print(f"{'═' * 72}")
        print("  1. 📨  Analizar mensaje (modo simulación)")
        print("  2. 📚  Gestionar léxico  (agregar/suspender/eliminar/listar)")
        print("  3. ⚠️   Gestionar advertencias por usuario")
        print("  4. 🚨  Reportar un mensaje al bot")
        print("  5. 📋  Ver reportes pendientes")
        print("  6. 📊  Ver bitácora completa")
        print("  7. 🧠  Ver vocabulario aprendido")
        print("  0. 🚪  Salir")
        opt = _input("\n  Opción > ")
        if   opt == "1": menu_analizar()
        elif opt == "2": menu_lexico()
        elif opt == "3": menu_advertencias()
        elif opt == "4": menu_reportar()
        elif opt == "5": menu_ver_reportes()
        elif opt == "6": imprimir_bitacora()
        elif opt == "7": print(aprendizaje.reporte())
        elif opt == "0": break
        else: print(f"  ❌ Opción inválida: '{opt}'")


def main():
    from storage.paths import ensure_dirs
    ensure_dirs()

    print(f"\n{'═' * 72}")
    print("  SISTEMA HÍBRIDO NLP + ML — BOT MODERADOR DISCORD (v3)")
    print("  Léxico mexicano + Spanglish + Doble sentido + Humor negro")
    print("  + Aprendizaje + CRUD léxico + Advertencias + Reportes")
    print("  Equipo: Serrano | de la Rosa | Ugalde | Martínez")
    print(f"{'═' * 72}")
    print(f"\n  Léxico cargado : {len(GROSERIAS_MEXICANAS)} lemas MX + "
          f"{len(GROSERIAS_SPANGLISH)} spanglish")
    print(f"  Variantes      : {len(LEXICO_PLANO)} entradas en índice plano")
    print(f"  Patrones DS    : {len(detectar_doble_sentido.__code__.co_consts)} regex de doble sentido")
    print(f"  Categorías ML  : {', '.join(CATEGORIAS)}")
    print(f"  Umbrales       : advertencia={UMBRAL_ADVERTENCIA_MIN}–"
          f"{UMBRAL_ADVERTENCIA_MAX}, tóxico={UMBRAL_TOXICO}, "
          f"crítico={UMBRAL_CRITICO}")

    print(f"\n\n{'═' * 72}")
    print("  FASE 1: EJECUTANDO 29 CASOS DE PRUEBA DOCUMENTADOS")
    print(f"{'═' * 72}")
    for idx, (texto, usuario, canal) in enumerate(CASOS_DE_PRUEBA, 1):
        result = analyze_message(texto, usuario, usuario, canal, canal)
        bitacora.append(result)
        nlp = preprocesar_nlp(
            texto,
            LEXICO_PLANO,
            GROSERIAS_MEXICANAS,
            GROSERIAS_SPANGLISH,
            detectar_doble_sentido,
            detectar_humor_negro,
        )
        imprimir_resultado(result, nlp, idx)

    imprimir_bitacora()

    menu_principal()

    print("\n  Sesión finalizada.")
    imprimir_bitacora()
