import os
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px

from dashboard.log_reader import read_events_with_stats, DEFAULT_LOG_PATH
from dashboard.metrics import (
    count_total,
    count_incidents,
    count_by_category,
    count_by_channel,
    count_by_user,
    filter_events,
    CATEGORIAS,
)
from dashboard.manual_tester import analyze_message
from dashboard.theme import RISK_COLORS, RISK_EMOJIS
from dashboard.formatters import format_timestamp, format_score, categories_to_text
from dashboard.ui_helpers import risk_badge_markdown
from core.risk import NIVEL_DISPLAY, nivel_a_display

DISPLAY_RIESGOS = list(dict.fromkeys(NIVEL_DISPLAY.values()))
DISPLAY_TO_INTERNAL = {
    display: [nivel for nivel, etiqueta in NIVEL_DISPLAY.items() if etiqueta == display]
    for display in DISPLAY_RIESGOS
}


def _nivel_interno(event):
    return event.get("nivel_riesgo", event.get("risk", "NULO"))


def _count_by_display_risk(events):
    counts = {risk: 0 for risk in DISPLAY_RIESGOS}
    for event in events:
        risk_display = nivel_a_display(_nivel_interno(event))
        counts[risk_display] = counts.get(risk_display, 0) + 1
    return counts

st.set_page_config(
    page_title="Bot Moderador — Panel Local",
    page_icon="\U0001f6e1\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)

events, stats = read_events_with_stats(DEFAULT_LOG_PATH)

total = count_total(events) if events else 0
incidentes = count_incidents(events) if events else 0
por_riesgo_display = (
    _count_by_display_risk(events) if events else {r: 0 for r in DISPLAY_RIESGOS}
)
por_categoria = count_by_category(events) if events else {c: 0 for c in CATEGORIAS}
por_canal = count_by_channel(events) if events else {}
por_usuario = count_by_user(events) if events else []

last_mod = "N/D"
if stats["path_exists"]:
    try:
        mtime = os.path.getmtime(DEFAULT_LOG_PATH)
        last_mod = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
    except OSError:
        last_mod = "N/D"

with st.sidebar:
    st.title("\U0001f6e1\ufe0f Bot Moderador")
    st.caption("Panel Local v1.0")
    st.markdown("---")

    st.info("Modo local — No conectado a Discord")

    dry_run = os.getenv("DRY_RUN", "true")
    if dry_run.lower() in ("true", "1", "yes"):
        st.success("DRY_RUN: ACTIVO")
    else:
        st.error("DRY_RUN: INACTIVO")

    st.caption(f"Ultima actualizacion del log: **{last_mod}**")

    st.markdown("---")

    with st.expander("Filtros", expanded=True):
        sel_riesgos_display = st.multiselect(
            "Nivel de riesgo",
            options=DISPLAY_RIESGOS,
            default=[],
        )
        sel_categorias = st.multiselect("Categoria", options=CATEGORIAS, default=[])
        canales_disponibles = list(por_canal.keys())
        sel_canales = st.multiselect("Canal", options=canales_disponibles, default=[])
        sel_usuario = st.text_input("Usuario", "")
        fecha_desde = st.date_input("Desde", value=None)
        fecha_hasta = st.date_input("Hasta", value=None)

    st.markdown("---")
    if st.button("\U0001f504 Recargar logs"):
        st.cache_data.clear()
        st.rerun()

st.title("\U0001f6e1\ufe0f Bot Moderador — Panel Local")
st.caption("Panel local de monitoreo y pruebas. No conectado a Discord.")

if stats["invalid"] > 0:
    st.warning(f"Lineas JSONL invalidas en el log: {stats['invalid']}")

if not stats["path_exists"]:
    st.info("Sin logs disponibles")

sel_riesgos_internos = [
    nivel
    for risk_display in sel_riesgos_display
    for nivel in DISPLAY_TO_INTERNAL.get(risk_display, [risk_display])
]

filtered = filter_events(
    events,
    risks=sel_riesgos_internos if sel_riesgos_internos else None,
    categories=sel_categorias if sel_categorias else None,
    channels=sel_canales if sel_canales else None,
    user=sel_usuario if sel_usuario else None,
    date_from=fecha_desde,
    date_to=fecha_hasta,
) if events else []

tab_resumen, tab_incidentes, tab_analisis, tab_eda, tab_numeric, tab_lab = st.tabs(
    ["Resumen", "Incidentes", "Analisis", "EDA", "Modelo Numerico", "Laboratorio NLP"]
)

with tab_resumen:
    if not events:
        st.info("Sin eventos que mostrar. Los KPIs apareceran cuando haya datos en el log.")
    else:
        tasa = f"{(incidentes / total * 100):.1f}%" if total > 0 else "N/D"

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total analizados", total)
        k2.metric("Total incidentes", incidentes)
        k3.metric("Riesgo ALTO", por_riesgo_display.get("ALTO", 0))
        k4.metric("Riesgo CRÍTICO", por_riesgo_display.get("CRÍTICO", 0))

        k5, k6 = st.columns(2)
        k5.metric("Tasa de toxicidad", tasa)
        k6.metric("Ultima actualizacion", last_mod)

        st.markdown("---")
        col_r, col_u = st.columns(2)

        with col_r:
            st.subheader("Distribucion por riesgo")
            risk_data = [
                {"Nivel": k, "Cantidad": v}
                for k, v in por_riesgo_display.items()
                if v > 0
            ]
            if risk_data:
                fig_risk = px.pie(
                    pd.DataFrame(risk_data),
                    names="Nivel",
                    values="Cantidad",
                    color="Nivel",
                    color_discrete_map=RISK_COLORS,
                    hole=0.4,
                )
                fig_risk.update_layout(template="plotly_white", margin=dict(t=20, b=20, l=20, r=20))
                st.plotly_chart(fig_risk, use_container_width=True)
            else:
                st.info("Sin datos de riesgo")

        with col_u:
            st.subheader("Top usuarios")
            if por_usuario:
                df_users = pd.DataFrame(por_usuario, columns=["Usuario", "Eventos"])
                st.dataframe(df_users, use_container_width=True, hide_index=True)
            else:
                st.info("Sin datos de usuarios")

with tab_incidentes:
    if not filtered:
        st.info("No hay incidentes que coincidan con los filtros seleccionados.")
    else:
        st.caption(f"Mostrando {len(filtered)} de {total} eventos")

        df_inc = pd.DataFrame(filtered)

        if "timestamp_iso" in df_inc.columns:
            df_inc = df_inc.sort_values("timestamp_iso", ascending=False)

        if "categorias" in df_inc.columns:
            df_inc["categorias_text"] = df_inc["categorias"].apply(categories_to_text)

        if "nivel_riesgo" in df_inc.columns:
            df_inc["riesgo_display"] = df_inc["nivel_riesgo"].apply(nivel_a_display)
            df_inc["riesgo_badge"] = df_inc["riesgo_display"].apply(
                lambda r: f"{RISK_EMOJIS.get(r, '')} {r}"
            )

        column_config = {}
        cols_mostrar = []

        if "timestamp_iso" in df_inc.columns:
            cols_mostrar.append("timestamp_iso")
            column_config["timestamp_iso"] = st.column_config.DatetimeColumn(
                "Fecha/Hora", format="YYYY-MM-DD HH:mm"
            )
        if "username" in df_inc.columns:
            cols_mostrar.append("username")
            column_config["username"] = st.column_config.TextColumn("Usuario")
        if "channel_name" in df_inc.columns:
            cols_mostrar.append("channel_name")
            column_config["channel_name"] = st.column_config.TextColumn("Canal")
        if "riesgo_badge" in df_inc.columns:
            cols_mostrar.append("riesgo_badge")
            column_config["riesgo_badge"] = st.column_config.TextColumn("Riesgo")
        if "max_score" in df_inc.columns:
            cols_mostrar.append("max_score")
            column_config["max_score"] = st.column_config.ProgressColumn(
                "Score", min_value=0.0, max_value=1.0, format="%.2f"
            )
        if "categorias_text" in df_inc.columns:
            cols_mostrar.append("categorias_text")
            column_config["categorias_text"] = st.column_config.TextColumn("Categorias")
        if "text_original" in df_inc.columns:
            cols_mostrar.append("text_original")
            column_config["text_original"] = st.column_config.TextColumn(
                "Mensaje", width="large"
            )

        st.dataframe(
            df_inc[cols_mostrar] if cols_mostrar else df_inc,
            use_container_width=True,
            hide_index=True,
            column_config=column_config,
        )

        with st.expander("Ver detalle tecnico"):
            sel_idx = st.selectbox(
                "Seleccionar evento (por indice)",
                options=list(range(min(len(filtered), 50))),
                format_func=lambda i: f"#{i} — {filtered[i].get('timestamp_iso', 'N/D')[:19]}",
            )
            st.json(filtered[sel_idx])

with tab_analisis:
    if not events:
        st.info("Sin datos para analizar.")
    else:
        col_a1, col_a2 = st.columns(2)

        with col_a1:
            st.subheader("Incidentes por categoria")
            cat_data = [
                {"Categoria": k, "Cantidad": v}
                for k, v in sorted(por_categoria.items(), key=lambda x: -x[1])
                if v > 0
            ]
            if cat_data:
                fig_cat = px.bar(
                    pd.DataFrame(cat_data),
                    x="Cantidad",
                    y="Categoria",
                    orientation="h",
                    color_discrete_sequence=["#4C78A8"],
                )
                fig_cat.update_layout(
                    template="plotly_white",
                    margin=dict(t=20, b=20, l=20, r=20),
                    yaxis={"categoryorder": "total ascending"},
                )
                st.plotly_chart(fig_cat, use_container_width=True)
            else:
                st.info("Sin datos de categorias")

        with col_a2:
            st.subheader("Incidentes por canal")
            if por_canal:
                chan_data = [
                    {"Canal": k, "Cantidad": v}
                    for k, v in sorted(por_canal.items(), key=lambda x: -x[1])
                ]
                fig_chan = px.bar(
                    pd.DataFrame(chan_data),
                    x="Canal",
                    y="Cantidad",
                    color_discrete_sequence=["#F58518"],
                )
                fig_chan.update_layout(
                    template="plotly_white",
                    margin=dict(t=20, b=20, l=20, r=20),
                )
                st.plotly_chart(fig_chan, use_container_width=True)
            else:
                st.info("Sin datos de canales")

        st.markdown("---")
        st.subheader("Linea de tiempo")
        ts_events = [
            e for e in events
            if e.get("timestamp_iso") or e.get("timestamp")
        ]
        if len(ts_events) >= 2:
            timeline_data = []
            for e in ts_events:
                ts_raw = e.get("timestamp_iso", e.get("timestamp", ""))
                ts_str = format_timestamp(ts_raw)
                if ts_str != "N/D":
                    timeline_data.append({
                        "Fecha": ts_str,
                        "Riesgo": nivel_a_display(_nivel_interno(e)),
                    })
            if timeline_data:
                df_tl = pd.DataFrame(timeline_data)
                df_tl["Fecha"] = pd.to_datetime(df_tl["Fecha"], errors="coerce")
                df_tl = df_tl.dropna(subset=["Fecha"])
                if not df_tl.empty:
                    df_tl["Fecha_dia"] = df_tl["Fecha"].dt.strftime("%Y-%m-%d")
                    tl_agg = df_tl.groupby(["Fecha_dia", "Riesgo"]).size().reset_index(name="Cantidad")
                    fig_tl = px.bar(
                        tl_agg,
                        x="Fecha_dia",
                        y="Cantidad",
                        color="Riesgo",
                        color_discrete_map=RISK_COLORS,
                        barmode="stack",
                    )
                    fig_tl.update_layout(
                        template="plotly_white",
                        margin=dict(t=20, b=40, l=20, r=20),
                        xaxis_title="Fecha",
                        legend_title="Riesgo",
                    )
                    st.plotly_chart(fig_tl, use_container_width=True)
                else:
                    st.info("No hay timestamps validos para la linea de tiempo")
            else:
                st.info("No hay timestamps validos para la linea de tiempo")
        else:
            st.info("Se necesitan al menos 2 eventos con timestamp para la linea de tiempo")

with tab_eda:
    from dashboard.eda_view import render_eda_tab

    render_eda_tab()

with tab_numeric:
    from dashboard.numeric_demo_view import render_numeric_demo_tab

    render_numeric_demo_tab()

with tab_lab:
    st.subheader("Laboratorio NLP")
    st.info("Esta prueba no envia nada a Discord.")
    st.info("Esta prueba no borra mensajes.")

    dry_run_lab = os.getenv("DRY_RUN", "true")
    if dry_run_lab.lower() in ("true", "1", "yes"):
        st.success("DRY_RUN: ACTIVO")
    else:
        st.error("DRY_RUN: INACTIVO")

    texto_prueba = st.text_area(
        "Mensaje a analizar",
        height=120,
        placeholder="Escribe un mensaje para probar el motor NLP + ML...",
    )

    if st.button("Analizar", type="primary"):
        if not texto_prueba.strip():
            st.warning("Escribe un mensaje primero")
        else:
            resultado = analyze_message(texto_prueba)

            if "error" in resultado:
                st.error(f"Error del motor: {resultado['error']}")
            else:
                st.markdown("---")
                st.subheader("Veredicto")

                risk = resultado.get("risk", "N/A")
                risk_display = resultado.get("risk_display", nivel_a_display(risk))

                v1, v2, v3 = st.columns(3)
                v1.markdown(
                    risk_badge_markdown(risk_display),
                    unsafe_allow_html=True,
                )
                cats = resultado.get("categories", [])
                v2.metric("Categorias activadas", categories_to_text(cats))
                v3.metric("DRY_RUN", str(resultado.get("dry_run", True)))

                st.text(resultado.get("decision", "N/A"))

                st.markdown("---")

                with st.expander("Scores ML"):
                    scores = resultado.get("ml_scores", {})
                    if scores:
                        scores_data = [
                            {"Categoria": k, "Score": v}
                            for k, v in sorted(scores.items(), key=lambda x: -x[1])
                        ]
                        fig_scores = px.bar(
                            pd.DataFrame(scores_data),
                            x="Categoria",
                            y="Score",
                            color="Score",
                            color_continuous_scale="RdYlGn_r",
                            range_color=[0, 1],
                        )
                        fig_scores.update_layout(
                            template="plotly_white",
                            margin=dict(t=20, b=20, l=20, r=20),
                        )
                        st.plotly_chart(fig_scores, use_container_width=True)

                with st.expander("Salida NLP"):
                    nlp = resultado.get("nlp", {})
                    st.json({
                        "texto_normalizado": nlp.get("texto_normalizado", ""),
                        "doble_sentido": nlp.get("doble_sentido", []),
                        "es_humor_negro": nlp.get("es_humor_negro", False),
                        "tema_humor_negro": nlp.get("tema_humor_negro", ""),
                        "es_spanglish": nlp.get("es_spanglish", False),
                    })

                with st.expander("Tokens"):
                    nlp = resultado.get("nlp", {})
                    st.write("**Tokens raw:**", nlp.get("tokens_raw", []))
                    st.write("**Tokens sin stopwords:**", nlp.get("tokens_sin_stopwords", []))

                with st.expander("Matches lexicos"):
                    nlp = resultado.get("nlp", {})
                    matches = nlp.get("matches_lexico", [])
                    if matches:
                        st.json(matches)
                    else:
                        st.info("Sin matches lexicos")
