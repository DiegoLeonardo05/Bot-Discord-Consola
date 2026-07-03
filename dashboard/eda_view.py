import json

import pandas as pd
import plotly.express as px
import streamlit as st

from ml.paths import EDA_REPORT_PATH
from ml.train_jigsaw_model import LABELS

PLOT_MARGIN = dict(t=20, b=20, l=20, r=20)


def read_eda_report() -> dict | None:
    try:
        if not EDA_REPORT_PATH.exists():
            return None
        return json.loads(EDA_REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


def _label_balance_df(report: dict) -> pd.DataFrame:
    rows = [
        {"label": label, **values}
        for label, values in report.get("label_balance", {}).items()
        if label in LABELS
    ]
    return pd.DataFrame(rows)


def _feature_percentiles_df(report: dict) -> pd.DataFrame:
    rows = []
    for feature, stats in report.get("numeric_features_stats", {}).items():
        for key in ("min", "p25", "p50", "p75", "max"):
            rows.append({"feature": feature, "percentil": key, "valor": stats.get(key, 0)})
    return pd.DataFrame(rows)


def _cooccurrence_df(report: dict) -> pd.DataFrame:
    cooccurrence = report.get("cooccurrence", {})
    if not cooccurrence:
        return pd.DataFrame()
    return pd.DataFrame.from_dict(cooccurrence, orient="index").reindex(
        index=LABELS, columns=LABELS
    ).fillna(0)


def _representativity_df(report: dict) -> pd.DataFrame:
    rows = [
        {"label": label, **values}
        for label, values in report.get("representatividad", {}).items()
    ]
    return pd.DataFrame(rows)


def render_eda_tab() -> None:
    report = read_eda_report()
    if report is None:
        st.info("Ejecuta `python -m ml.eda` para generar el reporte EDA")
        return

    st.subheader("Auditoria EDA del dataset")

    clean = report.get("label_balance", {}).get("comentarios_limpios", {})
    nulls_total = sum(report.get("nulls", {}).values())
    duplicates = report.get("duplicates", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filas", report.get("n_rows", 0))
    k2.metric("% limpios", f"{clean.get('proporcion', 0) * 100:.1f}%")
    k3.metric("Nulos totales", nulls_total)
    k4.metric("Duplicados", duplicates.get("full_rows", 0))

    if report.get("cumple_minimo_1000"):
        st.success("Dataset cumple minimo de 1000 filas")
    else:
        st.info("Dataset por debajo de 1000 filas")

    st.markdown("---")
    col_balance, col_length = st.columns(2)

    with col_balance:
        st.subheader("Balance por etiqueta")
        balance_df = _label_balance_df(report)
        if balance_df.empty:
            st.info("Sin datos de balance")
        else:
            fig = px.bar(
                balance_df.sort_values("positivos"),
                x="positivos",
                y="label",
                orientation="h",
                template="plotly_white",
            )
            fig.update_layout(margin=PLOT_MARGIN, yaxis_title="Etiqueta")
            st.plotly_chart(fig, use_container_width=True)

    with col_length:
        st.subheader("Longitud y features")
        percentiles_df = _feature_percentiles_df(report)
        if percentiles_df.empty:
            st.info("Sin stats numericas")
        else:
            fig = px.bar(
                percentiles_df,
                x="percentil",
                y="valor",
                color="feature",
                barmode="group",
                template="plotly_white",
            )
            fig.update_layout(margin=PLOT_MARGIN)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    col_co, col_split = st.columns(2)

    with col_co:
        st.subheader("Co-ocurrencia de etiquetas")
        co_df = _cooccurrence_df(report)
        if co_df.empty:
            st.info("Sin matriz de co-ocurrencia")
        else:
            fig = px.imshow(
                co_df,
                text_auto=True,
                color_continuous_scale="Blues",
                template="plotly_white",
            )
            fig.update_layout(margin=PLOT_MARGIN)
            st.plotly_chart(fig, use_container_width=True)

    with col_split:
        st.subheader("Train/Test")
        st.metric("Train", report.get("train_size", 0))
        st.metric("Test", report.get("test_size", 0))
        rep_df = _representativity_df(report)
        if rep_df.empty:
            st.info("Sin datos de representatividad")
        else:
            st.dataframe(rep_df, use_container_width=True, hide_index=True)
