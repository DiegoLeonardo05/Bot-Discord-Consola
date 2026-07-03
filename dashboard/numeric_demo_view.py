import json

from ml.paths import NUMERIC_CONFUSION_PATH, NUMERIC_METRICS_PATH


PLOT_MARGIN = dict(t=20, b=20, l=20, r=20)


def read_numeric_demo() -> dict | None:
    try:
        if not NUMERIC_METRICS_PATH.exists() or not NUMERIC_CONFUSION_PATH.exists():
            return None
        metrics = json.loads(NUMERIC_METRICS_PATH.read_text(encoding="utf-8"))
        confusion = json.loads(NUMERIC_CONFUSION_PATH.read_text(encoding="utf-8"))
        return {"metrics": metrics, "confusion": confusion}
    except Exception:
        return None


def _format_percent(value: float | int | None) -> str:
    return f"{float(value or 0) * 100:.1f}%"


def render_numeric_demo_tab() -> None:
    import pandas as pd
    import plotly.express as px
    import streamlit as st

    data = read_numeric_demo()
    if data is None:
        st.info("Ejecuta `python -m ml.train_numeric_demo` para entrenar el modelo numerico")
        return

    metrics = data.get("metrics", {})
    confusion = data.get("confusion", {})

    st.subheader("Modelo tabular numerico")
    st.caption("5 entradas numericas -> 1 salida (es_toxico)")
    st.write(", ".join(metrics.get("features", [])))

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
    k2.metric("Precision", f"{metrics.get('precision', 0):.4f}")
    k3.metric("Recall", f"{metrics.get('recall', 0):.4f}")
    k4.metric("F1", f"{metrics.get('f1', 0):.4f}")
    k5.metric("% positivos", _format_percent(metrics.get("positives_ratio", 0)))

    st.markdown("---")
    col_matrix, col_gap = st.columns([2, 1])

    with col_matrix:
        st.subheader("Matriz de confusion")
        keys = {"tn", "fp", "fn", "tp"}
        if not keys <= set(confusion):
            st.info("Sin matriz de confusion disponible")
        else:
            matrix_df = pd.DataFrame(
                [
                    [int(confusion["tn"]), int(confusion["fp"])],
                    [int(confusion["fn"]), int(confusion["tp"])],
                ],
                index=["Real 0", "Real 1"],
                columns=["Predicho 0", "Predicho 1"],
            )
            fig = px.imshow(
                matrix_df,
                text_auto=True,
                color_continuous_scale="Blues",
                template="plotly_white",
                labels=dict(x="Predicho", y="Real", color="Casos"),
            )
            fig.update_layout(margin=PLOT_MARGIN)
            st.plotly_chart(fig, use_container_width=True)

    with col_gap:
        st.subheader("Sobreajuste")
        gap = float(metrics.get("overfit_gap_f1", 0) or 0)
        st.metric("Gap F1 train-test", f"{gap:.4f}")
        if gap <= 0.15:
            st.success("Gap bajo")
        else:
            st.info("Revisar gap de F1")
