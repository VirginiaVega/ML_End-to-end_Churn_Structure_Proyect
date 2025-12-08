import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="Clientes de Alto Riesgo",
    layout="centered",
)

st.title(" Clientes de Alto Riesgo de Abandono ")

# Ruta al archivo generado por inferencia masiva
inference_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "last_inference_results.csv"

if not inference_path.exists():
    st.warning("⚠ Aún no se han generado predicciones masivas.\nSube un archivo CSV desde el módulo 'Predicción por Lote'.")
    st.stop()

df = pd.read_csv(inference_path)

st.info("Este módulo muestra a los clientes recientemente evaluados ordenados por su probabilidad de abandonar.")


# Filtro de riesgo
st.subheader(" Filtro de Riesgo")

threshold = st.slider(
    "Selecciona el umbral mínimo de probabilidad para considerar 'alto riesgo'",
    min_value=0.0, max_value=1.0, value=0.5, step=0.05
)

df_risk = df[df["Churn_Probability"] >= threshold].sort_values(
    "Churn_Probability", ascending=False
)

st.metric("Clientes con riesgo alto", df_risk.shape[0])

st.markdown("---")

# Top N clientes
st.subheader(" Top Clientes de Mayor Riesgo")

top_n = st.number_input("Cantidad de clientes a mostrar (Top N)", min_value=5, max_value=100, value=20)

df_top = df_risk.head(top_n)


# Tabla detallada
st.subheader(" Tabla Detallada de Clientes")

st.dataframe(df_top)

# Descargar tabla
csv_export = df_top.to_csv(index=False).encode("utf-8")
st.download_button(
    label=" Descargar tabla filtrada en CSV",
    data=csv_export,
    file_name="clientes_alto_riesgo.csv",
    mime="text/csv",
)
