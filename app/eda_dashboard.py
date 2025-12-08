import streamlit as st
import pandas as pd
import os
import sys
import plotly.express as px
import plotly.graph_objects as go
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
from src.config import TRAIN_PROCESSED_ORIGIN_FILE

# Configuración de página
st.set_page_config(
    page_title="EDA Churn",
    layout="centered",
)

@st.cache_data
def load_data():
    df = pd.read_csv(TRAIN_PROCESSED_ORIGIN_FILE)
    return df


st.title(" Dashboard de Analisis Exploratorio (EDA)")
st.info("Exploracion del dataset procesado utilizado para entrenar el modelo de churn.")

df = load_data()

st.subheader(" Informacion general del dataset")

col1, col2, col3 = st.columns(3)
col1.metric("Registros", df.shape[0])
col2.metric("Variables", df.shape[1])
churn_rate = df["Target"].mean()
col3.metric("Churn Rate", f"{churn_rate:.2%}")

st.markdown("---")


tab1, tab2, tab3 = st.tabs([" Distribucion del Target", 
                            " Variables Numericas", 
                            " Variables Categoricas"])


# TAB 1 – TARGET
with tab1:
    st.subheader("Distribucion del Churn (Target)")

    fig = px.histogram(df, x="Target", color="Target",
                       title="Distribucion del Target (0 = no churn, 1 = churn)",
                       color_discrete_sequence=['#93c5fd', '#ef4444'])
    fig.update_layout(bargap=0.2)
    st.plotly_chart(fig, use_container_width=True)

    churn_counts = df["Target"].value_counts().sort_index()
    fig2 = go.Figure(data=[go.Pie(
        labels=["No Churn (0)", "Churn (1)"],
        values=churn_counts,
        hole=0.55,
        marker=dict(colors=['#60a5fa', '#ef4444'])
    )])
    fig2.update_layout(title_text="Porcentaje de Churn")
    st.plotly_chart(fig2, use_container_width=True)



# TAB 2 – NUMÉRICAS
with tab2:
    st.subheader(" Analisis de Variables Numericas")
    numeric_cols = ['CreditScore', 'Age', 'Tenure', 'Balance']

    for col in numeric_cols:
        st.markdown(f"### 🔹 {col}")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x=col, color="Target",
                               barmode="overlay",
                               title=f"Distribución de {col} segmentada por Target")
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            fig2 = px.box(df, x="Target", y=col,
                          title=f"{col} vs Target (Boxplot)")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")



# TAB 3 – CATEGÓRICAS
with tab3:
    st.subheader(" Analisis de Variables Categoricas")
    categorical_cols = ['Geography', 'Gender', 'NumOfProducts', 'HasCrCard', 'IsActiveMember']

    for col in categorical_cols:
        st.markdown(f"### 🔹 {col}")
        fig = px.histogram(df, x=col, color="Target",
                           barmode="group",
                           title=f"{col} segmentado por Target")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")


