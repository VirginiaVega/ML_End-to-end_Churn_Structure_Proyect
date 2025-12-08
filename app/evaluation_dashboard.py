import streamlit as st
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from src.config import METRICS_FILE, TEST_SET_EVALUATE_FILE, MODEL_FILE, TARGET_COLUMN
import joblib

st.set_page_config(
    page_title="Evaluación del Modelo",
    layout="centered",
)

st.title(" Evaluación del Modelo de Churn")
st.info("Este módulo muestra el rendimiento del modelo usando el test set y las métricas guardadas.")

st.subheader(" Métricas Generales (Test Set)")
try:
    with open(METRICS_FILE, "r") as f:
        metrics = json.load(f)
except FileNotFoundError:
    st.error("No se encontró metrics/evaluation_report.json. Ejecuta evaluate.py primero.")
    st.stop()


col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
col2.metric("Precision", f"{metrics['precision']:.4f}")
col3.metric("Recall", f"{metrics['recall']:.4f}")

col4, col5 = st.columns(2)
col4.metric("F1-Score", f"{metrics['f1_score']:.4f}")
col5.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}")

st.markdown("---")


st.subheader("Cargando Test Set y Modelo")

try:
    test_df = pd.read_csv(TEST_SET_EVALUATE_FILE)
except FileNotFoundError:
    st.error("No se encontró test_set_evaluate.csv. Revisa el pipeline.")
    st.stop()

try:
    model = joblib.load(MODEL_FILE)
except FileNotFoundError:
    st.error("No se encontró el modelo entrenado. Ejecuta train_model.py.")
    st.stop()

X_test = test_df.drop(columns=[TARGET_COLUMN])
y_test = test_df[TARGET_COLUMN]

# Predicciones
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]


st.subheader(" Matriz de Confusión")

cm = confusion_matrix(y_test, y_pred)
cm_df = pd.DataFrame(cm, index=["No Churn (0)", "Churn (1)"], columns=["Pred No Churn", "Pred Churn"])

fig = px.imshow(
    cm_df,
    color_continuous_scale="Blues",
    text_auto=True,
    aspect="auto",
    title="Matriz de Confusión"
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")


st.subheader(" Curva ROC")

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

fig_roc = go.Figure()
fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="ROC"))
fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
fig_roc.update_layout(
    title=f"Curva ROC (AUC = {roc_auc:.4f})",
    xaxis_title="False Positive Rate",
    yaxis_title="True Positive Rate",
)
st.plotly_chart(fig_roc, use_container_width=True)

st.markdown("---")


st.subheader(" Classification Report")

report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()

st.dataframe(report_df.style.highlight_max(axis=0))

st.markdown("✔ **Interpretación rápida:**")
st.write("""
- *Precision (Clase 1)*: Qué tan confiable es el modelo cuando predice churn.
- *Recall (Clase 1)*: Qué tan bien detecta realmente a los clientes que abandonan.
- *ROC-AUC*: Qué tan capaz es el modelo de distinguir entre ambos grupos.
""")
