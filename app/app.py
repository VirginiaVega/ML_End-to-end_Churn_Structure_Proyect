import streamlit as st
import sys
import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go


# Configurar el PATH para importar módulos desde src/
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)
from src.predict import predict_single_client, predict_batch, MODEL_LOADED

# --- Configuración de la Página ---
st.set_page_config(
    page_title="Predicción de abandono",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.title(" Predicción de Fuga de Clientes")

if not MODEL_LOADED:
    st.error(" Error: Modelo no encontrado. Ejecuta `pipeline.py` primero.")
    st.stop() # Detener la ejecución si no hay modelo

tab1, tab2 = st.tabs([" Predicción Individual", " Predicción por Lote (CSV)"])

# ==========================================
# PREDICCIÓN INDIVIDUAL
# ==========================================
with tab1:
    st.markdown("### Datos del cliente")
    st.info("Modifique los valores a continuación para obtener la probabilidad de abandono en tiempo real.")

    # Formulario
    col1, col2, col3 = st.columns(3)
    
    with col1:
        credit_score = st.number_input('Puntaje Crediticio', 300, 850, 650)
        tenure = st.slider('Antigüedad (Años)', 0, 10, 5)
        
        
    with col2:
        age = st.number_input('Edad', 18, 100, 40)
        num_products = st.selectbox('Número de Productos', [1, 2, 3, 4], index=1)        
        
    with col3:
        balance = st.number_input('Saldo promedio', 0.0, 250000.0, 50000.0, step=1000.0)
        has_cr_card = st.radio('¿Tiene Tarjeta de Crédito?', [1, 0], format_func=lambda x: "Sí" if x == 1 else "No", horizontal=True)
        is_active_member = st.radio('¿Es Miembro Activo?', [1, 0], format_func=lambda x: "Sí" if x == 1 else "No", horizontal=True)
        
    col4, col5 = st.columns(2)
    with col4:
        geography = st.selectbox('País', ['France', 'Spain', 'Germany'])
    with col5:
        gender = st.selectbox('Género', ['Male', 'Female'])
        
    st.markdown("---")




    # col1, col2, col3 = st.columns(3)
    
    # with col1:
    #     credit_score = st.number_input('Puntaje Crediticio', 300, 850, 650)
    #     age = st.number_input('Edad', 18, 100, 40)
        
    # with col2:
    #     tenure = st.slider('Antigüedad (Años)', 0, 10, 5)
    #     balance = st.number_input('Saldo promedio', 0.0, 250000.0, 50000.0, step=1000.0)
        
    # with col3:
    #     num_products = st.selectbox('Número de Productos', [1, 2, 3, 4], index=1)
    #     has_cr_card = st.radio('¿Tiene Tarjeta de Crédito?', [1, 0], format_func=lambda x: "Sí" if x == 1 else "No", horizontal=True)
    #     is_active_member = st.radio('¿Es Miembro Activo?', [1, 0], format_func=lambda x: "Sí" if x == 1 else "No", horizontal=True)

    # col4, col5 = st.columns(2)
    # with col4:
    #     geography = st.selectbox('País', ['France', 'Spain', 'Germany'])
    # with col5:
    #     gender = st.selectbox('Género', ['Male', 'Female'])
        
    # st.markdown("---")
    
    if st.button("CALCULAR RIESGO INDIVIDUAL", type="primary"):
        client_data = {
            'CreditScore': credit_score, 'Age': float(age), 'Tenure': tenure,
            'Balance': balance, 'NumOfProducts': num_products, 'HasCrCard': has_cr_card,
            'IsActiveMember': is_active_member, 'Geography': geography, 'Gender': gender
        }
        
        churn_prob = predict_single_client(client_data)
        
        # Visualización Gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=churn_prob,
            title={'text': "Probabilidad de Abandono"},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "darkgray"},
                'steps': [
                    {'range': [0, 0.50], 'color': "#A3E635"}, # Verde
                    {'range': [0.50, 0.75], 'color': "#FACC15"}, # Amarillo
                    {'range': [0.75, 1.0], 'color': "#EF4444"}  # Rojo
                ],
                'threshold': {'line': {'color': "black", 'width': 4}, 'thickness': 0.75, 'value': 0.5}
            }
        ))
        fig.update_layout(height=300, margin=dict(t=50, b=10, l=30, r=30))
        st.plotly_chart(fig, use_container_width=True)

        threshold = 0.5
        risk_level = "BAJO"

        if churn_prob >= 0.75:
            risk_level = "EXTREMADAMENTE ALTO"            
        elif churn_prob >= 0.5:
            risk_level = "ALTO"            
        elif churn_prob >= 0.25:
            risk_level = "MODERADO"
            
        st.metric(
            label="Nivel de Riesgo Determinado", 
            value=f"{risk_level}", 
            delta=f"{churn_prob*100:.2f}% de Probabilidad"
        )

        st.info( f"**Decisión Sugerida:** Dado que la probabilidad de abandono es del **{churn_prob*100:.2f}%**, este cliente está clasificado en riesgo **{risk_level}**. Si la probabilidad supera el 50% ({threshold}), se recomienda intervención activa del equipo de retención.")
            

        




# ==========================================
# PREDICCIÓN POR LOTE 
# ==========================================
with tab2:
    st.markdown("### Subir archivo para predicción masiva")
    st.markdown("""
    El archivo CSV debe contener al menos las siguientes columnas:
    *CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, Geography, Gender*
    """)
    
    uploaded_file = st.file_uploader("Arrastra tu archivo CSV aquí", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # 1. Leer archivo
            df_upload = pd.read_csv(uploaded_file)
            st.write(f" Archivo cargado con **{df_upload.shape[0]}** filas.")
            
            # 2. Botón para ejecutar
            if st.button("EJECUTAR PREDICCIONES", type="primary"):
                with st.spinner('Procesando datos y calculando probabilidades...'):
                    
                    # Llamada a la función de batch en src/predict.py
                    df_result = predict_batch(df_upload)
                    
                    # 3. Mostrar resultados previos
                    st.success(" Predicciones completadas.")
                    st.subheader("Vista Previa de Resultados")
                    
                    # Mostramos las primeras filas, destacando la columna de probabilidad
                    st.dataframe(df_result.head(30).style.highlight_max(axis=0, subset=['Churn_Probability'], color='lightcoral'))
                    
                    # 4. Botón de descarga (Funcionalidad Clave para el usuario)
                    csv = df_result.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label=" Descargar Resultados Completos (CSV)",
                        data=csv,
                        file_name="predicciones_churn.csv",
                        mime="text/csv",
                    )
                    
                    # Dashboard simple de resumen del lote
                    st.markdown("---")
                    st.caption("Resumen del Lote Procesado:")
                    res_col1, res_col2 = st.columns(2)
                    avg_churn = df_result['Churn_Probability'].mean()
                    high_risk_count = df_result[df_result['Churn_Probability'] > 0.5].shape[0]
                    
                    res_col1.metric("Probabilidad Promedio", f"{avg_churn:.2%}")
                    res_col2.metric("Clientes en Riesgo (>50%)", f"{high_risk_count} de {len(df_result)}")

        except Exception as e:
            st.error(f" Ocurrió un error al procesar el archivo: {e}")

