import streamlit as st
import importlib.util
import sys
from pathlib import Path

st.set_page_config(
    page_title="Sistema de Churn - Dashboard",
    layout="centered",
    initial_sidebar_state="expanded"
)


with st.sidebar:
    st.title("Sistema de prediccion de abandono")
    st.markdown("---")
    
    page = st.radio(
        "Selecciona módulo:",
        [
            "🏠 Predicciones",
            "📊 Análisis Exploratorio (EDA)",
            "📈 Evaluación del Modelo",
            "🚨 Clientes de Alto Riesgo"
        ]
    )
    
    st.markdown("---")
    st.caption("v1.0 - Sistema de Predicción de abandono de clientes")


if page == "🏠 Predicciones":    
    aplicaciones_path = Path(__file__).parent / "aplicaciones.py"
    
    if aplicaciones_path.exists():
        spec = importlib.util.spec_from_file_location("aplicaciones", aplicaciones_path)
        aplicaciones_module = importlib.util.module_from_spec(spec)
        sys.modules["aplicaciones"] = aplicaciones_module
        spec.loader.exec_module(aplicaciones_module)
    else:
        st.error(f"No se encontró el archivo: {aplicaciones_path}")
        st.info("Asegúrate de que el archivo 'aplicaciones.py' existe en la carpeta 'app/'")
    
elif page == "📊 Análisis Exploratorio (EDA)":
    eda_path = Path(__file__).parent / "eda_dashboard.py"
    
    if eda_path.exists():
        spec = importlib.util.spec_from_file_location("eda_dashboard", eda_path)
        eda_module = importlib.util.module_from_spec(spec)
        sys.modules["eda_dashboard"] = eda_module
        spec.loader.exec_module(eda_module)
    else:
        st.error(f"No se encontró el archivo: {eda_path}")
        st.info("Asegúrate de que el archivo 'eda_dashboard.py' existe en la carpeta 'app/'")
    
elif page == "📈 Evaluación del Modelo":
    eval_path = Path(__file__).parent / "evaluation_dashboard.py"
    
    if eval_path.exists():
        spec = importlib.util.spec_from_file_location("evaluation_dashboard", eval_path)
        eval_module = importlib.util.module_from_spec(spec)
        sys.modules["evaluation_dashboard"] = eval_module
        spec.loader.exec_module(eval_module)
    else:
        st.error(f"No se encontró el archivo: {eval_path}")
        st.info("Asegúrate de que el archivo 'evaluation_dashboard.py' existe en la carpeta 'app/'")
    
elif page == "🚨 Clientes de Alto Riesgo":
    high_risk_path = Path(__file__).parent / "high_risk_dashboard.py"
    
    if high_risk_path.exists():
        spec = importlib.util.spec_from_file_location("high_risk_dashboard", high_risk_path)
        high_module = importlib.util.module_from_spec(spec)
        sys.modules["high_risk_dashboard"] = high_module
        spec.loader.exec_module(high_module)
    else:
        st.error(f"No se encontró el archivo: {high_risk_path}")
        st.info("Asegúrate de que el archivo 'high_risk_dashboard.py' existe en la carpeta 'app/'")





