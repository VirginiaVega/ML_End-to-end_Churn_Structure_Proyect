import pandas as pd
import joblib
import numpy as np
import os
from src.config import MODEL_FILE, EXPECTED_COLS, LAST_INFERENCE_RESULTS_FILE
from pathlib import Path

# Cargar el pipeline de ML guardado 
try:
    PIPELINE = joblib.load(MODEL_FILE)
    MODEL_LOADED = True
except FileNotFoundError:
    print(f"Error: No se encontró el archivo del modelo en {MODEL_FILE}. Por favor, entrena el modelo primero.")
    PIPELINE = None
    MODEL_LOADED = False


def predict_single_client(data: dict) -> float:
    if not MODEL_LOADED:
        return 0.5 

    # construir la fila con los datos del diccionario
    data_row = {col: data.get(col) for col in EXPECTED_COLS}
    df_single = pd.DataFrame([data_row])
    
    # asegurar los tipos de datos básicos
    df_single = _enforce_dtypes(df_single)

    # predicción
    probability = PIPELINE.predict_proba(df_single)[:, 1][0]
    return probability



def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    """   
    Args: df (pd.DataFrame): DataFrame con los datos de entrada (maneja columnas extra como ID).
    Returns: pd.DataFrame: El DataFrame original con una columna extra 'Churn_Probability'.
    """
    if not MODEL_LOADED:
        df['Churn_Probability'] = 0.0
        return df

    df_result = df.copy()

    # Filtrar
    try:
        X_batch = df_result[EXPECTED_COLS].copy()
    except KeyError as e:
        raise KeyError(f"El archivo subido no contiene todas las columnas necesarias. Falta: {e}")

    # Asegurar tipos de datos
    X_batch = _enforce_dtypes(X_batch)

    #Predicciones
    probabilities = PIPELINE.predict_proba(X_batch)[:, 1]

    # Adjuntar resultados al DataFrame original
    df_result['Churn_Probability'] = probabilities

    # Guardar resultados del batch para el dashboard de riesgo
    df_result.to_csv(LAST_INFERENCE_RESULTS_FILE, index=False)
    
    return df_result


def _enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Helper para asegurar tipos de datos antes de pasar al pipeline"""
    df['CreditScore'] = df['CreditScore'].astype(int)
    df['Age'] = df['Age'].astype(float)
    df['Tenure'] = df['Tenure'].astype(int)
    df['Balance'] = df['Balance'].astype(float)
    df['NumOfProducts'] = df['NumOfProducts'].astype(int)
    df['HasCrCard'] = df['HasCrCard'].astype(int)
    df['IsActiveMember'] = df['IsActiveMember'].astype(int)
    return df


if __name__ == '__main__':
    # Test simple
    test_data = {
        'CreditScore': 600, 'Age': 40.0, 'Tenure': 3, 'Balance': 60000.0,
        'NumOfProducts': 2, 'HasCrCard': 1, 'IsActiveMember': 1,
        'Geography': 'France', 'Gender': 'Male'
    }
    print(f"Probabilidad Single: {predict_single_client(test_data):.4f}")
