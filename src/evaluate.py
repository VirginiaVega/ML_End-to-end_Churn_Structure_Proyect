import pandas as pd
import joblib
import json
import os
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report
)

from src.etl import load_processed_data
from src.features import split_X_y
from src.config import MODEL_FILE, METRICS_FILE, METRICS_DIR, TARGET_COLUMN


def evaluate():

    test_df = load_processed_data(set_name='test')

    X_test, y_test = split_X_y(test_df)

    print(f"   -> Cargando modelo desde {MODEL_FILE}...")
    try:
        pipeline = joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print("Error: No se encontró el archivo del modelo. Ejecuta train_model.py primero.")
        return

    y_pred = pipeline.predict(X_test)
    
    y_prob = pipeline.predict_proba(X_test)[:, 1] 

    print("   -> Calculando métricas...")
    
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }

    # Reporte
    print("\n" + "="*40)
    print(" REPORTE DE RESULTADOS (Test Set)")
    print("="*40)

    print(f"ROC_AUC (Area bajo curva): {metrics['roc_auc']:.4f}")
    print(f"F1-Score (Clase 1): {metrics['f1_score']:.4f}")
    
    print("\nMatriz de Confusión:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("="*40)



    # Guardar métricas en archivo (Para auditoría/historial)
    print(f"\n   -> Guardando métricas en {METRICS_FILE}...")
    os.makedirs(METRICS_DIR, exist_ok=True)
    
    with open(METRICS_FILE, 'w') as f:
        json.dump(metrics, f, indent=4)
        
    print(" Evaluación finalizada.")



if __name__ == "__main__":
    evaluate()