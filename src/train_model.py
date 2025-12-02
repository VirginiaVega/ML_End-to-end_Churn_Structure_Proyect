import pandas as pd
import joblib
import os
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.etl import load_processed_data
from src.features import get_feature_pipeline, split_X_y
from src.config import MODEL_PARAMS, MODEL_FILE, MODEL_DIR, TARGET_COLUMN


def train_final_model():

    train_df = load_processed_data(set_name='train')  
    X_train, y_train = split_X_y(train_df)
    
    
    preprocessor = get_feature_pipeline(train_df)

    model = GradientBoostingClassifier(**MODEL_PARAMS)

    pipeline_to_save = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])
    
    print(f"   -> Entrenando modelo Gradient Boosting con params: {MODEL_PARAMS}...")
    pipeline_to_save.fit(X_train, y_train)    

    os.makedirs(MODEL_DIR, exist_ok=True) 
    
    joblib.dump(pipeline_to_save, MODEL_FILE) #Guardar pipeline y modelo para futuro

    print("Modelo entrenado y guardado")



if __name__ == "__main__":
    train_final_model()