import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import (
    RAW_TRAIN_FILE, RAW_INFERENCE_FILE, PROCESSED_DIR,
    PROCESSED_TRAIN_ORIGINAL_DIR, TRAIN_PROCESSED_ORIGIN_FILE,
    INFERENCE_PROCESSED_FILE, TRAIN_SET_FILE, TEST_SET_EVALUATE_FILE,
    TARGET_COLUMN, TEST_SIZE, RANDOM_STATE
)


def load_raw_data():
    train = pd.read_csv(RAW_TRAIN_FILE)
    inference = pd.read_csv(RAW_INFERENCE_FILE)
    return train, inference


def clean_data(df):
    df = df.copy()     
    df = df.drop(columns=["CustomerId", "Surname", "id", "EstimatedSalary"], errors='ignore')#Eliminar columnas    
    df = df.rename(columns={"Exited": TARGET_COLUMN})# Renombrar target
    # Transformaciones de float -> int
    df["IsActiveMember"] = df["IsActiveMember"].astype(int) 
    df["HasCrCard"] = df["HasCrCard"].astype(int)
    df["HasCrCard"] = df["HasCrCard"].astype(int)
    df["IsActiveMember"] = df["IsActiveMember"].astype(int)
    return df 


def save_processed_data(train, inference):
    PROCESSED_DIR.mkdir(exist_ok=True, parents=True)
    PROCESSED_TRAIN_ORIGINAL_DIR.mkdir(exist_ok=True, parents=True)

    train.to_csv(TRAIN_PROCESSED_ORIGIN_FILE, index=False) #guardar en carpeta en processed/
    inference.to_csv(INFERENCE_PROCESSED_FILE, index=False) #guardar en processed/



def split_and_save():
    # 1. Cargar el dataset train_processed que es el limpio completo 
    df_clean = pd.read_csv(TRAIN_PROCESSED_ORIGIN_FILE)#VIENE DE CARPETA en processed

    # 2. Separar X e y antes de hacer el split
    X = df_clean.drop(columns=[TARGET_COLUMN])
    y = df_clean[TARGET_COLUMN]

    # 3. Dividir el 100% de los datos que tienen Target
    X_train_final, X_test_final, y_train_final, y_test_final = train_test_split( 
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    # 4. Reunir y guardar los sets separados
    train_set_df = pd.concat([X_train_final, y_train_final], axis=1)
    test_set_df = pd.concat([X_test_final, y_test_final], axis=1)

    train_set_df.to_csv(TRAIN_SET_FILE, index=False) #en processed/
    test_set_df.to_csv(TEST_SET_EVALUATE_FILE, index=False) #en processed/




def load_processed_data(set_name: str):
    """Carga el conjunto de datos procesado especificado (train, test o inference)."""
    if set_name == 'train':
        return pd.read_csv(TRAIN_SET_FILE)
    elif set_name == 'test':
        return pd.read_csv(TEST_SET_EVALUATE_FILE)
    elif set_name == 'inference':
        # Este archivo no tiene la columna target
        return pd.read_csv(INFERENCE_PROCESSED_FILE)
    else:
        raise ValueError("set_name debe ser 'train', 'test' o 'inference'")



def run_etl():
    """Pipeline completo de ETL."""
    #cargar datasets train e inference originales
    train_raw, inference_raw = load_raw_data()
    #limpar ambos
    train_clean = clean_data(train_raw)
    inference_clean = clean_data(inference_raw)
    #guardar ambos en processed (train en processed/train origin processed e inference solo en processed/)
    save_processed_data(train_clean, inference_clean)
    #dividir el dataset train_processed.csv en train_set.csv y test_set_evaluate.csv
    split_and_save()
    print("ETL completado y guardado en /data/processed")


if __name__ == '__main__':
    run_etl()