from pathlib import Path
# RUTAS DE DIRECTORIOS

# .parent.parent apunta a la raíz del proyecto.
BASE_DIR = Path(__file__).resolve().parent.parent


DATA_DIR = BASE_DIR / "data"

RAW_DIR = DATA_DIR / "raw"
RAW_TRAIN_FILE = RAW_DIR / "train" / "train.csv"
RAW_INFERENCE_FILE = RAW_DIR / "inference" / "inference.csv"

PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_TRAIN_ORIGINAL_DIR = PROCESSED_DIR / "train origin processed"
# Archivos Processed especificos
TRAIN_PROCESSED_ORIGIN_FILE = PROCESSED_TRAIN_ORIGINAL_DIR / "train_processed.csv"
INFERENCE_PROCESSED_FILE = PROCESSED_DIR / "inference_processed.csv"
TRAIN_SET_FILE = PROCESSED_DIR / "train_set.csv"
TEST_SET_EVALUATE_FILE = PROCESSED_DIR / "test_set_evaluate.csv"


MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "gradient_boosting_v1.joblib"

METRICS_DIR = BASE_DIR / "metrics"
METRICS_FILE = METRICS_DIR / "evaluation_report.json"

LAST_INFERENCE_RESULTS_FILE = PROCESSED_DIR / "last_inference_results.csv"



# PARÁMETROS Y CONSTANTES

TEST_SIZE = 0.20
RANDOM_STATE = 42

TARGET_COLUMN = "Target"

MODEL_PARAMS = {
    'learning_rate': 0.1,
    'max_depth': 4,
    'n_estimators': 300,
    'subsample': 0.8,
    'random_state': RANDOM_STATE 
}

EXPECTED_COLS = [
    'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
    'HasCrCard', 'IsActiveMember', 'Geography', 'Gender'
]