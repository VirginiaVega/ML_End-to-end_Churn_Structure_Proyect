import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.config import TARGET_COLUMN


def get_feature_pipeline(df):

    df_features = df.drop(columns=[TARGET_COLUMN], errors='ignore')
    
    numeric_to_scale = ['CreditScore', 'Age', 'Balance']  # StandardScaler
    numeric_to_onehot = ['NumOfProducts', 'Tenure']       # OneHotEncoder  
    categorical_features = ['Geography', 'Gender']        # OneHotEncoder

    numeric_to_scale = [col for col in numeric_to_scale if col in df_features.columns]
    numeric_to_onehot = [col for col in numeric_to_onehot if col in df_features.columns]
    categorical_features = [col for col in categorical_features if col in df_features.columns]


    scale_transformer = Pipeline(steps=[("scaler", StandardScaler())])
    
    onehot_transformer = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", drop='first'))]
    )
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("scale", scale_transformer, numeric_to_scale),
            ("onehot", onehot_transformer, numeric_to_onehot + categorical_features),
        ],
        remainder="passthrough" #para mantener otras columnas sin cambios
    )
    
    return preprocessor


def split_X_y(df, target=TARGET_COLUMN):
    """Separa X e y asegurando consistencia."""
    X = df.drop(columns=[target])
    y = df[target]

    return X, y