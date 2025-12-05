# CHURN-PREDICTION-ML-PROJECT

## Objetivo del Proyecto

Desarrollo de un modelo de Machine Learning para predecir la **fuga de clientes (Churn)** en una institución financiera. El proyecto sigue un flujo de trabajo estructurado y orquestado, desde la ingesta de datos (ETL) hasta la evaluación del modelo final.

##  Estructura del Directorio

El proyecto sigue la convención de estructura de proyectos de Data Science, siendo la carpeta `src/` el corazón del código modular:

```bash
├── app/ # Aplicación
├── assets/ # Imágenes y recursos estáticos para documentación
├── data/ # Almacena datos crudos y procesados 
├── models/ # Modelos serializados (Pipeline + Modelo final) 
├── metrics/ # Reportes de evaluación del modelo 
├── notebooks/ # EDA y Experimentación
├── src/ # Módulos de código productivo (etl.py, train_model.py, etc.)
│ ├── config.py # Configuración centralizada (Rutas, parámetros, etc.)
│ └── ...
├── pipeline.py # Script principal de orquestación (Entry point)
└── requirements.txt # Dependencias del proyecto

```
## Instalación y Configuración

Para replicar el ambiente y ejecutar el *pipeline*, segui estos pasos:

1.  **Clonar el repositorio:**
    ```bash
    git clone https://github.com/VirginiaVega/ML_End-to-end_Churn_Structure_Proyect.git
    cd CHURN-PREDICTION
    ```

2.  **Crear y activar el Entorno Virtual:**

    **Opción A: Usando `venv`**
    ```bash
    python -m venv venv
    source venv/bin/activate  # Linux/macOS
    # .\venv\Scripts\activate  # Windows
    ```

    **Opción B: Usando Conda/Miniconda**
    ```bash
    conda create -n churn_env python=3.x  # Tu versión de Python
    conda activate churn_env
    ```

3.  **Instalar Dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Colocar Datos Crudos:**
    * Asegurate de colocar `train.csv` en `data/raw/train/` e `inference.csv` en `data/raw/inference/`.
    * Los archivos CSV deben contener al menos las siguientes columnas: 
    CreditScore, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, Geography, Gender.


##  Ejecución del Pipeline Completo

Una vez que las dependencias están instaladas y los datos crudos están en su lugar, podes ejecutar el flujo completo de ML con el script de orquestación:

```bash
python pipeline.py
```

## Uso de la aplicación

El proyecto incluye una interfaz gráfica interactiva desarrollada con **Streamlit** que permite a los usuarios de negocio interactuar con el modelo sin tocar código. 

Para iniciar la aplicación, ejecuta desde la terminal:
```bash
streamlit run app/app.py
```

La aplicación se abre en tu navegador (usualmente en http://localhost:8501) y cuenta con dos funcionalidades principales:

**A. Predicción Individual (Tiempo Real)**

Permite ingresar las variables de un cliente (Puntaje, Edad, Saldo Promedio, etc.) para obtener su probabilidad de abandono al instante. Incluye visualización de riesgo mediante gráficos de medidor.

<img src="assets/app_demo_form.png">


**B. Predicción por Lote (Batch Inference)**

Para procesar grandes volúmenes de datos. Permite subir un archivo .csv, procesarlo con el pipeline completo y descargar los resultados con las probabilidades calculadas.

<img src="assets/app_demo_batch.png">