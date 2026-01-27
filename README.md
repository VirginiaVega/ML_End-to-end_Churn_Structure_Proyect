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

El proyecto incluye una interfaz gráfica interactiva desarrollada con **Streamlit**, pensada para que analistas y equipos de negocio puedan utilizar el modelo sin necesidad de escribir código.

Para iniciar la aplicación, ejecuta desde la terminal:
```bash
streamlit run app/app.py
```

La aplicación se abrirá automáticamente en tu navegador (generalmente en http://localhost:8501) y ofrece dos funcionalidades principales:




**A. Predicción por Lote (Batch Inference)**

Para procesar grandes volúmenes de datos simultaneamente. Permite subir un archivo .csv con diferentes clientes, procesarlo con el pipeline completo y descargar los resultados enriquecidos con las probabilidades calculadas. Excelente para análisis masivos o campañas de retención.

<img src="assets/app_demo_batch.png">

**B. Predicción Individual (Tiempo Real)**

Permite ingresar las variables de un cliente (Puntaje, Edad, Saldo Promedio, etc.) para obtener su probabilidad de abandono al instante. Incluye visualización de riesgo mediante gráficos de medidor.

<img src="assets/app_demo_form.png">

## Dashboards incluidos
Ademas de las funcionalidades principales, el proyecto incorpora tres dashboards interactivos desarrollados con **Streamlit**, que permiten explorar datos, analizar el rendimiento del modelo y detectar clientes en riesgo sin intervención técnica. 

**A. Dashboard de Analisis Exploratorio (EDA)**

Permite explorar el dataset procesado utilizado para entrenar el modelo. Incluye la distribución de las variables.

<img src="assets/dashboard_EDA.png">

**B. Dashboard de Evaluación del Modelo**

Muestra el rendimiento del modelo usando el test_set e indicadores guardados. Inlcuye metricas, matriz de confusión e interpretación visual de los resultados. 

<img src="assets/dashboard_model.png">

**C. Dashboard informe Clientes de Alto Riesgo de Abandono**

Presenta un informe interactivo generado a partir del último archivo de inferencia procesado. Permite visualizar qué clientes presentan mayor probabilidad de abandonar. Excelente para equipos de retención y marketing.

<img src="assets/dashboard_report.png">

## Proyecto desarrollado por:
Virginia Vega -  Data Scientist. 2025

📧 Contacto: virginiavegaok@gmail.com

🌐 LinkedIn: linkedin.com/in/virginia-vega-ok

🔗 Accede a la aplicación en Streamlit
https://churnpredictionv.streamlit.app/ 