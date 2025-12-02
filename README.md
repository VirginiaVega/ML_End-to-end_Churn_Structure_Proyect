# CHURN-PREDICTION-ML-PROJECT

## Objetivo del Proyecto

Desarrollo de un modelo de Machine Learning para predecir la **fuga de clientes (Churn)** en una institución financiera. El proyecto sigue un flujo de trabajo estructurado y orquestado, desde la ingesta de datos (ETL) hasta la evaluación del modelo final.

##  Estructura del Directorio

El proyecto sigue la convención de estructura de proyectos de Data Science, siendo la carpeta `src/` el corazón del código modular:

```bash
├── app/ # Futura aplicación de despliegue (Fase 2)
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

Para replicar el ambiente y ejecutar el *pipeline*, sigue estos pasos:

1.  **Clonar el repositorio:**
    ```bash
    git clone https://github.com/VirginiaVega/ML_End-to-end_Churn_Structure_Proyect.git
    cd CHURN-PREDICTION
    ```

2.  **Crear y activar el Entorno Virtual:**
**Opción A: Usando `venv` (Recomendado para Python)**
    ```bash
    python -m venv venv
    source venv/bin/activate  # En Linux/macOS
    # .\venv\Scripts\activate  # En Windows
    ```

    **Opción B: Usando Conda/Miniconda**
    ```bash
    conda create -n churn_env python=3.x  # Cambia 3.x a tu versión de Python
    conda activate churn_env
    ```

3.  **Instalar Dependencias:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Colocar Datos Crudos:**
    * Asegúrate de colocar `train.csv` en `data/raw/train/` y `inference.csv` en `data/raw/inference/`.

##  Ejecución del Pipeline Completo

Una vez que las dependencias están instaladas y los datos crudos están en su lugar, puedes ejecutar el flujo completo de ML con el script de orquestación:

```bash
python pipeline.py