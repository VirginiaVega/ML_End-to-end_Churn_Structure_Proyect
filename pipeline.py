import time
from src.etl import run_etl
from src.train_model import train_final_model
from src.evaluate import evaluate


def run_full_pipeline():

    start_time = time.time()
    
    print("=" * 50)
    print(" INICIO ORQUESTACIÓN DEL PROYECTO ML ")
    print("=" * 50)

    print("\n[FASE 1/3] - ETL...")
    try:
        run_etl()
        print(" Fase ETL completada.")
    except Exception as e:
        print(f" Error en la fase ETL: {e}")
        return

    print("\n[FASE 2/3] - Entrenamiento...")
    try:
        train_final_model()
        print(" Fase de Entrenamiento completada.")
    except Exception as e:
        print(f" Error en la fase de Entrenamiento: {e}")
        return
    
    print("\n[FASE 3/3] - Evaluando...")
    try:
        evaluate()
        print(" Fase de Evaluación completada.")
    except Exception as e:
        print(f" Error en la fase de Evaluación: {e}")
        return

    end_time = time.time()
    duration = end_time - start_time
    
    print("=" * 50)
    print(f" FLUJO COMPLETO FINALIZADO EN {duration:.2f} segundos.")
    print("=" * 50)


if __name__ == '__main__':
    run_full_pipeline()