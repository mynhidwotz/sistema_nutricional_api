# -*- coding: utf-8 -*-
"""
Script para reentrenar los modelos del Sistema Nutricional con ML
Ejecutar: python entrenar_modelos.py
"""

import pandas as pd
import sistema_nutricional as sn
import os
from datetime import datetime

print("=" * 80)
print("SCRIPT DE REENTRENAMIENTO DE MODELOS")
print("   Sistema de Análisis Nutricional con Machine Learning")
print("=" * 80)

# =============================================================================
# CARGAR DATOS
# =============================================================================

print("\nPASO 1: CARGANDO DATOS NUTRICIONALES...")
print("-" * 80)

try:
    ruta_csv = "./data/INCAPTCA2009.csv"

    if os.path.exists(ruta_csv):
        df_incap = pd.read_csv(ruta_csv, encoding="utf-8")
        print(f"Tabla nutricional cargada: {len(df_incap)} alimentos")
    else:
        print("Archivo INCAPTCA2009.csv no encontrado")
        print("   Usando datos de ejemplo del sistema")
        df_incap = None

except Exception as e:
    print(f"Error cargando datos: {e}")
    print("   Usando datos de ejemplo del sistema")
    df_incap = None

# =============================================================================
# INICIALIZAR SISTEMA
# =============================================================================

print("\nPASO 2: INICIALIZANDO SISTEMA...")
print("-" * 80)

try:
    sistema = sn.inicializar_sistema(df_incap)
    print("Sistema inicializado correctamente")
except Exception as e:
    print(f"Error inicializando sistema: {e}")
    exit(1)

# =============================================================================
# ENTRENAR MODELOS
# =============================================================================

print("\nPASO 3: ENTRENANDO MODELOS DE MACHINE LEARNING...")
print("-" * 80)

# Entrenar Clasificador de Momento de Comida
print("\n1. Clasificador de Momento de Comida (Random Forest)")
print("   Entrenando con datos de ejemplo...")

try:
    sistema.clasificador_momento.entrenar()
    print("   Clasificador de momento entrenado exitosamente")
except Exception as e:
    print(f"   Error entrenando clasificador de momento: {e}")

# Entrenar Predictor de Porciones
print("\n2. Predictor de Porciones (Gradient Boosting)")
print("   Entrenando con datos de ejemplo...")

try:
    sistema.predictor_porciones.entrenar()
    print("   Predictor de porciones entrenado exitosamente")
except Exception as e:
    print(f"   Error entrenando predictor de porciones: {e}")

# =============================================================================
# GUARDAR MODELOS
# =============================================================================

print("\nPASO 4: GUARDANDO MODELOS ENTRENADOS...")
print("-" * 80)

try:
    os.makedirs("./models", exist_ok=True)
    exito = sn.guardar_modelos(sistema, ruta_modelos="./models")

    if exito:
        print("Modelos guardados en ./models/")
        print("   - clasificador_momento.pkl")
        print("   - vectorizer_momento.pkl")
        print("   - predictor_porciones.pkl")
        print("   - vectorizer_porciones.pkl")
    else:
        print("Hubo problemas al guardar los modelos")

except Exception as e:
    print(f"Error guardando modelos: {e}")

# =============================================================================
# PRUEBA RÁPIDA
# =============================================================================

print("\nPASO 5: PRUEBA RÁPIDA DEL SISTEMA...")
print("-" * 80)

casos_prueba = [
    "Desayuné huevos revueltos con tortillas",
    "Almorcé pollo con arroz",
    "Cené ensalada verde",
]

print("\nProbando análisis con 3 casos de ejemplo:\n")

for i, caso in enumerate(casos_prueba, 1):
    print(f"{i}. '{caso}'")
    try:
        resultado = sistema.analizar_descripcion_completa(caso)
        if resultado:
            print(
                f"   Momento: {resultado['momento']} | "
                f"Porción: {resultado['porcion_predicha']}g | "
                f"Alimentos: {len(resultado['alimentos'])}"
            )
        else:
            print("   No se pudo analizar")
    except Exception as e:
        print(f"   Error: {e}")
    print()

# =============================================================================
# RESUMEN FINAL
# =============================================================================

print("=" * 80)
print("REENTRENAMIENTO COMPLETADO")
print("=" * 80)

print(f"\nRESUMEN:")
print(f"   - Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print(f"   - Modelos entrenados: 2")
print(
    f"   - Datos utilizados: {'INCAPTCA2009.csv' if df_incap is not None else 'Datos de ejemplo'}"
)
print(f"   - Ubicación: ./models/")

print("\nPRÓXIMOS PASOS:")
print("   1. Ejecutar la API: uvicorn app:app --reload")
print("   2. Probar en Postman: POST http://localhost:8000/analyze")
print("   3. Ver documentación: http://localhost:8000/docs")

print("\nPARA AGREGAR MÁS DATOS DE ENTRENAMIENTO:")
print("   - Modifica las listas en ClasificadorMomentoComida y PredictorPorciones")
print("   - O usa el endpoint: POST /add-training-data")
print("   - Luego vuelve a ejecutar: python entrenar_modelos.py")

print("\n" + "=" * 80 + "\n")
