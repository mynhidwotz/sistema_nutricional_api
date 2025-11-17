# -*- coding: utf-8 -*-
"""
API REST para el Sistema de Análisis Nutricional con Machine Learning
"""

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import pandas as pd
import os
from dotenv import load_dotenv
import uvicorn

# Importar el sistema nutricional
import sistema_nutricional as sn

# Cargar variables de entorno
load_dotenv()

# ============================================================================
# CONFIGURACIÓN DE LA API
# ============================================================================

app = FastAPI(
    title="Sistema Nutricional con ML",
    description="API para análisis nutricional usando Machine Learning y NLP",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ============================================================================
# CONFIGURACIÓN DE CORS
# ============================================================================

# Configurar CORS para permitir peticiones desde el frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",  # Vue dev server
        "http://localhost:3000",  # Alternativa común
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos los métodos (GET, POST, OPTIONS, etc.)
    allow_headers=["*"],  # Permite todos los headers
)

# ============================================================================
# MODELOS DE DATOS (Pydantic)
# ============================================================================


class AnalisisRequest(BaseModel):
    texto: str = Field(
        ...,
        description="Descripción de la comida a analizar",
        example="Desayuné huevos revueltos con tortillas y café con leche",
    )


class AnalisisResponse(BaseModel):
    success: bool
    mensaje: Optional[str] = None
    momento: Optional[str] = None
    confianza_momento: Optional[float] = None
    porcion_predicha: Optional[int] = None
    alimentos: Optional[List[str]] = None
    totales: Optional[dict] = None
    distribucion_macronutrientes: Optional[dict] = None
    porcentajes_vdr: Optional[dict] = None


class EntrenamientoRequest(BaseModel):
    datos_csv: Optional[str] = None
    entrenar_momento: bool = True
    entrenar_porciones: bool = True


class HealthResponse(BaseModel):
    status: str
    mensaje: str
    version: str
    modelos_cargados: bool


# ============================================================================
# VARIABLES GLOBALES - SISTEMA
# ============================================================================

sistema = None
modelos_cargados = False

# ============================================================================
# EVENTOS DE INICIO Y CIERRE
# ============================================================================


@app.on_event("startup")
async def startup_event():
    """Se ejecuta al iniciar la API - carga el sistema y modelos"""
    global sistema, modelos_cargados

    print("\n" + "=" * 80)
    print("INICIANDO API DEL SISTEMA NUTRICIONAL")
    print("=" * 80)

    # Cargar datos nutricionales
    ruta_csv = os.getenv("RUTA_CSV", "./data/INCAPTCA2009.csv")

    try:
        if os.path.exists(ruta_csv):
            df_incap = pd.read_csv(ruta_csv, encoding="utf-8")
            print(f"Tabla nutricional cargada: {len(df_incap)} alimentos")
        else:
            print(f"Archivo {ruta_csv} no encontrado, usando datos de ejemplo")
            df_incap = None
    except Exception as e:
        print(f"Error cargando CSV: {e}")
        df_incap = None

    # Inicializar sistema
    print("\nInicializando componentes del sistema...")

    # Suprimir warnings durante inicialización
    import warnings

    warnings.filterwarnings("ignore")

    # Cargar el DataFrame (si no existe, el sistema crea uno de ejemplo)
    if df_incap is None:
        sistema = sn.inicializar_sistema(None)
    else:
        sistema = sn.inicializar_sistema(df_incap)

    # Intentar cargar modelos pre-entrenados
    print("\nCargando modelos de Machine Learning...")
    modelos_cargados = sn.cargar_modelos_entrenados(sistema)

    if not modelos_cargados:
        print("\nNo se encontraron modelos pre-entrenados")
        print("   Entrenando modelos por primera vez...")
        try:
            sistema.clasificador_momento.entrenar()
            sistema.predictor_porciones.entrenar()
            sn.guardar_modelos(sistema)
            modelos_cargados = True
            print("Modelos entrenados y guardados")
        except Exception as e:
            print(f"Error entrenando modelos: {e}")

    print("\n" + "=" * 80)
    print("API LISTA PARA RECIBIR PETICIONES")
    print("=" * 80)
    print(f"Documentación: http://localhost:{os.getenv('PORT', 8000)}/docs")
    print("=" * 80 + "\n")


@app.on_event("shutdown")
async def shutdown_event():
    """Se ejecuta al cerrar la API"""
    print("\nCerrando API del Sistema Nutricional\n")


# ============================================================================
# ENDPOINTS DE LA API
# ============================================================================


@app.get("/", tags=["General"])
async def root():
    """Endpoint raíz - información básica de la API"""
    return {
        "mensaje": "API del Sistema Nutricional con ML",
        "version": "1.0.0",
        "documentacion": "/docs",
        "endpoints": {"health": "/health", "analyze": "/analyze", "train": "/train"},
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """
    Verifica el estado del servicio

    Retorna:
    - Estado del servicio
    - Si los modelos están cargados
    - Versión de la API
    """
    return HealthResponse(
        status="ok" if sistema is not None else "error",
        mensaje=(
            "Servicio funcionando correctamente"
            if sistema is not None
            else "Sistema no inicializado"
        ),
        version="1.0.0",
        modelos_cargados=modelos_cargados,
    )


@app.post("/analyze", response_model=AnalisisResponse, tags=["Análisis"])
async def analizar_comida(request: AnalisisRequest):
    """
    Analiza una descripción de comida y devuelve información nutricional

    Parámetros:
    - texto: Descripción de la comida (ej: "Desayuné huevos con tortillas")

    Retorna:
    - Momento de comida detectado (desayuno, almuerzo, cena, etc.)
    - Porción estimada en gramos
    - Lista de alimentos identificados
    - Valores nutricionales totales
    - Distribución de macronutrientes
    - Porcentajes de valor diario recomendado
    """

    if sistema is None:
        raise HTTPException(status_code=503, detail="Sistema no inicializado")

    try:
        # Analizar la descripción
        resultado = sistema.analizar_descripcion_completa(request.texto)

        if resultado is None:
            return AnalisisResponse(
                success=False,
                mensaje="No se pudo analizar la descripción. Intenta con ingredientes más específicos.",
            )

        # Formatear respuesta
        return AnalisisResponse(
            success=True,
            mensaje="Análisis completado exitosamente",
            momento=resultado["momento"],
            confianza_momento=resultado["confianza_momento"],
            porcion_predicha=resultado["porcion_predicha"],
            alimentos=resultado["alimentos"],
            totales=resultado["totales"],
            distribucion_macronutrientes=resultado["distribucion_macronutrientes"],
            porcentajes_vdr=resultado["porcentajes_vdr"],
        )

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error analizando comida: {str(e)}"
        )


@app.post("/train", tags=["Entrenamiento"])
async def reentrenar_modelos(
    file: Optional[UploadFile] = File(None),
    entrenar_momento: bool = True,
    entrenar_porciones: bool = True,
):
    """
    Reentrena los modelos de Machine Learning

    Parámetros opcionales:
    - file: Archivo CSV con nuevos datos de entrenamiento
    - entrenar_momento: Si se debe reentrenar el clasificador de momento
    - entrenar_porciones: Si se debe reentrenar el predictor de porciones

    Si no se proporciona archivo, usa los datos por defecto
    """

    if sistema is None:
        raise HTTPException(status_code=503, detail="Sistema no inicializado")

    try:
        print("\n" + "=" * 80)
        print("REENTRENANDO MODELOS")
        print("=" * 80)

        # Si hay archivo, procesarlo (futuro: agregar datos al dataset)
        if file:
            print(f"Archivo recibido: {file.filename}")
            # Aquí puedes agregar lógica para procesar nuevos datos
            # Por ahora, solo se reentrena con los datos existentes

        # Reentrenar modelos
        if entrenar_momento:
            print("\nReentrenando clasificador de momento...")
            sistema.clasificador_momento.entrenar()
            print("Clasificador de momento reentrenado")

        if entrenar_porciones:
            print("\nReentrenando predictor de porciones...")
            sistema.predictor_porciones.entrenar()
            print("Predictor de porciones reentrenado")

        # Guardar modelos
        print("\nGuardando modelos...")
        exito = sn.guardar_modelos(sistema)

        if exito:
            return {
                "success": True,
                "mensaje": "Modelos reentrenados y guardados exitosamente",
                "momento_reentrenado": entrenar_momento,
                "porciones_reentrenado": entrenar_porciones,
            }
        else:
            return {
                "success": False,
                "mensaje": "Modelos reentrenados pero hubo un error al guardarlos",
            }

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error reentrenando modelos: {str(e)}"
        )


@app.post("/add-training-data", tags=["Entrenamiento"])
async def agregar_datos_entrenamiento(file: UploadFile = File(...)):
    """
    Agrega nuevos datos al dataset de entrenamiento

    El archivo CSV debe tener las columnas:
    - descripcion: Texto de la comida
    - momento: desayuno, almuerzo, cena, etc.
    - gramos: Peso estimado
    """

    try:
        # Leer CSV
        contents = await file.read()

        # Guardar en carpeta data
        ruta_datos = "./data/datos_entrenamiento.csv"

        # Si existe, agregar al final; si no, crear nuevo
        if os.path.exists(ruta_datos):
            df_existente = pd.read_csv(ruta_datos)
            df_nuevo = pd.read_csv(pd.io.common.BytesIO(contents))
            df_combinado = pd.concat([df_existente, df_nuevo], ignore_index=True)
            df_combinado.to_csv(ruta_datos, index=False)
            mensaje = (
                f"Se agregaron {len(df_nuevo)} registros. Total: {len(df_combinado)}"
            )
        else:
            with open(ruta_datos, "wb") as f:
                f.write(contents)
            df_nuevo = pd.read_csv(ruta_datos)
            mensaje = f"Dataset creado con {len(df_nuevo)} registros"

        return {"success": True, "mensaje": mensaje, "archivo": ruta_datos}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error agregando datos: {str(e)}")


# ============================================================================
# EJECUCIÓN DIRECTA
# ============================================================================

if __name__ == "__main__":
    puerto = int(os.getenv("PORT", 8000))
    debug = os.getenv("DEBUG", "true").lower() == "true"

    uvicorn.run("app:app", host="0.0.0.0", port=puerto, reload=debug)
