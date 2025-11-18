# -*- coding: utf-8 -*-
import spacy
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter
from difflib import get_close_matches
import joblib
import warnings
import os

# Importar buscador nutricional
from buscador_nutricional import BuscadorNutricional

warnings.filterwarnings("ignore")


print("=" * 80)
print("SISTEMA DE ANÁLISIS NUTRICIONAL CON MACHINE LEARNING")
print("   Proyecto de Inteligencia Artificial")
print("=" * 80)
print("\nCargando dependencias...")

# Cargar modelo de spaCy
try:
    nlp = spacy.load("es_core_news_sm")
    print("Modelo spaCy cargado")
except:
    print("Instalando modelo spaCy...")
    import os

    os.system("python -m spacy download es_core_news_sm")
    nlp = spacy.load("es_core_news_sm")

print("\nCargando tabla nutricional INCAP TCA 2009...")

# Cargar la tabla nutricional
try:
    df_incap = pd.read_csv("./data/INCAPTCA2009.csv", encoding="utf-8")
    print(f"Tabla cargada: {len(df_incap)} alimentos")
    print(f"Grupos de alimentos: {df_incap['GRUPO'].nunique()}")
except FileNotFoundError:
    print("ERROR: Archivo INCAPTCA2009.csv no encontrado en ./data/")
    print("Por favor, asegúrate de que el archivo existe en la ruta correcta.")
    # Crear DataFrame vacío para evitar errores posteriores
    df_incap = pd.DataFrame(
        columns=[
            "NOMBRE",
            "GRUPO",
            "Energia(kcal)",
            "Proteina(g)",
            "Grasa_Total(g)",
            "HDC(g)",
            "Fibra_Dietetica(g)",
            "Calcio(mg)",
            "Hierro(mg)",
            "Vita_C(mg)",
            "Vita_A_EQ_Retinol(mcg)",
        ]
    )


#   1. ANÁLISIS DE TEXTO (NLP) - AnalizadorTexto
class AnalizadorTexto:
    """Clase para procesar y analizar texto en español usando NLP"""

    def __init__(self):
        self.nlp = nlp
        self.stopwords = {
            "de",
            "con",
            "y",
            "a",
            "la",
            "el",
            "en",
            "un",
            "una",
            "los",
            "las",
            "al",
            "del",
            "para",
            "por",
            "como",
            "sin",
            "sobre",
            "entre",
            "comí",
            "cené",
            "almorcé",
            "desayuné",
            "probé",
            "tomé",
            "tengo",
            "quiero",
            "voy",
            "fui",
            "hace",
            "hoy",
            "ayer",
            "mañana",
            "muy",
            "poco",
            "mucho",
            "más",
            "menos",
        }

        # Lista de ingredientes comunes prioritarios
        self.ingredientes_comunes = {
            "huevo",
            "huevos",
            "pescado",
            "pollo",
            "carne",
            "arroz",
            "frijol",
            "frijoles",
            "tortilla",
            "tortillas",
            "pan",
            "leche",
            "queso",
            "pasta",
            "papa",
            "papas",
            "tomate",
            "lechuga",
            "zanahoria",
            "aguacate",
            "platano",
            "plátano",
            "manzana",
            "naranja",
            "café",
            "cafe",
            "té",
            "te",
            "jugo",
            "agua",
            "sopa",
            "ensalada",
            "atún",
            "atun",
            "pollo",
            "res",
            "cerdo",
            "lentejas",
            "garbanzos",
            "yogurt",
            "avena",
            "cereal",
            "mantequilla",
            "aceite",
            "azucar",
            "azúcar",
            "sal",
            "limon",
            "limón",
            "cebolla",
            "ajo",
            "chile",
            "salsa",
            "crema",
            "elote",
            "maiz",
            "maíz",
            "verduras",
            "vegetales",
            "frutas",
        }

    def limpiar_texto(self, texto):
        """Limpia y normaliza el texto"""
        texto = texto.lower()
        texto = re.sub(r"[^\wáéíóúüñ\s]", " ", texto)
        texto = re.sub(r"\s+", " ", texto).strip()
        return texto

    def extraer_ingredientes(self, texto):
        """Extrae ingredientes del texto usando estrategia híbrida"""
        texto_limpio = self.limpiar_texto(texto)
        ingredientes = []

        # ESTRATEGIA 1: Buscar ingredientes comunes directamente (PRIORITARIO)
        palabras = texto_limpio.split()
        for palabra in palabras:
            if palabra in self.ingredientes_comunes and palabra not in self.stopwords:
                if palabra not in ingredientes:
                    ingredientes.append(palabra)

        # ESTRATEGIA 2: Usar spaCy solo como complemento
        try:
            doc = self.nlp(texto_limpio)

            # Extraer sustantivos
            for token in doc:
                if token.pos_ in ["NOUN", "PROPN"] and token.text not in self.stopwords:
                    if len(token.text) > 2 and token.text not in ingredientes:
                        ingredientes.append(token.text)

            # Extraer frases nominales cortas
            for chunk in doc.noun_chunks:
                texto_chunk = chunk.text.strip()
                if (
                    texto_chunk not in self.stopwords
                    and len(texto_chunk.split()) <= 2
                    and texto_chunk not in ingredientes
                ):
                    ingredientes.append(texto_chunk)
        except Exception as e:
            # Si spaCy falla, continuamos solo con los ingredientes comunes detectados
            pass

        # Eliminar duplicados manteniendo el orden
        ingredientes_unicos = []
        for ing in ingredientes:
            if ing not in ingredientes_unicos:
                ingredientes_unicos.append(ing)

        # Si no se encontró nada, intentar con todas las palabras no stopwords
        if not ingredientes_unicos:
            for palabra in palabras:
                if palabra not in self.stopwords and len(palabra) > 2:
                    ingredientes_unicos.append(palabra)

        return ingredientes_unicos


#   2. CLASIFICACIÓN ML - ClasificadorMomentoComida
class ClasificadorMomentoComida:
    """
     MODELO DE MACHINE LEARNING #1
    Algoritmo: Random Forest Classifier
    Propósito: Clasificar si una descripción corresponde a desayuno, almuerzo o cena
    Features: TF-IDF de las descripciones de comidas
    """

    def __init__(self):
        # Vectorizador TF-IDF para convertir texto en features
        self.vectorizador = TfidfVectorizer(
            max_features=200, ngram_range=(1, 2), min_df=1
        )

        # Random Forest Classifier
        self.modelo = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
        )

        self.entrenado = False
        self.clases = None

    def crear_dataset_entrenamiento(self):
        """
        Carga dataset de entrenamiento desde archivo CSV
        Requiere: ./data/datasets/momentos_comida.csv
        """
        ruta_dataset = "./data/datasets/momentos_comida.csv"

        if not os.path.exists(ruta_dataset):
            raise FileNotFoundError(
                f"\nERROR: Dataset no encontrado: {ruta_dataset}\n"
                f"Por favor, asegúrate de que el archivo existe con las columnas:\n"
                f"  - descripcion: texto de la comida\n"
                f"  - momento: desayuno, almuerzo o cena"
            )

        try:
            df = pd.read_csv(ruta_dataset, encoding="utf-8")

            # Validar columnas requeridas
            if "descripcion" not in df.columns or "momento" not in df.columns:
                raise ValueError(
                    f"El archivo CSV debe tener las columnas: 'descripcion' y 'momento'\n"
                    f"Columnas encontradas: {list(df.columns)}"
                )

            # Verificar que hay datos
            if len(df) == 0:
                raise ValueError("El dataset está vacío")

            return df

        except Exception as e:
            raise Exception(f"Error al cargar dataset de momentos: {e}")

    def entrenar(self):
        """Entrena el modelo de clasificación"""
        print("\n" + "=" * 80)
        print("ENTRENANDO MODELO DE MACHINE LEARNING #1")
        print("   Clasificador de Momento de Comida")
        print("=" * 80)

        # Crear dataset
        df = self.crear_dataset_entrenamiento()
        print(f"\nDataset de entrenamiento:")
        print(f"   Total de ejemplos: {len(df)}")
        print(f"   Distribución de clases:")
        print(df["momento"].value_counts())

        # Preparar datos
        X = df["descripcion"]
        y = df["momento"]
        self.clases = y.unique()

        # Vectorizar texto con TF-IDF
        print(f"\nVectorizando texto con TF-IDF...")
        X_vectorizado = self.vectorizador.fit_transform(X)
        print(f"   Shape de features: {X_vectorizado.shape}")
        print(
            f"   Features extraídos: {len(self.vectorizador.get_feature_names_out())} palabras/bigramas"
        )

        # Dividir en entrenamiento y prueba
        X_train, X_test, y_train, y_test = train_test_split(
            X_vectorizado, y, test_size=0.25, random_state=42, stratify=y
        )

        print(f"\nDivisión de datos:")
        print(f"   Entrenamiento: {X_train.shape[0]} ejemplos")
        print(f"   Prueba: {X_test.shape[0]} ejemplos")

        # Entrenar Random Forest
        print(f"\nEntrenando Random Forest Classifier...")
        print(f"   Parámetros: n_estimators=100, max_depth=10")
        self.modelo.fit(X_train, y_train)

        # Evaluar
        precision_train = self.modelo.score(X_train, y_train)
        precision_test = self.modelo.score(X_test, y_test)

        # Validación cruzada
        scores_cv = cross_val_score(
            self.modelo, X_vectorizado, y, cv=3, scoring="accuracy"
        )

        print(f"\nModelo entrenado exitosamente!")
        print(f"\nMÉTRICAS DE EVALUACIÓN:")
        print(f"   Precisión en entrenamiento: {precision_train*100:.2f}%")
        print(f"   Precisión en prueba: {precision_test*100:.2f}%")
        print(
            f"   Validación cruzada (3-fold): {scores_cv.mean()*100:.2f}% (±{scores_cv.std()*100:.2f}%)"
        )

        # Reporte de clasificación
        y_pred = self.modelo.predict(X_test)
        print(f"\nReporte de Clasificación Detallado:")
        print(classification_report(y_test, y_pred, zero_division=0))

        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred, labels=self.clases)
        print(f"Matriz de Confusión:")
        print(pd.DataFrame(cm, index=self.clases, columns=self.clases))

        self.entrenado = True

        # Feature importance
        if hasattr(self.modelo, "feature_importances_"):
            feature_names = self.vectorizador.get_feature_names_out()
            importances = self.modelo.feature_importances_
            top_indices = importances.argsort()[-10:][::-1]

            print(f"\nTop 10 palabras más importantes para la clasificación:")
            for i, idx in enumerate(top_indices, 1):
                print(
                    f"   {i}. '{feature_names[idx]}' (importancia: {importances[idx]:.4f})"
                )

        return {
            "precision_train": precision_train,
            "precision_test": precision_test,
            "cv_scores": scores_cv,
        }

    def clasificar(self, descripcion):
        """Clasifica una descripción de comida"""
        if not self.entrenado:
            self.entrenar()

        X = self.vectorizador.transform([descripcion])
        momento = self.modelo.predict(X)[0]
        probabilidades = self.modelo.predict_proba(X)[0]
        confianza = probabilidades.max()

        return {
            "momento": momento,
            "confianza": confianza,
            "probabilidades": {
                clase: prob for clase, prob in zip(self.modelo.classes_, probabilidades)
            },
        }


# 3. PREDICCIÓN ML - PredictorPorciones
class PredictorPorciones:
    """
    MODELO DE MACHINE LEARNING #2
    Algoritmo: Gradient Boosting Regressor
    Propósito: Predecir el tamaño de porción en gramos
    Features: Cantidad de palabras, indicadores de tamaño, tipo de comida
    """

    def __init__(self):
        # Gradient Boosting para regresión
        self.modelo = GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        )

        # Encoder para características categóricas
        self.encoder_descriptor = LabelEncoder()
        self.encoder_tipo_comida = LabelEncoder()

        self.entrenado = False

    def crear_dataset_entrenamiento(self):
        """
        Carga dataset de entrenamiento desde archivo CSV
        Requiere: ./data/datasets/porciones.csv
        """
        ruta_dataset = "./data/datasets/porciones.csv"

        if not os.path.exists(ruta_dataset):
            raise FileNotFoundError(
                f"\nERROR: Dataset no encontrado: {ruta_dataset}\n"
                f"Por favor, asegúrate de que el archivo existe con las columnas:\n"
                f"  - descripcion: texto de la comida\n"
                f"  - cantidad_palabras: número de palabras\n"
                f"  - tiene_cantidad: 1 o 0\n"
                f"  - descriptor_tamano: plato, taza, etc.\n"
                f"  - tipo_comida: arroz, pollo, etc.\n"
                f"  - gramos_reales: peso en gramos"
            )

        try:
            df = pd.read_csv(ruta_dataset, encoding="utf-8")

            # Validar columnas requeridas
            columnas_requeridas = [
                "descripcion",
                "cantidad_palabras",
                "tiene_cantidad",
                "descriptor_tamano",
                "tipo_comida",
                "gramos_reales",
            ]

            columnas_faltantes = [
                col for col in columnas_requeridas if col not in df.columns
            ]
            if columnas_faltantes:
                raise ValueError(
                    f"Faltan columnas en el CSV: {columnas_faltantes}\n"
                    f"Columnas encontradas: {list(df.columns)}\n"
                    f"Columnas requeridas: {columnas_requeridas}"
                )

            # Verificar que hay datos
            if len(df) == 0:
                raise ValueError("El dataset está vacío")

            return df

        except Exception as e:
            raise Exception(f"Error al cargar dataset de porciones: {e}")

    def entrenar(self):
        """Entrena el modelo de regresión"""
        print("\n" + "=" * 80)
        print("ENTRENANDO MODELO DE MACHINE LEARNING #2")
        print("   Predictor de Porciones (Regresión)")
        print("=" * 80)

        df = self.crear_dataset_entrenamiento()
        print(f"\nDataset de entrenamiento:")
        print(f"   Total de ejemplos: {len(df)}")
        print(
            f"   Rango de porciones: {df['gramos_reales'].min()}-{df['gramos_reales'].max()}g"
        )
        print(f"   Promedio: {df['gramos_reales'].mean():.1f}g")

        # Codificar variables categóricas
        print(f"\nCodificando variables categóricas...")
        self.encoder_descriptor.fit(df["descriptor_tamano"])
        self.encoder_tipo_comida.fit(df["tipo_comida"])

        # Crear features
        X = pd.DataFrame(
            {
                "cantidad_palabras": df["cantidad_palabras"],
                "tiene_cantidad": df["tiene_cantidad"],
                "descriptor_encoded": self.encoder_descriptor.transform(
                    df["descriptor_tamano"]
                ),
                "tipo_comida_encoded": self.encoder_tipo_comida.transform(
                    df["tipo_comida"]
                ),
            }
        )

        y = df["gramos_reales"]

        print(f"   Shape de features: {X.shape}")
        print(f"   Features: {list(X.columns)}")

        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"\nDivisión de datos:")
        print(f"   Entrenamiento: {len(X_train)} ejemplos")
        print(f"   Prueba: {len(X_test)} ejemplos")

        # Entrenar modelo
        print(f"\nEntrenando Gradient Boosting Regressor...")
        print(f"   Parámetros: n_estimators=100, max_depth=5, learning_rate=0.1")
        self.modelo.fit(X_train, y_train)

        # Evaluar
        y_pred_train = self.modelo.predict(X_train)
        y_pred_test = self.modelo.predict(X_test)

        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)

        rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

        print(f"\nModelo entrenado exitosamente!")
        print(f"\nMÉTRICAS DE EVALUACIÓN:")
        print(f"   R² Score (entrenamiento): {r2_train:.4f}")
        print(f"   R² Score (prueba): {r2_test:.4f}")
        print(f"   RMSE (entrenamiento): {rmse_train:.2f}g")
        print(f"   RMSE (prueba): {rmse_test:.2f}g")

        # Mostrar algunas predicciones
        print(f"\nEjemplos de predicciones vs valores reales:")
        for i in range(min(5, len(X_test))):
            real = y_test.iloc[i]
            pred = y_pred_test[i]
            diff = abs(real - pred)
            print(
                f"   Real: {real:3.0f}g  |  Predicho: {pred:3.0f}g  |  Diferencia: {diff:3.0f}g"
            )

        self.entrenado = True

        # Feature importance
        if hasattr(self.modelo, "feature_importances_"):
            importances = self.modelo.feature_importances_
            print(f"\n🔝 Importancia de features:")
            for i, col in enumerate(X.columns):
                print(f"   {col}: {importances[i]:.4f}")

        return {
            "r2_train": r2_train,
            "r2_test": r2_test,
            "rmse_train": rmse_train,
            "rmse_test": rmse_test,
        }

    def predecir_gramos(self, descripcion):
        """Predice gramos basado en descripción"""
        if not self.entrenado:
            self.entrenar()

        # Extraer features simples
        palabras = len(descripcion.split())
        tiene_cantidad = any(
            num in descripcion.lower()
            for num in [
                "un",
                "dos",
                "tres",
                "cuatro",
                "medio",
                "media",
                "poco",
                "mucho",
                "grande",
                "pequeño",
                "1",
                "2",
                "3",
                "4",
            ]
        )

        # Buscar descriptor conocido
        descriptor = "plato"  # default
        for desc in self.encoder_descriptor.classes_:
            if desc in descripcion.lower():
                descriptor = desc
                break

        # Buscar tipo de comida conocido
        tipo_comida = "arroz"  # default
        for tipo in self.encoder_tipo_comida.classes_:
            if tipo in descripcion.lower():
                tipo_comida = tipo
                break

        try:
            descriptor_encoded = self.encoder_descriptor.transform([descriptor])[0]
        except:
            descriptor_encoded = 0

        try:
            tipo_comida_encoded = self.encoder_tipo_comida.transform([tipo_comida])[0]
        except:
            tipo_comida_encoded = 0

        # Crear features
        X = pd.DataFrame(
            {
                "cantidad_palabras": [palabras],
                "tiene_cantidad": [int(tiene_cantidad)],
                "descriptor_encoded": [descriptor_encoded],
                "tipo_comida_encoded": [tipo_comida_encoded],
            }
        )

        # Predecir
        gramos = self.modelo.predict(X)[0]

        # Limitar a rangos razonables
        gramos = max(20, min(500, gramos))

        return {
            "gramos": round(gramos),
            "descriptor_detectado": descriptor,
            "tipo_comida_detectado": tipo_comida,
        }


# BuscadorNutricional ahora está en buscador_nutricional.py
# Se importa al inicio del archivo

# │  5. ANÁLISIS FINAL - AnalizadorNutricional                 │


class AnalizadorNutricional:
    """Analiza el perfil nutricional de una comida"""

    def __init__(self):
        # segun oms
        self.recomendaciones_diarias = {
            "energia_kcal": 2000,
            "proteina_g": 50,
            "grasa_g": 65,
            "carbohidratos_g": 300,
            "fibra_g": 25,
            "calcio_mg": 1000,
            "hierro_mg": 18,
            "vitamina_c_mg": 75,
            "vitamina_a_mcg": 900,
        }

    def analizar_comida(self, alimentos_info, porcion_gramos=100):
        """Analiza comida ajustando por porción"""
        if not alimentos_info:
            return None

        # Ajustar valores por porción
        factor_porcion = porcion_gramos / 100

        totales = {}
        for nutriente in [
            "energia_kcal",
            "proteina_g",
            "grasa_g",
            "carbohidratos_g",
            "fibra_g",
            "calcio_mg",
            "hierro_mg",
            "vitamina_c_mg",
            "vitamina_a_mcg",
        ]:
            suma = 0
            for alimento in alimentos_info:
                valor = alimento.get(nutriente, 0)
                if pd.notna(valor):
                    suma += float(valor) * factor_porcion
            totales[nutriente] = suma

        # Calcular porcentajes de VDR
        porcentajes_vdr = {}
        for nutriente, valor in totales.items():
            if nutriente in self.recomendaciones_diarias:
                vdr = self.recomendaciones_diarias[nutriente]
                porcentajes_vdr[nutriente] = (valor / vdr) * 100

        # Distribución de macronutrientes
        total_calorias_macro = (
            totales["proteina_g"] * 4
            + totales["grasa_g"] * 9
            + totales["carbohidratos_g"] * 4
        )

        distribucion = {
            "proteina_pct": (
                (totales["proteina_g"] * 4 / total_calorias_macro * 100)
                if total_calorias_macro > 0
                else 0
            ),
            "grasa_pct": (
                (totales["grasa_g"] * 9 / total_calorias_macro * 100)
                if total_calorias_macro > 0
                else 0
            ),
            "carbohidratos_pct": (
                (totales["carbohidratos_g"] * 4 / total_calorias_macro * 100)
                if total_calorias_macro > 0
                else 0
            ),
        }

        return {
            "alimentos": [a["nombre"] for a in alimentos_info],
            "totales": totales,
            "porcentajes_vdr": porcentajes_vdr,
            "distribucion_macronutrientes": distribucion,
            "porcion_gramos": porcion_gramos,
        }


class SistemaNutricionalConML:
    """Sistema completo que integra NLP, ML y análisis nutricional"""

    def __init__(self, df_incap):
        print("\n" + "=" * 80)
        print("INICIALIZANDO SISTEMA COMPLETO CON MACHINE LEARNING")
        print("=" * 80)

        self.analizador_texto = AnalizadorTexto()
        # 4. BÚSQUEDA NUTRICIONAL - BuscadorNutricional
        self.buscador = BuscadorNutricional(df_incap)
        self.analizador_nutricional = AnalizadorNutricional()

        # Modelos de ML
        self.clasificador_momento = ClasificadorMomentoComida()
        self.predictor_porciones = PredictorPorciones()

        print("\nComponentes inicializados:")
        print("   - Analizador de texto (NLP con spaCy)")
        print("   - Buscador nutricional (tabla INCAP)")
        print("   - Clasificador de momento (ML - Random Forest)")
        print("   - Predictor de porciones (ML - Gradient Boosting)")

    def analizar_descripcion_completa(self, texto):
        """Análisis completo con ML"""
        print(f"\n{'='*80}")
        print(f"ANÁLISIS COMPLETO: '{texto}'")
        print(f"{'='*80}\n")

        # PASO 1: Clasificar momento con ML
        print("PASO 1: CLASIFICACIÓN CON MACHINE LEARNING")
        print("-" * 80)
        clasificacion_momento = self.clasificador_momento.clasificar(texto)
        print(f"Momento detectado: {clasificacion_momento['momento'].upper()}")
        print(f"   Confianza: {clasificacion_momento['confianza']*100:.1f}%")
        print(f"   Probabilidades:")
        for momento, prob in clasificacion_momento["probabilidades"].items():
            print(f"      - {momento}: {prob*100:.1f}%")

        # PASO 2: Predecir porción con ML
        print(f"\nPASO 2: PREDICCIÓN DE PORCIÓN CON MACHINE LEARNING")
        print("-" * 80)
        prediccion_porcion = self.predictor_porciones.predecir_gramos(texto)
        print(f"Porción estimada: {prediccion_porcion['gramos']}g")
        print(
            f"   Descriptor detectado: '{prediccion_porcion['descriptor_detectado']}'"
        )
        print(f"   Tipo de comida: '{prediccion_porcion['tipo_comida_detectado']}'")

        # PASO 3: Extraer ingredientes con NLP
        print(f"\nPASO 3: EXTRACCIÓN DE INGREDIENTES (NLP)")
        print("-" * 80)
        ingredientes = self.analizador_texto.extraer_ingredientes(texto)
        print(f"Ingredientes detectados: {ingredientes}")

        if not ingredientes:
            print("   No se encontraron ingredientes reconocidos\n")
            return None

        # PASO 4: Buscar información nutricional
        print(f"\nPASO 4: BÚSQUEDA DE INFORMACIÓN NUTRICIONAL")
        print("-" * 80)
        alimentos_encontrados = []
        alimentos_no_encontrados = []

        for ing in ingredientes:
            info = self.buscador.buscar(ing)
            if info:
                alimentos_encontrados.append(info)
                print(f"   [OK] {ing:20} → {info['nombre']}")
            else:
                alimentos_no_encontrados.append(ing)
                print(f"   [X] {ing:20} → No encontrado")

        if not alimentos_encontrados:
            print("\n   No se encontró información nutricional\n")
            return None

        # PASO 5: Análisis nutricional con porción ajustada
        print(f"\nPASO 5: ANÁLISIS NUTRICIONAL")
        print("-" * 80)
        analisis = self.analizador_nutricional.analizar_comida(
            alimentos_encontrados, porcion_gramos=prediccion_porcion["gramos"]
        )

        # Agregar información de ML al análisis
        analisis["momento"] = clasificacion_momento["momento"]
        analisis["confianza_momento"] = clasificacion_momento["confianza"]
        analisis["porcion_predicha"] = prediccion_porcion["gramos"]

        self._mostrar_resultados(analisis, alimentos_no_encontrados)

        return analisis

    def _mostrar_resultados(self, analisis, no_encontrados):
        """Muestra resultados del análisis"""
        print("\n" + "=" * 80)
        print("RESUMEN FINAL DEL ANÁLISIS")
        print("=" * 80)

        print(f"\nRESULTADOS DE MACHINE LEARNING:")
        print(
            f"   Momento: {analisis['momento'].upper()} (confianza: {analisis['confianza_momento']*100:.1f}%)"
        )
        print(f"   Porción: {analisis['porcion_predicha']}g (predicho por ML)")

        print(f"\nAlimentos analizados:")
        for alimento in analisis["alimentos"]:
            print(f"   - {alimento}")

        print(
            f"\nVALORES NUTRICIONALES (ajustados por porción de {analisis['porcion_gramos']}g):"
        )
        totales = analisis["totales"]
        print(f"   Energía:        {totales['energia_kcal']:.1f} kcal")
        print(f"   Proteína:       {totales['proteina_g']:.1f} g")
        print(f"   Grasas:         {totales['grasa_g']:.1f} g")
        print(f"   Carbohidratos:  {totales['carbohidratos_g']:.1f} g")
        print(f"   Fibra:          {totales['fibra_g']:.1f} g")

        print(f"\nDISTRIBUCIÓN DE MACRONUTRIENTES:")
        dist = analisis["distribucion_macronutrientes"]
        print(f"   - Proteína:       {dist['proteina_pct']:.1f}%")
        print(f"   - Grasas:         {dist['grasa_pct']:.1f}%")
        print(f"   - Carbohidratos:  {dist['carbohidratos_pct']:.1f}%")

        print(f"\nPORCENTAJE DE VALOR DIARIO RECOMENDADO:")
        vdr = analisis["porcentajes_vdr"]
        for nutriente, porcentaje in list(vdr.items())[:5]:
            nombre = nutriente.replace("_", " ").title()
            emoji = (
                "🟢" if 20 <= porcentaje <= 40 else "🟡" if porcentaje < 20 else "🔴"
            )
            print(f"   {emoji} {nombre:20}: {porcentaje:.1f}%")

        if no_encontrados:
            print(f"\n  Ingredientes sin info: {', '.join(no_encontrados)}")

        print("\n" + "=" * 80)


def main():
    """Función principal con demostración del sistema"""

    print("\n" + "=" * 80)
    print("INICIANDO DEMOSTRACIÓN COMPLETA DEL SISTEMA")
    print("=" * 80)

    # Crear sistema
    sistema = SistemaNutricionalConML(df_incap)

    # Entrenar modelos de ML
    print("\n" + "=" * 80)
    print("FASE DE ENTRENAMIENTO DE MODELOS")
    print("=" * 80)

    # Entrenar clasificador de momento
    sistema.clasificador_momento.entrenar()

    # Entrenar predictor de porciones
    sistema.predictor_porciones.entrenar()

    print("\n" + "=" * 80)
    print("TODOS LOS MODELOS ENTRENADOS - SISTEMA LISTO")
    print("=" * 80)

    # Casos de prueba
    print("\n" + "=" * 80)
    print("CASOS DE PRUEBA DEL SISTEMA COMPLETO")
    print("=" * 80)

    casos_prueba = [
        "Desayuné huevos revueltos con tortillas y café con leche",
        "Almorcé un plato grande de pollo con arroz blanco y frijoles negros",
        "Cené ensalada verde con pescado a la plancha",
    ]

    resultados = []
    for i, caso in enumerate(casos_prueba, 1):
        print(f"\n\n{'#'*80}")
        print(f"CASO DE PRUEBA #{i}")
        print(f"{'#'*80}")
        resultado = sistema.analizar_descripcion_completa(caso)
        if resultado:
            resultados.append(resultado)

    # Resumen final
    print("\n" + "=" * 80)
    print("DEMOSTRACIÓN COMPLETADA")
    print("=" * 80)
    print(f"\nCasos analizados: {len(resultados)}")
    print("\nEl sistema integra exitosamente:")
    print("   1. NLP (spaCy) para extracción de texto")
    print("   2. ML - Clasificación (Random Forest para momento de comida)")
    print("   3. ML - Regresión (Gradient Boosting para porciones)")
    print("   4. Búsqueda en base de datos nutricional")
    print("   5. Análisis nutricional completo")

    print("\nPara usar el sistema:")
    print("   sistema.analizar_descripcion_completa('tu descripción de comida')")

    return sistema


# ============================================================================
# FUNCIONES AUXILIARES PARA LA API
# ============================================================================


def inicializar_sistema(df_incap):
    """
    Inicializa el sistema sin ejecutar la demostración

    Args:
        df_incap: DataFrame con datos nutricionales o None para usar datos de ejemplo

    Returns:
        SistemaNutricionalConML: Instancia del sistema inicializada
    """
    import warnings

    warnings.filterwarnings("ignore")

    # Si no hay DataFrame, usar None y el sistema creará uno de ejemplo
    sistema = SistemaNutricionalConML(df_incap)
    return sistema


def cargar_modelos_entrenados(sistema, ruta_modelos="./models"):
    """
    Carga modelos previamente entrenados desde archivos .pkl

    Args:
        sistema: Instancia de SistemaNutricionalConML
        ruta_modelos: Ruta de la carpeta donde están los modelos

    Returns:
        bool: True si se cargaron exitosamente, False en caso contrario
    """
    import joblib
    import os

    try:
        ruta_momento = os.path.join(ruta_modelos, "clasificador_momento.pkl")
        ruta_porciones = os.path.join(ruta_modelos, "predictor_porciones.pkl")

        modelos_cargados = 0

        # Cargar clasificador de momento
        if os.path.exists(ruta_momento):
            sistema.clasificador_momento.modelo = joblib.load(ruta_momento)
            sistema.clasificador_momento.vectorizador = joblib.load(
                os.path.join(ruta_modelos, "vectorizer_momento.pkl")
            )
            sistema.clasificador_momento.entrenado = True
            print("Modelo de clasificación de momento cargado")
            modelos_cargados += 1

        # Cargar predictor de porciones
        if os.path.exists(ruta_porciones):
            sistema.predictor_porciones.modelo = joblib.load(ruta_porciones)
            sistema.predictor_porciones.encoder_descriptor = joblib.load(
                os.path.join(ruta_modelos, "encoder_descriptor.pkl")
            )
            sistema.predictor_porciones.encoder_tipo_comida = joblib.load(
                os.path.join(ruta_modelos, "encoder_tipo_comida.pkl")
            )
            sistema.predictor_porciones.entrenado = True
            print("Modelo de predicción de porciones cargado")
            modelos_cargados += 1

        return modelos_cargados == 2

    except Exception as e:
        print(f"Error cargando modelos: {e}")
        return False


def guardar_modelos(sistema, ruta_modelos="./models"):
    """
    Guarda los modelos entrenados en archivos .pkl

    Args:
        sistema: Instancia de SistemaNutricionalConML con modelos entrenados
        ruta_modelos: Ruta donde guardar los modelos

    Returns:
        bool: True si se guardaron exitosamente, False en caso contrario
    """
    import joblib
    import os

    try:
        # Crear carpeta si no existe
        os.makedirs(ruta_modelos, exist_ok=True)

        # Guardar clasificador de momento
        joblib.dump(
            sistema.clasificador_momento.modelo,
            os.path.join(ruta_modelos, "clasificador_momento.pkl"),
        )
        joblib.dump(
            sistema.clasificador_momento.vectorizador,
            os.path.join(ruta_modelos, "vectorizer_momento.pkl"),
        )

        # Guardar predictor de porciones
        joblib.dump(
            sistema.predictor_porciones.modelo,
            os.path.join(ruta_modelos, "predictor_porciones.pkl"),
        )
        joblib.dump(
            sistema.predictor_porciones.encoder_descriptor,
            os.path.join(ruta_modelos, "encoder_descriptor.pkl"),
        )
        joblib.dump(
            sistema.predictor_porciones.encoder_tipo_comida,
            os.path.join(ruta_modelos, "encoder_tipo_comida.pkl"),
        )

        print("Modelos guardados exitosamente en:", ruta_modelos)
        return True

    except Exception as e:
        print(f"Error guardando modelos: {e}")
        return False


# ============================================================================
# EJECUCIÓN DIRECTA (Solo para pruebas locales)
# ============================================================================

if __name__ == "__main__":
    # Solo ejecutar la demostración si se ejecuta directamente el script
    # Esto no se ejecutará cuando se importe desde app.py
    sistema = main()
