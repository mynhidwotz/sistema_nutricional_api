# -*- coding: utf-8 -*-
"""
Demo Interactiva de Modelos de Machine Learning
Sistema de Análisis Nutricional

Aplicación independiente para probar y visualizar modelos ML
sin necesidad de levantar la API
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_squared_error,
    r2_score,
    accuracy_score,
)
from sklearn.preprocessing import LabelEncoder
import os
import sys
from datetime import datetime

# Configuración de matplotlib para español
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["figure.dpi"] = 100
sns.set_style("whitegrid")
sns.set_palette("husl")


class DemoModeloMomentoComida:
    """Demo del clasificador de momento de comida (Random Forest)"""

    def __init__(self):
        self.vectorizador = TfidfVectorizer(
            max_features=200, ngram_range=(1, 2), min_df=1
        )
        self.modelo = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42, class_weight="balanced"
        )
        self.entrenado = False
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred = None

    def cargar_dataset(self):
        """Carga dataset de momentos de comida"""
        ruta = "../data/datasets/momentos_comida.csv"

        if not os.path.exists(ruta):
            raise FileNotFoundError(
                f"Dataset no encontrado: {ruta}"
            )  # Cargar con parámetros que manejen comas en las descripciones
        df = pd.read_csv(
            ruta, encoding="utf-8", sep=",", quotechar='"', on_bad_lines="skip"
        )
        print(f"✓ Dataset cargado: {len(df)} ejemplos")
        return df

    def entrenar(self):
        """Entrena el modelo y guarda datos para análisis"""
        print("\n" + "=" * 80)
        print("MODELO 1: CLASIFICADOR DE MOMENTO DE COMIDA")
        print("Algoritmo: Random Forest Classifier")
        print("=" * 80)

        # Cargar datos
        df = self.cargar_dataset()

        print(f"\nDataset:")
        print(f"  Total ejemplos: {len(df)}")
        print(f"  Distribución:")
        distribucion = df["momento"].value_counts()
        for momento, cantidad in distribucion.items():
            porcentaje = (cantidad / len(df)) * 100
            print(f"    {momento}: {cantidad} ({porcentaje:.1f}%)")

        # Limpiar datos (eliminar NaN y vacíos)
        df = df.dropna(subset=["descripcion", "momento"])
        df = df[df["descripcion"].str.strip() != ""]
        df = df[df["momento"].str.strip() != ""]

        print(f"  Después de limpiar: {len(df)} ejemplos válidos")

        # Preparar datos
        X = df["descripcion"]
        y = df["momento"]

        # Vectorizar
        print(f"\nVectorizando con TF-IDF...")
        X_vectorizado = self.vectorizador.fit_transform(X)
        print(f"  Features extraídos: {X_vectorizado.shape[1]}")

        # Dividir datos
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_vectorizado, y, test_size=0.25, random_state=42, stratify=y
        )

        print(f"\nDivisión de datos:")
        print(
            f"  Entrenamiento: {self.X_train.shape[0]} ({self.X_train.shape[0]/len(df)*100:.1f}%)"
        )
        print(
            f"  Prueba: {self.X_test.shape[0]} ({self.X_test.shape[0]/len(df)*100:.1f}%)"
        )

        # Entrenar
        print(f"\nEntrenando Random Forest...")
        print(f"  Parámetros:")
        print(f"    - n_estimators: 100")
        print(f"    - max_depth: 10")
        print(f"    - class_weight: balanced")

        self.modelo.fit(self.X_train, self.y_train)

        # Predicciones
        self.y_pred = self.modelo.predict(self.X_test)

        self.entrenado = True
        print(f"✓ Modelo entrenado exitosamente")

    def mostrar_metricas(self):
        """Muestra métricas de evaluación"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        print("\n" + "=" * 80)
        print("MÉTRICAS DE EVALUACIÓN")
        print("=" * 80)

        # Precisión
        precision_train = self.modelo.score(self.X_train, self.y_train)
        precision_test = self.modelo.score(self.X_test, self.y_test)

        print(f"\n📊 PRECISIÓN (Accuracy):")
        print(f"  Entrenamiento: {precision_train*100:.2f}%")
        print(f"  Prueba: {precision_test*100:.2f}%")

        # Diferencia (overfitting check)
        diferencia = (precision_train - precision_test) * 100
        if diferencia < 5:
            estado = "✓ Excelente (sin sobreajuste)"
        elif diferencia < 10:
            estado = "⚠ Aceptable (sobreajuste leve)"
        else:
            estado = "❌ Sobreajuste detectado"
        print(f"  Diferencia: {diferencia:.2f}% - {estado}")

        # Validación cruzada
        print(f"\n🔄 VALIDACIÓN CRUZADA (5-fold):")
        scores_cv = cross_val_score(
            self.modelo, self.X_train, self.y_train, cv=5, scoring="accuracy"
        )
        print(f"  Media: {scores_cv.mean()*100:.2f}%")
        print(f"  Desviación: ±{scores_cv.std()*100:.2f}%")
        print(f"  Min-Max: {scores_cv.min()*100:.2f}% - {scores_cv.max()*100:.2f}%")

        # Reporte por clase
        print(f"\n📋 REPORTE DETALLADO POR CLASE:")
        print(classification_report(self.y_test, self.y_pred, zero_division=0))

    def graficar_matriz_confusion(self):
        """Genera matriz de confusión visual"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        # Calcular matriz
        clases = sorted(self.y_test.unique())
        cm = confusion_matrix(self.y_test, self.y_pred, labels=clases)

        # Crear figura
        plt.figure(figsize=(10, 8))

        # Heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=clases,
            yticklabels=clases,
            cbar_kws={"label": "Cantidad de predicciones"},
        )

        plt.title(
            "Matriz de Confusión - Clasificador de Momento de Comida\n"
            f"Accuracy: {accuracy_score(self.y_test, self.y_pred)*100:.2f}%",
            fontsize=14,
            fontweight="bold",
        )
        plt.ylabel("Clase Real", fontsize=12)
        plt.xlabel("Clase Predicha", fontsize=12)
        plt.tight_layout()

        # Guardar
        ruta = "./resultados_matriz_confusion_momento.png"
        plt.savefig(ruta, dpi=150, bbox_inches="tight")
        print(f"\n✓ Matriz de confusión guardada: {ruta}")

        plt.show()

    def graficar_importancia_features(self):
        """Muestra las palabras más importantes"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        # Obtener importancias
        feature_names = self.vectorizador.get_feature_names_out()
        importances = self.modelo.feature_importances_

        # Top 20
        indices = importances.argsort()[-20:][::-1]
        top_features = [feature_names[i] for i in indices]
        top_importances = [importances[i] for i in indices]

        # Graficar
        plt.figure(figsize=(12, 8))

        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        bars = plt.barh(range(len(top_features)), top_importances, color=colors)

        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel("Importancia", fontsize=12)
        plt.title(
            "Top 20 Palabras Más Importantes\n" "Para Clasificar Momento de Comida",
            fontsize=14,
            fontweight="bold",
        )
        plt.gca().invert_yaxis()
        plt.tight_layout()

        # Guardar
        ruta = "./resultados_importancia_palabras.png"
        plt.savefig(ruta, dpi=150, bbox_inches="tight")
        print(f"✓ Gráfica de importancia guardada: {ruta}")

        plt.show()

    def probar_casos(self, casos):
        """Prueba el modelo con casos personalizados"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        print("\n" + "=" * 80)
        print("PRUEBAS CON CASOS PERSONALIZADOS")
        print("=" * 80)

        for i, caso in enumerate(casos, 1):
            X_caso = self.vectorizador.transform([caso])
            prediccion = self.modelo.predict(X_caso)[0]
            probabilidades = self.modelo.predict_proba(X_caso)[0]

            print(f"\n{i}. '{caso}'")
            print(f"   → Predicción: {prediccion.upper()}")
            print(f"   → Confianza: {max(probabilidades)*100:.1f}%")
            print(f"   → Probabilidades:")
            for clase, prob in zip(self.modelo.classes_, probabilidades):
                barra = "█" * int(prob * 30)
                print(f"      {clase:10} {prob*100:5.1f}% {barra}")


class DemoModeloPorciones:
    """Demo del predictor de porciones (Gradient Boosting)"""

    def __init__(self):
        self.modelo = GradientBoostingRegressor(
            n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
        )
        self.encoder_descriptor = LabelEncoder()
        self.encoder_tipo_comida = LabelEncoder()
        self.entrenado = False
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.y_pred = None
        self.df = None

    def cargar_dataset(self):
        """Carga dataset de porciones"""
        ruta = "../data/datasets/porciones.csv"

        if not os.path.exists(ruta):
            raise FileNotFoundError(
                f"Dataset no encontrado: {ruta}"
            )  # Cargar con parámetros que manejen comas en las descripciones
        df = pd.read_csv(
            ruta, encoding="utf-8", sep=",", quotechar='"', on_bad_lines="skip"
        )
        print(f"✓ Dataset cargado: {len(df)} ejemplos")
        return df

    def entrenar(self):
        """Entrena el modelo de regresión"""
        print("\n" + "=" * 80)
        print("MODELO 2: PREDICTOR DE PORCIONES")
        print("Algoritmo: Gradient Boosting Regressor")
        print("=" * 80)

        # Cargar datos
        self.df = self.cargar_dataset()

        print(f"\nDataset:")
        print(f"  Total ejemplos: {len(self.df)}")
        print(
            f"  Rango porciones: {self.df['gramos_reales'].min():.0f}g - {self.df['gramos_reales'].max():.0f}g"
        )
        print(f"  Media: {self.df['gramos_reales'].mean():.1f}g")
        print(f"  Mediana: {self.df['gramos_reales'].median():.1f}g")
        print(f"  Desv. estándar: {self.df['gramos_reales'].std():.1f}g")

        # Limpiar datos (eliminar NaN)
        self.df = self.df.dropna()
        print(f"  Después de limpiar: {len(self.df)} ejemplos válidos")

        # Codificar variables
        print(f"\nCodificando variables categóricas...")
        self.encoder_descriptor.fit(self.df["descriptor_tamano"])
        self.encoder_tipo_comida.fit(self.df["tipo_comida"])

        # Crear features
        X = pd.DataFrame(
            {
                "cantidad_palabras": self.df["cantidad_palabras"],
                "tiene_cantidad": self.df["tiene_cantidad"],
                "descriptor_encoded": self.encoder_descriptor.transform(
                    self.df["descriptor_tamano"]
                ),
                "tipo_comida_encoded": self.encoder_tipo_comida.transform(
                    self.df["tipo_comida"]
                ),
            }
        )
        y = self.df["gramos_reales"]

        print(f"  Features: {list(X.columns)}")

        # Dividir datos
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        print(f"\nDivisión de datos:")
        print(
            f"  Entrenamiento: {len(self.X_train)} ({len(self.X_train)/len(self.df)*100:.1f}%)"
        )
        print(
            f"  Prueba: {len(self.X_test)} ({len(self.X_test)/len(self.df)*100:.1f}%)"
        )

        # Entrenar
        print(f"\nEntrenando Gradient Boosting Regressor...")
        print(f"  Parámetros:")
        print(f"    - n_estimators: 100")
        print(f"    - max_depth: 5")
        print(f"    - learning_rate: 0.1")

        self.modelo.fit(self.X_train, self.y_train)

        # Predicciones
        self.y_pred = self.modelo.predict(self.X_test)

        self.entrenado = True
        print(f"✓ Modelo entrenado exitosamente")

    def mostrar_metricas(self):
        """Muestra métricas de regresión"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        print("\n" + "=" * 80)
        print("MÉTRICAS DE EVALUACIÓN")
        print("=" * 80)

        # Predicciones de entrenamiento
        y_pred_train = self.modelo.predict(self.X_train)

        # R² Score
        r2_train = r2_score(self.y_train, y_pred_train)
        r2_test = r2_score(self.y_test, self.y_pred)

        print(f"\n📊 R² SCORE (Coeficiente de Determinación):")
        print(f"  Entrenamiento: {r2_train:.4f} ({r2_train*100:.2f}%)")
        print(f"  Prueba: {r2_test:.4f} ({r2_test*100:.2f}%)")

        # Interpretación
        if r2_test > 0.9:
            interpretacion = "Excelente"
        elif r2_test > 0.8:
            interpretacion = "Muy bueno"
        elif r2_test > 0.7:
            interpretacion = "Bueno"
        elif r2_test > 0.5:
            interpretacion = "Aceptable"
        else:
            interpretacion = "Necesita mejora"
        print(f"  Calidad del modelo: {interpretacion}")

        # RMSE
        rmse_train = np.sqrt(mean_squared_error(self.y_train, y_pred_train))
        rmse_test = np.sqrt(mean_squared_error(self.y_test, self.y_pred))

        print(f"\n📏 RMSE (Error Cuadrático Medio):")
        print(f"  Entrenamiento: ±{rmse_train:.1f}g")
        print(f"  Prueba: ±{rmse_test:.1f}g")

        # MAE
        mae_train = np.mean(np.abs(self.y_train - y_pred_train))
        mae_test = np.mean(np.abs(self.y_test - self.y_pred))

        print(f"\n📐 MAE (Error Absoluto Medio):")
        print(f"  Entrenamiento: ±{mae_train:.1f}g")
        print(f"  Prueba: ±{mae_test:.1f}g")

        # Errores por rango
        print(f"\n🎯 DISTRIBUCIÓN DE ERRORES:")
        errores = np.abs(self.y_test.values - self.y_pred)
        print(
            f"  Error < 20g: {(errores < 20).sum()} casos ({(errores < 20).sum()/len(errores)*100:.1f}%)"
        )
        print(
            f"  Error 20-50g: {((errores >= 20) & (errores < 50)).sum()} casos ({((errores >= 20) & (errores < 50)).sum()/len(errores)*100:.1f}%)"
        )
        print(
            f"  Error > 50g: {(errores >= 50).sum()} casos ({(errores >= 50).sum()/len(errores)*100:.1f}%)"
        )

        # Importancia de features
        print(f"\n🔝 IMPORTANCIA DE FEATURES:")
        for feature, importance in zip(
            self.X_train.columns, self.modelo.feature_importances_
        ):
            barra = "█" * int(importance * 50)
            print(f"  {feature:25} {importance:.4f} {barra}")

    def graficar_predicciones(self):
        """Gráfica de predicciones vs valores reales"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))

        # Gráfica 1: Scatter plot
        ax1 = axes[0]
        ax1.scatter(
            self.y_test, self.y_pred, alpha=0.6, s=50, edgecolors="k", linewidth=0.5
        )

        # Línea ideal
        min_val = min(self.y_test.min(), self.y_pred.min())
        max_val = max(self.y_test.max(), self.y_pred.max())
        ax1.plot(
            [min_val, max_val],
            [min_val, max_val],
            "r--",
            linewidth=2,
            label="Predicción perfecta",
        )

        ax1.set_xlabel("Gramos Reales", fontsize=12)
        ax1.set_ylabel("Gramos Predichos", fontsize=12)
        ax1.set_title(
            f"Predicciones vs Valores Reales\nR² = {r2_score(self.y_test, self.y_pred):.4f}",
            fontsize=13,
            fontweight="bold",
        )
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Gráfica 2: Distribución de errores
        ax2 = axes[1]
        errores = self.y_test.values - self.y_pred

        ax2.hist(errores, bins=30, edgecolor="black", alpha=0.7, color="skyblue")
        ax2.axvline(x=0, color="red", linestyle="--", linewidth=2, label="Error = 0")
        ax2.axvline(
            x=np.mean(errores),
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Media = {np.mean(errores):.1f}g",
        )

        ax2.set_xlabel("Error (Real - Predicho) en gramos", fontsize=12)
        ax2.set_ylabel("Frecuencia", fontsize=12)
        ax2.set_title(
            f"Distribución de Errores\nRMSE = ±{np.sqrt(mean_squared_error(self.y_test, self.y_pred)):.1f}g",
            fontsize=13,
            fontweight="bold",
        )
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        # Guardar
        ruta = "./resultados_predicciones_porciones.png"
        plt.savefig(ruta, dpi=150, bbox_inches="tight")
        print(f"\n✓ Gráfica de predicciones guardada: {ruta}")

        plt.show()

    def mostrar_ejemplos(self, n=10):
        """Muestra ejemplos de predicciones"""
        if not self.entrenado:
            print("❌ Modelo no entrenado")
            return

        print("\n" + "=" * 80)
        print(f"EJEMPLOS DE PREDICCIONES (top {n})")
        print("=" * 80)

        # Ordenar por error absoluto
        errores = np.abs(self.y_test.values - self.y_pred)
        indices_ordenados = errores.argsort()

        print("\n🎯 MEJORES PREDICCIONES (menor error):")
        print("-" * 80)
        for i, idx in enumerate(indices_ordenados[:n], 1):
            real = self.y_test.iloc[idx]
            pred = self.y_pred[idx]
            error = abs(real - pred)

            # Obtener descripción del dataset original
            idx_original = self.y_test.index[idx]
            descripcion = self.df.iloc[idx_original]["descripcion"][:60]

            print(f"{i:2}. {descripcion:60}")
            print(
                f"    Real: {real:3.0f}g | Predicho: {pred:3.0f}g | Error: {error:3.0f}g"
            )

        print("\n⚠️  PEORES PREDICCIONES (mayor error):")
        print("-" * 80)
        for i, idx in enumerate(indices_ordenados[-n:][::-1], 1):
            real = self.y_test.iloc[idx]
            pred = self.y_pred[idx]
            error = abs(real - pred)

            idx_original = self.y_test.index[idx]
            descripcion = self.df.iloc[idx_original]["descripcion"][:60]

            print(f"{i:2}. {descripcion:60}")
            print(
                f"    Real: {real:3.0f}g | Predicho: {pred:3.0f}g | Error: {error:3.0f}g"
            )


def generar_reporte_completo():
    """Genera reporte completo HTML con todos los resultados"""
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Reporte ML - Sistema Nutricional</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
            .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
            h2 {{ color: #34495e; margin-top: 30px; }}
            .metric {{ background: #ecf0f1; padding: 15px; margin: 10px 0; border-radius: 5px; }}
            .metric strong {{ color: #2c3e50; }}
            .success {{ color: #27ae60; }}
            .warning {{ color: #f39c12; }}
            .danger {{ color: #e74c3c; }}
            img {{ max-width: 100%; height: auto; margin: 20px 0; border: 1px solid #ddd; }}
            .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #7f8c8d; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Reporte de Modelos de Machine Learning</h1>
            <p><strong>Sistema de Análisis Nutricional</strong></p>
            <p>Fecha de generación: {fecha}</p>
            
            <h2>🤖 Modelo 1: Clasificador de Momento de Comida</h2>
            <div class="metric">
                <strong>Algoritmo:</strong> Random Forest Classifier<br>
                <strong>Dataset:</strong> momentos_comida.csv<br>
                <strong>Total ejemplos:</strong> Verificar en consola
            </div>
            
            <h3>Matriz de Confusión</h3>
            <img src="resultados_matriz_confusion_momento.png" alt="Matriz de Confusión">
            
            <h3>Importancia de Palabras</h3>
            <img src="resultados_importancia_palabras.png" alt="Importancia de Features">
            
            <h2>🤖 Modelo 2: Predictor de Porciones</h2>
            <div class="metric">
                <strong>Algoritmo:</strong> Gradient Boosting Regressor<br>
                <strong>Dataset:</strong> porciones.csv<br>
                <strong>Total ejemplos:</strong> Verificar en consola
            </div>
            
            <h3>Análisis de Predicciones</h3>
            <img src="resultados_predicciones_porciones.png" alt="Predicciones vs Reales">
            
            <div class="footer">
                <p>Reporte generado automáticamente por demo_modelos.py</p>
                <p>Sistema de Análisis Nutricional - {fecha}</p>
            </div>
        </div>
    </body>
    </html>
    """

    with open("reporte_modelos.html", "w", encoding="utf-8") as f:
        f.write(html)

    print("\n✓ Reporte HTML generado: reporte_modelos.html")


def menu_principal():
    """Menú interactivo principal"""
    print("\n" + "=" * 80)
    print("🤖 DEMO DE MODELOS DE MACHINE LEARNING")
    print("Sistema de Análisis Nutricional")
    print("=" * 80)
    print("\nSelecciona una opción:")
    print("\n📊 MODELOS:")
    print("  1. Clasificador de Momento de Comida (Random Forest)")
    print("  2. Predictor de Porciones (Gradient Boosting)")
    print("  3. Ambos modelos (análisis completo)")
    print("\n📈 VISUALIZACIONES:")
    print("  4. Solo gráficas (requiere modelos entrenados)")
    print("\n🔬 PRUEBAS:")
    print("  5. Probar casos personalizados")
    print("\n📄 REPORTES:")
    print("  6. Generar reporte HTML completo")
    print("\n  0. Salir")
    print("\n" + "=" * 80)

    return input("\nOpción: ").strip()


def main():
    """Función principal"""

    while True:
        opcion = menu_principal()

        if opcion == "0":
            print("\n👋 ¡Hasta luego!")
            break

        elif opcion == "1":
            # Demo Modelo 1
            demo1 = DemoModeloMomentoComida()
            demo1.entrenar()
            demo1.mostrar_metricas()

            if input("\n¿Generar gráficas? (s/n): ").lower() == "s":
                demo1.graficar_matriz_confusion()
                demo1.graficar_importancia_features()

            if input("\n¿Probar casos personalizados? (s/n): ").lower() == "s":
                casos = [
                    "Desayuné huevos con pan y café",
                    "Almorcé pollo con arroz y ensalada",
                    "Cené una sopa ligera de verduras",
                    "Comí tacos de carne asada",
                    "Pizza con refresco",
                ]
                demo1.probar_casos(casos)

            input("\nPresiona Enter para continuar...")

        elif opcion == "2":
            # Demo Modelo 2
            demo2 = DemoModeloPorciones()
            demo2.entrenar()
            demo2.mostrar_metricas()
            demo2.mostrar_ejemplos(n=10)

            if input("\n¿Generar gráficas? (s/n): ").lower() == "s":
                demo2.graficar_predicciones()

            input("\nPresiona Enter para continuar...")

        elif opcion == "3":
            # Análisis completo
            print("\n🚀 Ejecutando análisis completo de ambos modelos...\n")

            # Modelo 1
            demo1 = DemoModeloMomentoComida()
            demo1.entrenar()
            demo1.mostrar_metricas()
            demo1.graficar_matriz_confusion()
            demo1.graficar_importancia_features()

            # Modelo 2
            demo2 = DemoModeloPorciones()
            demo2.entrenar()
            demo2.mostrar_metricas()
            demo2.mostrar_ejemplos(n=10)
            demo2.graficar_predicciones()

            # Generar reporte
            generar_reporte_completo()

            print("\n✓ Análisis completo finalizado")
            input("\nPresiona Enter para continuar...")

        elif opcion == "4":
            print("\n📈 Generando solo visualizaciones...")
            print("⚠️  Asegúrate de haber entrenado los modelos primero\n")

            demo1 = DemoModeloMomentoComida()
            demo2 = DemoModeloPorciones()

            try:
                demo1.entrenar()
                demo1.graficar_matriz_confusion()
                demo1.graficar_importancia_features()

                demo2.entrenar()
                demo2.graficar_predicciones()

                print("\n✓ Gráficas generadas")
            except Exception as e:
                print(f"\n❌ Error: {e}")

            input("\nPresiona Enter para continuar...")

        elif opcion == "5":
            # Pruebas personalizadas
            demo1 = DemoModeloMomentoComida()
            demo1.entrenar()

            print("\n" + "=" * 80)
            print("PRUEBAS PERSONALIZADAS")
            print("=" * 80)
            print("\nIngresa descripciones de comidas (Enter vacío para terminar):")

            casos = []
            i = 1
            while True:
                caso = input(f"{i}. ").strip()
                if not caso:
                    break
                casos.append(caso)
                i += 1

            if casos:
                demo1.probar_casos(casos)

            input("\nPresiona Enter para continuar...")

        elif opcion == "6":
            # Generar reporte
            print("\n📄 Generando reporte completo...")

            demo1 = DemoModeloMomentoComida()
            demo1.entrenar()
            demo1.graficar_matriz_confusion()
            demo1.graficar_importancia_features()

            demo2 = DemoModeloPorciones()
            demo2.entrenar()
            demo2.graficar_predicciones()

            generar_reporte_completo()

            print("\n✓ Reporte HTML generado exitosamente")
            print("  Abre 'reporte_modelos.html' en tu navegador")

            input("\nPresiona Enter para continuar...")

        else:
            print("\n❌ Opción inválida")
            input("\nPresiona Enter para continuar...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Programa interrumpido por el usuario")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()
