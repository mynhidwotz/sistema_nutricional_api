# 🤖 Demo Interactiva de Modelos de Machine Learning

Aplicación independiente para probar, visualizar y analizar los modelos de ML del Sistema de Análisis Nutricional **sin necesidad de levantar la API**.

📁 **Ubicación**: `demo_ml/` (carpeta independiente del proyecto)

---

## 📋 Características

### 🎯 Modelos Incluidos

1. **Clasificador de Momento de Comida**

   - Algoritmo: Random Forest Classifier
   - Predice: desayuno, almuerzo o cena
   - Dataset: 370+ ejemplos

2. **Predictor de Porciones**
   - Algoritmo: Gradient Boosting Regressor
   - Predice: peso en gramos
   - Dataset: 305+ ejemplos

### 📊 Funcionalidades

- ✅ Entrenamiento de modelos con datasets actualizados
- ✅ Métricas de evaluación detalladas
- ✅ Visualizaciones gráficas (matrices, importancia, predicciones)
- ✅ Pruebas con casos personalizados
- ✅ Reporte HTML completo
- ✅ Detección de sobreajuste
- ✅ Validación cruzada

---

## 🚀 Uso

### Opción 1: Script de inicio (recomendado)

**Windows:**

```bash
cd demo_ml
ejecutar_demo.bat
```

**Linux/Mac:**

```bash
cd demo_ml
chmod +x ejecutar_demo.sh
./ejecutar_demo.sh
```

### Opción 2: Ejecutar directamente

```bash
cd demo_ml
python demo_modelos.py
```

### Menú Principal

```
📊 MODELOS:
  1. Clasificador de Momento de Comida (Random Forest)
  2. Predictor de Porciones (Gradient Boosting)
  3. Ambos modelos (análisis completo) ⭐ RECOMENDADO

📈 VISUALIZACIONES:
  4. Solo gráficas (requiere modelos entrenados)

🔬 PRUEBAS:
  5. Probar casos personalizados

📄 REPORTES:
  6. Generar reporte HTML completo

  0. Salir
```

---

## 📊 Métricas Mostradas

### Modelo 1: Clasificador de Momento

- **Accuracy** (Precisión general)
- **Precision, Recall, F1-Score** por clase
- **Validación Cruzada** (5-fold)
- **Matriz de Confusión** (visual)
- **Importancia de Palabras** (top 20)
- **Detección de Sobreajuste**

### Modelo 2: Predictor de Porciones

- **R² Score** (Coeficiente de determinación)
- **RMSE** (Error cuadrático medio)
- **MAE** (Error absoluto medio)
- **Distribución de Errores** por rangos
- **Importancia de Features**
- **Gráficas**: Predicciones vs Reales, Histograma de Errores
- **Top 10**: Mejores y peores predicciones

---

## 📁 Estructura de la Carpeta

```
demo_ml/
├── demo_modelos.py                            # Aplicación principal
├── ejecutar_demo.bat                          # Script de inicio (Windows)
├── ejecutar_demo.sh                           # Script de inicio (Linux/Mac)
├── README.md                                  # Esta documentación
├── resultados_matriz_confusion_momento.png    # Matriz de confusión (generado)
├── resultados_importancia_palabras.png        # Palabras importantes (generado)
├── resultados_predicciones_porciones.png      # Análisis predicciones (generado)
└── reporte_modelos.html                       # Reporte completo (generado)
```

**Nota**: Los archivos de resultados se generan automáticamente al ejecutar la demo.

---

## 🎯 Ejemplos de Salida

### Clasificador de Momento

```
📊 PRECISIÓN (Accuracy):
  Entrenamiento: 88.81%
  Prueba: 55.91%
  Diferencia: 32.89% - ❌ Sobreajuste detectado

🔄 VALIDACIÓN CRUZADA (5-fold):
  Media: 66.44%
  Desviación: ±3.98%
```

### Predictor de Porciones

```
📊 R² SCORE:
  Entrenamiento: 0.9372 (93.72%)
  Prueba: 0.0539 (5.39%)
  Calidad del modelo: Necesita mejora

📏 RMSE (Error Cuadrático Medio):
  Entrenamiento: ±25.1g
  Prueba: ±84.1g

🎯 DISTRIBUCIÓN DE ERRORES:
  Error < 20g: 17 casos (27.9%)
  Error 20-50g: 20 casos (32.8%)
  Error > 50g: 24 casos (39.3%)
```

---

## 🔍 Interpretación de Resultados

### R² Score (Coeficiente de Determinación)

- **> 0.9**: Excelente
- **0.8 - 0.9**: Muy bueno
- **0.7 - 0.8**: Bueno
- **0.5 - 0.7**: Aceptable
- **< 0.5**: Necesita mejora

### Detección de Sobreajuste

- **Diferencia < 5%**: ✓ Excelente (sin sobreajuste)
- **Diferencia 5-10%**: ⚠ Aceptable (sobreajuste leve)
- **Diferencia > 10%**: ❌ Sobreajuste detectado

---

## 🧪 Pruebas Personalizadas

La opción 5 del menú permite probar el clasificador con tus propias descripciones:

```
Ingresa descripciones de comidas:
1. Huevos con tortillas y café
2. Pizza con refresco
3. Ensalada verde ligera

→ Predicción: DESAYUNO
  Confianza: 78.5%
  Probabilidades:
    desayuno   78.5% ████████████████████████
    almuerzo   12.3% ████
    cena        9.2% ███
```

---

## 📈 Visualizaciones

### 1. Matriz de Confusión

Muestra qué tan bien clasifica el modelo cada momento:

![Matriz de Confusión](docs/matriz_ejemplo.png)

### 2. Importancia de Palabras

Top 20 palabras más relevantes para la clasificación:

- `con` (6.81%)
- `arroz` (5.66%)
- `ensalada` (5.28%)
- `café` (3.60%)

### 3. Predicciones vs Reales

Gráfica scatter que muestra la correlación entre valores reales y predichos.

### 4. Distribución de Errores

Histograma que visualiza cómo se distribuyen los errores de predicción.

---

## ⚙️ Requisitos

```python
pandas
numpy
matplotlib
seaborn
sklearn
```

Todos incluidos en `requirements.txt` del proyecto principal.

---

## 🎓 Datasets Utilizados

### momentos_comida.csv (370+ ejemplos)

- **Columnas**: `descripcion`, `momento`
- **Balanceado**: desayuno, almuerzo, cena
- **Incluye**: Comidas típicas guatemaltecas y latinoamericanas

### porciones.csv (305 ejemplos)

- **Columnas**: `descripcion`, `cantidad_palabras`, `tiene_cantidad`, `descriptor_tamano`, `tipo_comida`, `gramos_reales`
- **Rango**: 15g - 800g
- **Media**: 187.2g

---

## 📝 Notas

### Estado Actual de los Modelos

**Clasificador de Momento:**

- ✅ Funcional
- ⚠️ Presenta sobreajuste (88% train vs 56% test)
- 💡 **Recomendación**: Agregar más ejemplos variados, reducir `max_depth`

**Predictor de Porciones:**

- ✅ Funcional
- ⚠️ R² bajo en prueba (5.39%)
- ⚠️ Error promedio alto (±84g)
- 💡 **Recomendación**: Regularización, más datos, feature engineering

### Mejoras Sugeridas

1. **Aumentar dataset** de momentos a 500+ ejemplos
2. **Regularizar** modelo de porciones (reducir `learning_rate`, `max_depth`)
3. **Feature engineering**: Agregar más características al predictor
4. **Limpieza de datos**: Revisar outliers y casos especiales
5. **Validación**: Implementar k-fold más robusto

---

## 🤝 Contribuir

Para mejorar los modelos:

1. Agregar más ejemplos a los CSVs en `data/datasets/`
2. Ejecutar `demo_modelos.py` opción 3
3. Analizar métricas y gráficas
4. Iterar hasta lograr métricas satisfactorias

---

## 📧 Soporte

Esta demo es independiente del sistema principal y la API. Puedes ejecutarla sin levantar servicios adicionales.

---

## 🎉 Características Extra

- ✅ Códigos de color en consola
- ✅ Barras de progreso visuales
- ✅ Emojis informativos
- ✅ Reporte HTML con CSS styling
- ✅ Gráficas de alta resolución (150 DPI)
- ✅ Manejo de errores robusto
- ✅ Limpieza automática de datos NaN

---

**Última actualización**: Noviembre 2025

**Versión**: 1.0

**Autor**: Sistema de Análisis Nutricional
