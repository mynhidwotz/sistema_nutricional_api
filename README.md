# 🍎 Sistema de Análisis Nutricional con Machine Learning

Sistema inteligente de análisis nutricional que utiliza Machine Learning y NLP para clasificar momentos de comida, predecir porciones y analizar información nutricional de alimentos basándose en la tabla INCAP TCA 2009.

---

## 📋 Características Principales

### 🤖 Machine Learning

- **Clasificador de Momento de Comida**: Random Forest que identifica si una descripción corresponde a desayuno, almuerzo o cena
- **Predictor de Porciones**: Gradient Boosting que estima el peso en gramos de las porciones descritas

### 🧠 Procesamiento de Lenguaje Natural (NLP)

- Extracción inteligente de ingredientes usando spaCy
- Análisis de texto en español
- Normalización y limpieza de descripciones

### 🔍 Búsqueda Nutricional Inteligente

- Búsqueda optimizada con índices (10-20x más rápida)
- Manejo automático de plurales y sinónimos
- Normalización de acentos
- Sistema de scoring para seleccionar mejores coincidencias

### 📊 Análisis Nutricional

- Información nutricional completa (calorías, proteínas, grasas, carbohidratos, vitaminas)
- Ajuste automático por porción
- Cálculo de % VDR (Valor Diario Recomendado)
- Distribución de macronutrientes

---

## 📁 Estructura del Proyecto

```
sistema_nutricional_api/
├── app.py                          # API REST con FastAPI
├── sistema_nutricional.py          # Sistema principal con modelos ML
├── buscador_nutricional.py         # Buscador inteligente (mejorado)
├── entrenar_modelos.py             # Script de entrenamiento
├── datasets_respaldo.py            # Datasets de respaldo
├── requirements.txt                # Dependencias
│
├── data/
│   ├── INCAPTCA2009.csv           # Tabla nutricional (1448 alimentos)
│   └── datasets/
│       ├── momentos_comida.csv    # 370+ ejemplos de momentos
│       ├── porciones.csv          # 305 ejemplos de porciones
│       └── README.md
│
├── models/                         # Modelos ML entrenados (.pkl)
│   ├── clasificador_momento.pkl
│   ├── vectorizer_momento.pkl
│   ├── predictor_porciones.pkl
│   └── ...
│
├── demo_ml/                        # 🆕 Demo interactiva de modelos
│   ├── demo_modelos.py            # Aplicación de prueba
│   ├── ejecutar_demo.bat          # Script Windows
│   ├── ejecutar_demo.sh           # Script Linux/Mac
│   └── README.md                  # Documentación detallada
│
└── tests/                          # Tests unitarios
```

---

## 🚀 Inicio Rápido

### 1. Instalar Dependencias

```bash
# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Instalar dependencias
pip install -r requirements.txt

# Instalar modelo de spaCy
python -m spacy download es_core_news_sm
```

### 2. Entrenar Modelos

```bash
python entrenar_modelos.py
```

### 3. Ejecutar API

```bash
uvicorn app:app --reload
```

La API estará disponible en: `http://localhost:8000`

Documentación interactiva: `http://localhost:8000/docs`

---

## 🧪 Probar Modelos (sin API)

Para probar y visualizar los modelos sin levantar la API:

```bash
cd demo_ml
python demo_modelos.py
```

O usar los scripts de inicio:

- Windows: `ejecutar_demo.bat`
- Linux/Mac: `./ejecutar_demo.sh`

**Características de la demo:**

- ✅ Métricas detalladas de ambos modelos
- ✅ Visualizaciones gráficas (matrices, importancia, predicciones)
- ✅ Pruebas con casos personalizados
- ✅ Reporte HTML completo
- ✅ Detección de sobreajuste

[Ver documentación completa de la demo](demo_ml/README.md)

---

## 📡 Endpoints de la API

### POST `/analyze`

Analiza una descripción de comida completa

```json
{
  "texto": "Desayuné huevos revueltos con tortillas y café"
}
```

**Respuesta:**

- Momento clasificado (desayuno/almuerzo/cena)
- Porción estimada en gramos
- Ingredientes extraídos
- Información nutricional completa
- % VDR por nutriente

### POST `/train`

Reentrena ambos modelos con los datasets actualizados

### POST `/add-training-data`

Agrega nuevos datos de entrenamiento

### GET `/health`

Verifica el estado del sistema

---

## 🗂️ Datasets

### Momentos de Comida (370+ ejemplos)

- **Columnas**: `descripcion`, `momento`
- **Distribución**: desayuno (23%), almuerzo (33%), cena (44%)
- **Incluye**: Comidas típicas guatemaltecas y latinoamericanas

### Porciones (305 ejemplos)

- **Columnas**: `descripcion`, `cantidad_palabras`, `tiene_cantidad`, `descriptor_tamano`, `tipo_comida`, `gramos_reales`
- **Rango**: 15g - 800g
- **Media**: 187.2g

### Tabla Nutricional INCAP TCA 2009

- **Alimentos**: 1,448 registros
- **Grupos**: 22 categorías
- **Nutrientes**: 11 columnas (energía, proteínas, grasas, carbohidratos, vitaminas, minerales)

---

## 🔧 Tecnologías Utilizadas

### Backend & API

- **FastAPI**: Framework web moderno y rápido
- **Uvicorn**: Servidor ASGI

### Machine Learning

- **scikit-learn**: Modelos RandomForest y GradientBoosting
- **pandas**: Manipulación de datos
- **numpy**: Operaciones numéricas

### NLP

- **spaCy**: Procesamiento de lenguaje natural en español
- **TF-IDF**: Vectorización de texto

### Visualización (Demo)

- **matplotlib**: Gráficas
- **seaborn**: Visualizaciones estadísticas

---

## 📊 Rendimiento Actual de los Modelos

### Clasificador de Momento de Comida

- Accuracy en entrenamiento: **88.81%**
- Accuracy en prueba: **55.91%**
- Validación cruzada: **66.44% ±3.98%**
- ⚠️ **Sobreajuste detectado** (diferencia de 32.89%)

### Predictor de Porciones

- R² en entrenamiento: **0.9372 (93.72%)**
- R² en prueba: **0.0539 (5.39%)**
- RMSE en prueba: **±84.1g**
- ⚠️ **Sobreajuste significativo**

### 💡 Mejoras Planificadas

1. Aumentar datasets a 500+ ejemplos
2. Ajustar hiperparámetros (reducir `max_depth`, `learning_rate`)
3. Implementar regularización
4. Feature engineering adicional
5. Validación cruzada más robusta

---

## 🔄 Flujo de Trabajo

```
Entrada de Usuario
    ↓
┌─────────────────────────────────────┐
│  1. Clasificación ML                │
│     Random Forest                   │
│     → desayuno/almuerzo/cena       │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  2. Predicción de Porción ML        │
│     Gradient Boosting               │
│     → gramos estimados             │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  3. Extracción NLP                  │
│     spaCy + Estrategias Híbridas    │
│     → ingredientes                  │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  4. Búsqueda Nutricional            │
│     Índices + Scoring Inteligente   │
│     → info nutricional INCAP       │
└─────────────────────────────────────┘
    ↓
┌─────────────────────────────────────┐
│  5. Análisis Nutricional            │
│     Ajuste por porción + VDR       │
│     → reporte completo             │
└─────────────────────────────────────┘
```

---

## 🎯 Casos de Uso

### 1. Análisis de Dieta Personal

Analiza tus comidas diarias para llevar un control nutricional detallado.

### 2. Registro Nutricional

Genera reportes automáticos de ingesta calórica y nutricional.

### 3. Recomendaciones

Identifica desbalances nutricionales y sugiere mejoras.

### 4. Investigación

Dataset enriquecido para análisis de patrones alimenticios en Guatemala y Latinoamérica.

---

## 🧪 Testing

```bash
# Ejecutar tests unitarios
pytest tests/

# Demo interactiva de modelos
cd demo_ml
python demo_modelos.py
```

---

## 📝 Notas de Desarrollo

### Datasets Actualizados Recientemente

- ✅ `momentos_comida.csv`: Expandido de 150 a 370+ ejemplos
- ✅ `porciones.csv`: Expandido de 39 a 305 ejemplos
- ✅ Incluye comidas típicas de Guatemala y Latinoamérica

### Mejoras Implementadas

- ✅ Buscador nutricional 10-20x más rápido (con índices)
- ✅ Manejo automático de plurales y acentos
- ✅ Sistema de puntuación inteligente
- ✅ Demo independiente con visualizaciones
- ✅ Detección automática de sobreajuste

### Pendientes

- ⏳ Reducir sobreajuste en modelos
- ⏳ Ampliar datasets a 500+ ejemplos
- ⏳ Implementar cache para búsquedas
- ⏳ Tests unitarios más completos

---

## 🤝 Contribuir

Para contribuir al proyecto:

1. **Agregar datos de entrenamiento**: Editar CSVs en `data/datasets/`
2. **Mejorar modelos**: Ajustar hiperparámetros en `entrenar_modelos.py`
3. **Probar cambios**: Usar `demo_ml/demo_modelos.py`
4. **Documentar**: Actualizar READMEs correspondientes

---

## 📄 Licencia

Proyecto educativo - Sistema de Análisis Nutricional con ML/NLP

---

## 📧 Contacto

**Sistema de Análisis Nutricional**

- Demo ML: `demo_ml/`
- API: `http://localhost:8000/docs`
- Datasets: `data/datasets/`

---

**Última actualización**: Noviembre 2025
**Versión**: 2.0
