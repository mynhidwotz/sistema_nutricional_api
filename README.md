# Sistema de Análisis Nutricional con Machine Learning

API REST para análisis nutricional automatizado de descripciones en lenguaje natural usando Machine Learning y Procesamiento de Lenguaje Natural (NLP).

## Descripción

Este sistema permite analizar descripciones de comidas en español y obtener información nutricional detallada. Utiliza modelos de Machine Learning para:

- Clasificar el momento de comida (desayuno, almuerzo, cena)
- Predecir el peso en gramos de las porciones
- Extraer ingredientes automáticamente
- Buscar información nutricional en la tabla INCAP TCA 2009 (17,000+ alimentos)
- Calcular valores nutricionales totales y distribución de macronutrientes

## Tecnologías

- **Backend:** FastAPI (Python 3.8+)
- **Machine Learning:** scikit-learn
  - Random Forest Classifier (clasificación de momentos)
  - Gradient Boosting Regressor (predicción de porciones)
- **NLP:** spaCy (procesamiento de lenguaje natural)
- **Base de datos nutricional:** INCAP TCA 2009 (Instituto de Nutrición de Centro América y Panamá)

## Instalación

### Requisitos Previos

- Python 3.8 o superior
- pip (gestor de paquetes de Python)

### Pasos de Instalación

1. Clonar el repositorio:

```bash
git clone <url-del-repositorio>
cd sistema_nutricional_api
```

2. Crear un entorno virtual (recomendado):

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. Instalar dependencias:

```bash
pip install -r requirements.txt
```

4. Descargar el modelo de spaCy en español:

```bash
python -m spacy download es_core_news_sm
```

5. Entrenar los modelos de Machine Learning:

```bash
python entrenar_modelos.py
```

## Uso

### Iniciar la API

```bash
uvicorn app:app --reload
```

La API estará disponible en: `http://localhost:8000`

Documentación interactiva: `http://localhost:8000/docs`

### Endpoints Principales

#### POST `/analyze` - Análisis Nutricional

Analiza una descripción de comida y devuelve información nutricional completa.

**Request:**

```json
{
  "texto": "Desayuné dos huevos revueltos con tortillas y café con leche"
}
```

**Response:**

```json
{
  "momento": "desayuno",
  "confianza_momento": 0.85,
  "porcion_predicha": 180,
  "alimentos": [
    "HUEVO, DE GALLINA, ENTERO, CRUDO",
    "TORTILLA, DE MAIZ, CRUDA",
    "CAFE, PREPARADO, NEGRO",
    "LECHE, DE VACA, FLUIDA, ENTERA"
  ],
  "totales": {
    "energia_kcal": 452,
    "proteina_g": 28.5,
    "grasa_g": 18.2,
    "carbohidratos_g": 48.3,
    "fibra_g": 4.2,
    "calcio_mg": 245,
    "hierro_mg": 3.1
  },
  "distribucion_macronutrientes": {
    "proteinas": 25.2,
    "grasas": 29.8,
    "carbohidratos": 45.0
  }
}
```

#### POST `/add-training-data` - Agregar Datos de Entrenamiento

Permite agregar nuevos ejemplos para mejorar los modelos.

**Request:**

```json
{
  "texto": "Almorcé un plato grande de pasta con pollo",
  "momento": "almuerzo",
  "gramos": 350
}
```

#### GET `/stats` - Estadísticas del Sistema

Devuelve estadísticas sobre los modelos y la base de datos nutricional.

#### POST `/retrain` - Reentrenar Modelos

Reentrena los modelos de Machine Learning con los datos actualizados.

#### POST `/search-food` - Búsqueda de Alimentos

Busca alimentos específicos en la base de datos nutricional.

**Request:**

```json
{
  "alimento": "pollo"
}
```

## Estructura del Proyecto

```
sistema_nutricional_api/
├── app.py                      # API REST (FastAPI)
├── sistema_nutricional.py      # Sistema principal con modelos ML
├── buscador_nutricional.py     # Búsqueda en base de datos INCAP
├── entrenar_modelos.py         # Script de entrenamiento
├── requirements.txt            # Dependencias
├── data/
│   ├── INCAPTCA2009.csv       # Base de datos nutricional
│   └── datasets/
│       ├── momentos_comida.csv # Dataset clasificación
│       └── porciones.csv       # Dataset predicción
├── models/                     # Modelos entrenados
│   ├── clasificador_momento.pkl
│   ├── vectorizer_momento.pkl
│   ├── predictor_porciones.pkl
│   └── vectorizer_porciones.pkl
└── demo_ml/                    # Evaluación de modelos
    └── demo_modelos.py
```

## Componentes del Sistema

### 1. AnalizadorTexto

Procesa texto en lenguaje natural usando spaCy para extraer ingredientes y normalizar descripciones.

### 2. ClasificadorMomentoComida

Modelo de Random Forest que clasifica si una descripción corresponde a desayuno, almuerzo o cena.

- Algoritmo: Random Forest Classifier
- Features: TF-IDF (200 características)
- Dataset: 370+ ejemplos

### 3. PredictorPorciones

Modelo de Gradient Boosting que estima el peso en gramos de una porción descrita.

- Algoritmo: Gradient Boosting Regressor
- Features: cantidad de palabras, descriptores de tamaño, tipo de comida
- Dataset: 305+ ejemplos

### 4. BuscadorNutricional

Sistema de búsqueda inteligente en la tabla INCAP con:

- Normalización de texto (manejo de acentos, plural/singular)
- Índices pre-construidos para búsqueda eficiente
- Sinónimos comunes (palta/aguacate, jitomate/tomate)
- Selección automática de preparación más relevante

### 5. AnalizadorNutricional

Calcula información nutricional total:

- Suma de nutrientes ajustados por porción
- Distribución de macronutrientes (proteínas, grasas, carbohidratos)
- Porcentajes de valor diario recomendado

## Evaluación de Modelos

Para evaluar el rendimiento de los modelos:

```bash
cd demo_ml
python demo_modelos.py
```

Esto generará:

- Métricas de precisión y error
- Matrices de confusión
- Gráficas de importancia de features
- Reporte HTML completo

## Ejemplos de Uso

### Desde Python

```python
import sistema_nutricional as sn

# Inicializar sistema
sistema = sn.main()

# Analizar descripción
resultado = sistema.analizar_descripcion_completa(
    "Cené una ensalada verde con pollo a la plancha"
)

print(f"Momento: {resultado['momento']}")
print(f"Calorías: {resultado['totales']['energia_kcal']} kcal")
```

### Desde cURL

```bash
curl -X POST "http://localhost:8000/analyze" \
  -H "Content-Type: application/json" \
  -d '{"texto": "Almorcé pollo con arroz y frijoles"}'
```

## Mejoras Futuras

- Aumentar dataset de entrenamiento (actualmente 370 y 305 ejemplos)
- Implementar validación con usuarios reales
- Agregar soporte para recetas completas
- Incluir restricciones dietéticas (vegetariano, celíaco, etc.)
- Expandir a otros idiomas
- Integración con bases de datos nutricionales internacionales

## Base de Datos Nutricional

Este proyecto utiliza la **Tabla de Composición de Alimentos de Centroamérica (INCAP TCA 2009)**, que contiene información nutricional de más de 17,000 alimentos de la región centroamericana.

Fuente: Instituto de Nutrición de Centro América y Panamá (INCAP)

## Licencia

Este proyecto es de código abierto y está disponible para fines educativos.

## Contacto

Para preguntas, sugerencias o colaboraciones, por favor abre un issue en el repositorio.

## Agradecimientos

- Instituto de Nutrición de Centro América y Panamá (INCAP) por la base de datos nutricional
- Comunidad de spaCy por las herramientas de NLP en español
- scikit-learn por los algoritmos de Machine Learning
