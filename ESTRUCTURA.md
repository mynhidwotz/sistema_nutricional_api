# 📂 Estructura del Proyecto - Sistema Nutricional

```
sistema_nutricional_api/
│
├── 📄 README.md                          # Documentación principal del proyecto
├── 📄 requirements.txt                   # Dependencias Python
├── 📄 .env                              # Variables de entorno
│
├── 🚀 ARCHIVOS PRINCIPALES
│   ├── app.py                           # API REST con FastAPI ⭐
│   ├── sistema_nutricional.py           # Sistema ML/NLP principal
│   ├── buscador_nutricional.py          # Buscador inteligente mejorado
│   ├── entrenar_modelos.py              # Script de entrenamiento
│   └── datasets_respaldo.py             # Datasets de fallback
│
├── 📊 data/                              # DATOS
│   ├── INCAPTCA2009.csv                 # Tabla nutricional (1448 alimentos)
│   └── datasets/
│       ├── momentos_comida.csv          # 370+ ejemplos para clasificador
│       ├── porciones.csv                # 305 ejemplos para predictor
│       └── README.md
│
├── 🤖 models/                            # MODELOS ENTRENADOS
│   ├── clasificador_momento.pkl
│   ├── vectorizer_momento.pkl
│   ├── predictor_porciones.pkl
│   ├── encoder_descriptor.pkl
│   └── encoder_tipo_comida.pkl
│
├── 🧪 demo_ml/                           # DEMO INTERACTIVA ⭐ NUEVA
│   ├── demo_modelos.py                  # Aplicación de prueba y análisis
│   ├── ejecutar_demo.bat                # Script inicio Windows
│   ├── ejecutar_demo.sh                 # Script inicio Linux/Mac
│   ├── README.md                        # Documentación completa
│   ├── .gitignore                       # Ignorar resultados generados
│   │
│   └── [GENERADOS AL EJECUTAR]
│       ├── resultados_matriz_confusion_momento.png
│       ├── resultados_importancia_palabras.png
│       ├── resultados_predicciones_porciones.png
│       └── reporte_modelos.html
│
├── 🧪 tests/                             # Tests unitarios
│
└── 🔧 Otros
    ├── venv/                            # Entorno virtual (ignorado)
    ├── __pycache__/                     # Cache Python (ignorado)
    └── .vscode/                         # Configuración VS Code
```

---

## 🎯 Flujo de Trabajo Recomendado

### 1️⃣ Desarrollo y Pruebas

```bash
# Entrenar modelos
python entrenar_modelos.py

# Probar modelos (sin API)
cd demo_ml
python demo_modelos.py

# Ejecutar API
uvicorn app:app --reload
```

### 2️⃣ Análisis de Modelos

```bash
cd demo_ml
ejecutar_demo.bat          # Windows
./ejecutar_demo.sh         # Linux/Mac
```

### 3️⃣ Mejorar Datasets

```bash
# Editar CSVs
nano data/datasets/momentos_comida.csv
nano data/datasets/porciones.csv

# Reentrenar
python entrenar_modelos.py

# Validar mejoras
cd demo_ml && python demo_modelos.py
```

---

## 📦 Componentes Clave

| Componente     | Ubicación                 | Propósito                           |
| -------------- | ------------------------- | ----------------------------------- |
| **API REST**   | `app.py`                  | Endpoints para análisis nutricional |
| **Sistema ML** | `sistema_nutricional.py`  | Modelos + NLP + Análisis            |
| **Buscador**   | `buscador_nutricional.py` | Búsqueda inteligente INCAP          |
| **Demo**       | `demo_ml/`                | Pruebas y visualizaciones           |
| **Datasets**   | `data/datasets/`          | Datos de entrenamiento              |
| **Modelos**    | `models/`                 | Modelos entrenados (.pkl)           |

---

## 🆕 Novedades - Carpeta demo_ml/

**¿Por qué una carpeta separada?**

- ✅ Organización limpia del código
- ✅ Independiente del API
- ✅ Fácil de ejecutar y compartir
- ✅ Resultados agrupados en un lugar
- ✅ No interfiere con el sistema principal

**Características:**

- 🔬 Pruebas exhaustivas de modelos
- 📊 Visualizaciones profesionales
- 📈 Métricas detalladas
- 🎯 Detección de sobreajuste
- 📄 Reporte HTML automático
- 🧪 Casos de prueba personalizados

---

## 🚀 Inicio Rápido por Objetivo

### "Quiero usar el sistema"

```bash
uvicorn app:app --reload
# Ir a: http://localhost:8000/docs
```

### "Quiero probar los modelos"

```bash
cd demo_ml
python demo_modelos.py
```

### "Quiero mejorar los modelos"

```bash
# 1. Editar datasets
nano data/datasets/momentos_comida.csv

# 2. Reentrenar
python entrenar_modelos.py

# 3. Validar
cd demo_ml && python demo_modelos.py
```

### "Quiero agregar datos"

```bash
# Opción 1: Editar CSV directamente
nano data/datasets/porciones.csv

# Opción 2: Usar API
POST http://localhost:8000/add-training-data
```

---

## 📚 Documentación Adicional

- **Sistema Principal**: `README.md` (raíz)
- **Demo ML**: `demo_ml/README.md`
- **Datasets**: `data/datasets/README.md`

---

**Sistema de Análisis Nutricional v2.0**
_Machine Learning + NLP para análisis nutricional inteligente_
