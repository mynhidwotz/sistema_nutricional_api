# Datasets de Entrenamiento

Esta carpeta contiene los datasets utilizados para entrenar los modelos de Machine Learning del sistema nutricional.

## Archivos

### 1. `momentos_comida.csv`

Dataset para entrenar el **Clasificador de Momento de Comida** (Random Forest).

**Columnas:**

- `descripcion`: Texto describiendo la comida (ej: "huevos revueltos con pan tostado")
- `momento`: Clasificación del momento (desayuno, almuerzo, cena)

**Estadísticas:**

- Total de ejemplos: 150
- Distribución: 50 desayunos, 50 almuerzos, 50 cenas
- Uso: Entrenamiento del modelo de clasificación de momentos de comida

**Formato de ejemplo:**

```
descripcion,momento
huevos revueltos con pan tostado y café con leche,desayuno
pollo guisado con arroz blanco y frijoles negros,almuerzo
ensalada verde con atún y pan integral,cena
```

---

### 2. `porciones.csv`

Dataset para entrenar el **Predictor de Porciones** (Gradient Boosting Regressor).

**Columnas:**

- `descripcion`: Texto describiendo la porción (ej: "un plato de arroz")
- `cantidad_palabras`: Número de palabras en la descripción
- `tiene_cantidad`: Indica si hay un cuantificador (1 = sí, 0 = no)
- `descriptor_tamano`: Palabra que indica tamaño (ej: "plato", "taza", "poco")
- `tipo_comida`: Tipo de alimento principal (ej: "arroz", "pollo", "ensalada")
- `gramos_reales`: Peso real estimado en gramos

**Estadísticas:**

- Total de ejemplos: 39
- Rango de porciones: 15g - 300g
- Distribución:
  - Pequeñas (30-80g): 5 ejemplos
  - Medianas (80-150g): 7 ejemplos
  - Grandes (150-250g): 8 ejemplos
  - Muy grandes (250-400g): 5 ejemplos
  - Líquidos (200-300ml): 4 ejemplos
  - Con números específicos: 6 ejemplos
  - Con adjetivos de tamaño: 4 ejemplos

**Formato de ejemplo:**

```
descripcion,cantidad_palabras,tiene_cantidad,descriptor_tamano,tipo_comida,gramos_reales
un plato de arroz,4,1,plato,arroz,200
media taza de arroz,4,1,media,arroz,100
un poco de ensalada,4,1,poco,ensalada,50
```

---

## Cómo agregar más datos

### Opción 1: Editar directamente los archivos CSV

1. Abre el archivo CSV correspondiente con un editor de texto o Excel
2. Agrega nuevas filas siguiendo el formato existente
3. Guarda los cambios
4. Ejecuta `python entrenar_modelos.py` para reentrenar

### Opción 2: Usar la API

```bash
POST http://localhost:8000/add-training-data
Content-Type: multipart/form-data

file: [tu_archivo.csv]
```

### Opción 3: Programáticamente

```python
import pandas as pd

# Cargar dataset existente
df = pd.read_csv('./data/datasets/momentos_comida.csv')

# Agregar nuevos datos
nuevos_datos = {
    'descripcion': ['café con pan', 'sopa de lentejas'],
    'momento': ['desayuno', 'almuerzo']
}
df_nuevo = pd.DataFrame(nuevos_datos)

# Combinar y guardar
df_final = pd.concat([df, df_nuevo], ignore_index=True)
df_final.to_csv('./data/datasets/momentos_comida.csv', index=False)
```

---

## Validación de Datos

### momentos_comida.csv

- La columna `momento` debe contener solo: "desayuno", "almuerzo" o "cena"
- La columna `descripcion` no debe estar vacía
- Se recomienda mantener balance entre clases (igual número de ejemplos por momento)

### porciones.csv

- `gramos_reales` debe ser un número entre 10 y 500
- `tiene_cantidad` debe ser 0 o 1
- `cantidad_palabras` debe coincidir con el número real de palabras
- Los valores de `descriptor_tamano` y `tipo_comida` se codifican automáticamente

---

## Reentrenamiento

Después de modificar los datasets, ejecuta:

```bash
python entrenar_modelos.py
```

Esto:

1. Cargará los nuevos datasets desde los archivos CSV
2. Entrenará ambos modelos con los datos actualizados
3. Guardará los modelos en `./models/`
4. Mostrará métricas de evaluación

---

## Notas Técnicas

- **Encoding**: Todos los archivos CSV usan codificación UTF-8
- **Separador**: Coma (`,`)
- **Encabezados**: Primera fila contiene nombres de columnas
- **Respaldo**: Si los archivos CSV no existen, el sistema usa datasets embebidos en el código
- **Ubicación**: Los archivos deben estar en `./data/datasets/`

---

## Estructura de Carpetas

```
data/
├── datasets/
│   ├── momentos_comida.csv    # Dataset de clasificación
│   ├── porciones.csv          # Dataset de regresión
│   └── README.md              # Este archivo
└── INCAPTCA2009.csv           # Base de datos nutricional
```
