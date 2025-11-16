# -*- coding: utf-8 -*-
"""
Buscador Nutricional Inteligente
Búsqueda eficiente de alimentos en la tabla INCAP TCA 2009
"""

import pandas as pd
import unicodedata
import re
from difflib import get_close_matches
from collections import defaultdict


class BuscadorNutricional:
    """Busca alimentos en la tabla INCAP con búsqueda inteligente y eficiente"""

    def __init__(self, df_incap):
        self.df = df_incap

        # Crear índices para búsqueda eficiente
        self._crear_indices()

        # Sinónimos comunes
        self.sinonimos = {
            "palta": "aguacate",
            "jitomate": "tomate",
            "banana": "platano",
            "banano": "platano",
            "puerco": "cerdo",
            "chancho": "cerdo",
            "lechuga": "lechuga",
            "papa": "papa",
            "patata": "papa",
        }

        # Patrones de preparación
        self.patrones_preparacion = [
            "crudo",
            "cocido",
            "asado",
            "frito",
            "horneado",
            "enlatado",
            "fresco",
            "seco",
            "tostado",
            "hervido",
        ]

    def _crear_indices(self):
        """Crea índices para búsqueda rápida"""
        # Normalizar nombres para búsqueda
        self.df["nombre_normalizado"] = self.df["NOMBRE"].apply(self._normalizar_texto)

        # Índice por primera palabra (ingrediente principal)
        self.indice_primera_palabra = defaultdict(list)

        # Índice por todas las palabras clave
        self.indice_palabras = defaultdict(list)

        # Índice por grupo nutricional
        self.indice_grupo = defaultdict(list)

        print("Construyendo índices de búsqueda...")

        for idx, row in self.df.iterrows():
            nombre_norm = row["nombre_normalizado"]
            grupo = row["GRUPO"] if "GRUPO" in row else ""

            # Indexar primera palabra (antes de la coma)
            if "," in nombre_norm:
                primera = nombre_norm.split(",")[0].strip()
            else:
                primera = nombre_norm.split()[0].strip() if nombre_norm else ""

            if primera:
                self.indice_primera_palabra[primera].append(idx)

            # Indexar todas las palabras significativas (> 3 letras)
            palabras = [
                p.strip()
                for p in nombre_norm.replace(",", " ").split()
                if len(p.strip()) > 3
            ]

            for palabra in palabras:
                self.indice_palabras[palabra].append(idx)

            # Indexar por grupo
            if grupo:
                grupo_norm = self._normalizar_texto(str(grupo))
                self.indice_grupo[grupo_norm].append(idx)

        print(
            f"Índices creados: {len(self.indice_primera_palabra)} ingredientes principales"
        )

    def _normalizar_texto(self, texto):
        """Normaliza texto: minúsculas, sin acentos, sin caracteres especiales"""
        if not isinstance(texto, str):
            return ""

        # Remover acentos usando unicodedata
        texto = unicodedata.normalize("NFKD", texto)
        texto = texto.encode("ASCII", "ignore").decode("ASCII")

        # Minúsculas y limpiar espacios
        texto = texto.lower().strip()

        # Remover caracteres especiales pero mantener comas, espacios y guiones
        texto = re.sub(r"[^\w\s,\-]", "", texto)

        # Normalizar espacios múltiples
        texto = re.sub(r"\s+", " ", texto)

        return texto

    def _normalizar_ingrediente(self, ingrediente):
        """Normaliza ingrediente y maneja sinónimos y plurales"""
        ingrediente = self._normalizar_texto(ingrediente)

        # Aplicar sinónimos
        for sinonimo, reemplazo in self.sinonimos.items():
            if sinonimo == ingrediente or ingrediente.startswith(sinonimo + " "):
                ingrediente = ingrediente.replace(sinonimo, reemplazo)

        # Manejar plurales simples (español)
        singular = None
        if ingrediente.endswith("es") and len(ingrediente) > 4:
            # frijoles -> frijol
            singular = ingrediente[:-2]
        elif ingrediente.endswith("s") and len(ingrediente) > 4:
            # huevos -> huevo
            singular = ingrediente[:-1]

        return ingrediente, singular

    def buscar(self, ingrediente, preferir_preparacion=None):
        """
        Busca un ingrediente en la tabla con lógica inteligente

        Args:
            ingrediente: nombre del ingrediente a buscar
            preferir_preparacion: preparación preferida (cocido, crudo, etc.)

        Returns:
            dict con información nutricional o None
        """
        if not ingrediente:
            return None

        ingrediente_norm, singular = self._normalizar_ingrediente(ingrediente)

        # PASO 1: Búsqueda exacta por primera palabra
        candidatos = self._buscar_por_primera_palabra(ingrediente_norm)

        # PASO 2: Si no hay resultados, buscar por singular
        if not candidatos and singular:
            candidatos = self._buscar_por_primera_palabra(singular)

        # PASO 3: Búsqueda por palabras clave
        if not candidatos:
            candidatos = self._buscar_por_palabras(ingrediente_norm)

        # PASO 4: Búsqueda difusa solo si no hay candidatos (más costosa)
        if not candidatos:
            candidatos = self._buscar_difusa(ingrediente_norm)

        # PASO 5: Filtrar por preparación preferida si se especificó
        if candidatos and preferir_preparacion:
            filtrados = self._filtrar_por_preparacion(candidatos, preferir_preparacion)
            if filtrados:
                candidatos = filtrados

        # PASO 6: Seleccionar mejor candidato usando sistema de puntuación
        if candidatos:
            mejor_idx = self._seleccionar_mejor_candidato(candidatos, ingrediente_norm)
            return self._extraer_info(self.df.iloc[mejor_idx])

        return None

    def _buscar_por_primera_palabra(self, ingrediente):
        """Busca por coincidencia exacta en primera palabra (ingrediente principal)"""
        # Extraer primera palabra del ingrediente
        primera = ingrediente.split(",")[0].split()[0] if ingrediente else ""

        # Buscar en el índice
        return self.indice_primera_palabra.get(primera, [])

    def _buscar_por_palabras(self, ingrediente):
        """Busca por palabras clave con scoring"""
        palabras = [
            p.strip()
            for p in ingrediente.replace(",", " ").split()
            if len(p.strip()) > 3
        ]

        if not palabras:
            return []

        # Contar coincidencias por índice
        coincidencias = defaultdict(int)

        for palabra in palabras:
            indices = self.indice_palabras.get(palabra, [])
            for idx in indices:
                coincidencias[idx] += 1

        # Devolver índices ordenados por cantidad de coincidencias
        if coincidencias:
            return sorted(
                coincidencias.keys(), key=lambda x: coincidencias[x], reverse=True
            )[
                :10
            ]  # Limitar a top 10

        return []

    def _buscar_difusa(self, ingrediente, umbral=0.7):
        """Búsqueda difusa en nombres normalizados (más lenta, último recurso)"""
        nombres = self.df["nombre_normalizado"].tolist()

        # Buscar coincidencias difusas
        coincidencias = get_close_matches(ingrediente, nombres, n=5, cutoff=umbral)

        if coincidencias:
            # Devolver índices de las coincidencias
            indices = []
            for coincidencia in coincidencias:
                idx = self.df[self.df["nombre_normalizado"] == coincidencia].index
                if len(idx) > 0:
                    indices.append(idx[0])
            return indices

        return []

    def _filtrar_por_preparacion(self, candidatos, preparacion):
        """Filtra candidatos por tipo de preparación"""
        preparacion_norm = self._normalizar_texto(preparacion)

        filtrados = []
        for idx in candidatos:
            nombre_norm = self.df.iloc[idx]["nombre_normalizado"]
            if preparacion_norm in nombre_norm:
                filtrados.append(idx)

        # Si no hay resultados con la preparación específica, devolver todos
        return filtrados if filtrados else candidatos

    def _seleccionar_mejor_candidato(self, candidatos, ingrediente_norm):
        """
        Selecciona el mejor candidato usando sistema de puntuación

        Criterios:
        - Coincidencia al inicio del nombre (mayor prioridad)
        - Preparación natural (crudo > cocido > procesado)
        - Completitud de datos nutricionales
        - Longitud del nombre (más corto = más general)
        """
        if len(candidatos) == 1:
            return candidatos[0]

        puntuaciones = []

        for idx in candidatos:
            row = self.df.iloc[idx]
            nombre = row["nombre_normalizado"]
            puntuacion = 0

            # +15 puntos: El nombre empieza exactamente con el ingrediente
            if nombre.startswith(ingrediente_norm):
                puntuacion += 15

            # +10 puntos: El ingrediente está en la primera parte (antes de coma)
            primera_parte = nombre.split(",")[0]
            if ingrediente_norm in primera_parte:
                puntuacion += 10

            # +5 puntos: Preferir alimentos "crudos" o "frescos" (menos procesados)
            if "crudo" in nombre or "fresco" in nombre:
                puntuacion += 5

            # +3 puntos: Preferir "cocido" sobre procesado
            if "cocido" in nombre or "hervido" in nombre:
                puntuacion += 3

            # -3 puntos: Penalizar alimentos muy procesados
            if any(
                p in nombre
                for p in ["enlatado", "envasado", "procesado", "instantaneo"]
            ):
                puntuacion -= 3

            # +1 punto por cada dato nutricional completo
            columnas_nutricionales = [
                "Proteina(g)",
                "Grasa_Total(g)",
                "HDC(g)",
                "Fibra_Dietetica(g)",
                "Calcio(mg)",
            ]
            for col in columnas_nutricionales:
                if col in row and pd.notna(row[col]) and row[col] > 0:
                    puntuacion += 1

            # -1 punto por cada 10 caracteres extra (preferir nombres cortos/generales)
            longitud_extra = max(0, len(nombre) - 30) // 10
            puntuacion -= longitud_extra

            puntuaciones.append((idx, puntuacion))

        # Devolver el índice con mayor puntuación
        return max(puntuaciones, key=lambda x: x[1])[0]

    def buscar_por_grupo(self, grupo):
        """
        Busca todos los alimentos de un grupo específico

        Args:
            grupo: nombre del grupo (ej: "CEREALES", "CARNES")

        Returns:
            list de dict con información nutricional
        """
        grupo_norm = self._normalizar_texto(grupo)
        indices = self.indice_grupo.get(grupo_norm, [])

        return [self._extraer_info(self.df.iloc[idx]) for idx in indices]

    def listar_grupos(self):
        """Lista todos los grupos nutricionales disponibles"""
        if "GRUPO" in self.df.columns:
            return sorted(self.df["GRUPO"].unique().tolist())
        return []

    def sugerir_similares(self, ingrediente, n=5):
        """
        Sugiere alimentos similares al ingrediente

        Args:
            ingrediente: nombre del ingrediente
            n: número máximo de sugerencias

        Returns:
            list de dict con información nutricional
        """
        ingrediente_norm, singular = self._normalizar_ingrediente(ingrediente)

        # Buscar por palabras clave con umbral más bajo
        candidatos = self._buscar_por_palabras(ingrediente_norm)

        # Si no hay suficientes, usar búsqueda difusa más permisiva
        if len(candidatos) < n:
            difusos = self._buscar_difusa(ingrediente_norm, umbral=0.5)
            candidatos.extend([idx for idx in difusos if idx not in candidatos])

        # Limitar a n resultados
        candidatos = candidatos[:n]

        return [self._extraer_info(self.df.iloc[idx]) for idx in candidatos]

    def buscar_multiple(self, ingredientes, preferir_preparacion=None):
        """
        Busca múltiples ingredientes en una sola llamada

        Args:
            ingredientes: lista de nombres de ingredientes
            preferir_preparacion: preparación preferida

        Returns:
            dict con resultados: {"encontrados": [...], "no_encontrados": [...]}
        """
        encontrados = []
        no_encontrados = []

        for ingrediente in ingredientes:
            resultado = self.buscar(ingrediente, preferir_preparacion)
            if resultado:
                encontrados.append(resultado)
            else:
                no_encontrados.append(ingrediente)

        return {"encontrados": encontrados, "no_encontrados": no_encontrados}

    def _extraer_info(self, fila):
        """Extrae información nutricional de una fila del DataFrame"""

        # Mapeo de columnas (maneja variaciones en nombres de columnas)
        def obtener_valor(columnas_posibles):
            for col in columnas_posibles:
                if col in fila.index and pd.notna(fila[col]):
                    return float(fila[col])
            return 0.0

        return {
            "codigo": fila.get("Codigo", ""),
            "nombre": fila["NOMBRE"],
            "grupo": fila.get("GRUPO", ""),
            "energia_kcal": obtener_valor(["Energia(kcal)", "Energia", "Calorias"]),
            "proteina_g": obtener_valor(["Proteina(g)", "Proteina", "Proteinas"]),
            "grasa_g": obtener_valor(["Grasa_Total(g)", "Grasa Total", "Grasas"]),
            "carbohidratos_g": obtener_valor(["HDC(g)", "Carbohidratos", "CHO"]),
            "fibra_g": obtener_valor(
                ["Fibra_Dietetica(g)", "Fibra Dietetica", "Fibra"]
            ),
            "calcio_mg": obtener_valor(["Calcio(mg)", "Calcio"]),
            "hierro_mg": obtener_valor(["Hierro(mg)", "Hierro"]),
            "vitamina_c_mg": obtener_valor(["Vita_C(mg)", "Vitamina C", "VitC"]),
            "vitamina_a_mcg": obtener_valor(
                ["Vita_A_EQ_Retinol(mcg)", "Vitamina A", "VitA"]
            ),
            "aprovechamiento": obtener_valor(["Aprovecha(%)", "Aprovechamiento"]),
        }

    def estadisticas(self):
        """Devuelve estadísticas del buscador"""
        return {
            "total_alimentos": len(self.df),
            "total_grupos": len(self.indice_grupo),
            "ingredientes_principales": len(self.indice_primera_palabra),
            "palabras_indexadas": len(self.indice_palabras),
            "grupos_disponibles": self.listar_grupos(),
        }


# ============================================================================
# FUNCIÓN AUXILIAR PARA CREAR INSTANCIA
# ============================================================================


def crear_buscador(ruta_csv="./data/INCAPTCA2009.csv"):
    """
    Crea una instancia del BuscadorNutricional desde un archivo CSV

    Args:
        ruta_csv: ruta al archivo INCAPTCA2009.csv

    Returns:
        BuscadorNutricional inicializado
    """
    try:
        df = pd.read_csv(ruta_csv, encoding="utf-8")
        print(f"Tabla INCAP cargada: {len(df)} alimentos")
        return BuscadorNutricional(df)
    except FileNotFoundError:
        print(f"ERROR: Archivo no encontrado: {ruta_csv}")
        raise
    except Exception as e:
        print(f"ERROR al cargar tabla INCAP: {e}")
        raise


# ============================================================================
# TESTING (solo para pruebas directas)
# ============================================================================

if __name__ == "__main__":
    print("=" * 80)
    print("PRUEBA DEL BUSCADOR NUTRICIONAL")
    print("=" * 80)

    # Crear buscador
    buscador = crear_buscador()

    # Mostrar estadísticas
    print("\nEstadísticas del buscador:")
    stats = buscador.estadisticas()
    for key, value in stats.items():
        if key != "grupos_disponibles":
            print(f"  {key}: {value}")

    # Casos de prueba
    print("\n" + "=" * 80)
    print("CASOS DE PRUEBA")
    print("=" * 80)

    casos = [
        "huevo",
        "huevos",
        "pollo",
        "arroz",
        "frijoles",
        "tortilla",
        "aguacate",
        "tomate",
        "papa",
    ]

    for caso in casos:
        print(f"\nBuscando: '{caso}'")
        resultado = buscador.buscar(caso)
        if resultado:
            print(f"  ✓ Encontrado: {resultado['nombre']}")
            print(f"    Grupo: {resultado['grupo']}")
            print(f"    Energía: {resultado['energia_kcal']:.1f} kcal")
        else:
            print(f"  ✗ No encontrado")
