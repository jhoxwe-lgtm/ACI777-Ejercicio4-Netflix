"""Configuracion compartida del proyecto ACI777.

Centraliza rutas, variables, semillas y parametros de los modelos para
evitar copias desalineadas entre scripts.
"""

from datetime import date
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. RUTAS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DIR_RAW = ROOT / "data" / "raw"
DIR_PROCESSED = ROOT / "data" / "processed"
DIR_RESULTADOS = ROOT / "resultados"

ARCHIVO_CRUDO = DIR_RAW / "netflix_titles.csv"
ARCHIVO_PROCESADO = DIR_PROCESSED / "netflix_titles_preparado.csv"
ARCHIVO_PELICULAS = DIR_PROCESSED / "peliculas_agrupamiento.csv"
ARCHIVO_PELICULAS_ESCALADAS = (
    DIR_PROCESSED / "peliculas_agrupamiento_escalado.csv"
)

RESULTADOS_AUDITORIA = DIR_RESULTADOS / "auditoria"
RESULTADOS_AGRUPAMIENTO = DIR_RESULTADOS / "agrupamiento"
RESULTADOS_CLASIFICACION = DIR_RESULTADOS / "clasificacion"
RESULTADOS_KMEANS = DIR_RESULTADOS / "kmeans"
RESULTADOS_DBSCAN = DIR_RESULTADOS / "dbscan"
RESULTADOS_COMPARACION = DIR_RESULTADOS / "comparacion"

# Archivos que guardan la configuracion elegida por cada metodo
ELECCION_KMEANS = RESULTADOS_KMEANS / "configuracion_elegida.csv"
ELECCION_DBSCAN = RESULTADOS_DBSCAN / "configuracion_elegida.csv"


# --------------------------------------------------
# 2. DATOS
# --------------------------------------------------

COLUMNAS_CRUDO = [
    "show_id",
    "type",
    "title",
    "director",
    "cast",
    "country",
    "date_added",
    "release_year",
    "rating",
    "duration",
    "listed_in",
    "description",
]

TIPOS_VALIDOS = ("Movie", "TV Show")

# Limites de dominio usados en la auditoria (no son reglas del IQR)
LIMITES_DOMINIO = {
    "release_year": (1900, date.today().year),
    "duration_minutes": (1, 600),
}


# --------------------------------------------------
# 3. VARIABLES DE LOS MODELOS
# --------------------------------------------------

FEATURES_AGRUPAMIENTO = [
    "release_year",
    "duration_minutes",
    "num_genres",
]

# Predictores de contenido: no usan campos que revelen la etiqueta
# por su patron de datos faltantes.
FEATURES_CONTENIDO = [
    "release_year",
    "num_genres",
]

# Predictor de diagnostico: mide completitud del campo director.
FEATURE_DIRECTOR = "has_director"

ETIQUETA = "type"
CLASE_POSITIVA = "TV Show"


# --------------------------------------------------
# 4. PARAMETROS
# --------------------------------------------------

RANDOM_STATE = 42
N_INIT_KMEANS = 20
MAX_ITER_KMEANS = 300
TAMANO_MUESTRA_SILUETA = 2000

TEST_SIZE = 0.20
FOLDS_CV = 5

# Rango completo de busqueda de K (antes se cortaba en 7)
VALORES_K = list(range(2, 11))

# Se elige el K mas pequeno cuya silueta este a menos de un 1 %
# del maximo observado: prefiere modelos mas simples.
TOLERANCIA_SILUETA_K = 0.01

CONFIGURACIONES_DBSCAN = [
    {"eps": 0.3, "min_samples": 5},
    {"eps": 0.4, "min_samples": 10},
    {"eps": 0.5, "min_samples": 10},
]

# Tope de ruido aceptable para considerar valida una configuracion DBSCAN
MAXIMO_RUIDO_DBSCAN = 10.0


# --------------------------------------------------
# 5. FUNCIONES AUXILIARES
# --------------------------------------------------

def nombre_dbscan(eps, min_samples):
    """Devuelve el nombre usado en columnas y archivos de DBSCAN."""
    return f"eps_{eps}_min_{min_samples}"


def columnas_kmeans(k):
    return f"cluster_k_{k}"


def columnas_dbscan(eps, min_samples):
    nombre = nombre_dbscan(eps, min_samples)
    return nombre, f"tipo_{nombre}"


def cargar_configuracion_elegida(ruta):
    """Lee el CSV con la configuracion elegida por un metodo."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encontro {ruta}. Ejecuta primero el script del metodo."
        )
    return pd.read_csv(ruta).iloc[0]


def leer_csv(ruta, **kwargs):
    """Lee un CSV y entrega un error claro si no existe."""
    if not Path(ruta).exists():
        raise FileNotFoundError(f"No se encontro el archivo: {ruta}")
    return pd.read_csv(ruta, **kwargs)
