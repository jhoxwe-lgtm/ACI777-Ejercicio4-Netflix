"""Genera el dataset procesado a partir del archivo crudo.

El script valida la estructura del CSV, corrige las filas con campos
desplazados, normaliza las fechas y escribe el archivo procesado sin BOM.
Con esto el dataset de trabajo es reproducible desde el dato original.
"""

import csv
import re

import pandas as pd

from config import (
    ARCHIVO_CRUDO,
    ARCHIVO_PROCESADO,
    COLUMNAS_CRUDO,
    RESULTADOS_AUDITORIA,
    TIPOS_VALIDOS,
)


PATRON_DURACION = re.compile(r"^\d+\s+(min|Seasons?|Season)$")
PATRON_FECHA_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def contar_campos_crudos(ruta):
    """Devuelve las filas del CSV crudo con un numero de campos distinto."""
    with ruta.open(newline="", encoding="utf-8") as archivo:
        lector = csv.reader(archivo)
        cabecera = next(lector)
        esperados = len(cabecera)

        filas_malas = []

        for numero, fila in enumerate(lector, start=2):
            if len(fila) != esperados:
                filas_malas.append({
                    "linea": numero,
                    "campos": len(fila),
                    "esperados": esperados,
                    "contenido": " | ".join(fila[:4])
                })

    return esperados, filas_malas


def main():
    print("=" * 60)
    print("PREPARACION DEL DATASET DESDE EL ARCHIVO CRUDO")
    print("=" * 60)

    RESULTADOS_AUDITORIA.mkdir(parents=True, exist_ok=True)

    if not ARCHIVO_CRUDO.exists():
        raise FileNotFoundError(
            f"No se encontro el archivo crudo: {ARCHIVO_CRUDO}"
        )

    # 1. Validacion estructural del texto crudo
    esperados, filas_malas = contar_campos_crudos(ARCHIVO_CRUDO)

    print(f"\nColumnas esperadas por fila: {esperados}")
    print(f"Filas con numero de campos distinto: {len(filas_malas)}")

    for fila in filas_malas:
        print(f"  linea {fila['linea']}: {fila['campos']} campos -> {fila['contenido']}")

    pd.DataFrame(filas_malas).to_csv(
        RESULTADOS_AUDITORIA / "filas_campos_incorrectos.csv",
        index=False
    )

    # 2. Carga del archivo crudo
    df = pd.read_csv(ARCHIVO_CRUDO)

    columnas_faltantes = [c for c in COLUMNAS_CRUDO if c not in df.columns]

    if columnas_faltantes:
        raise ValueError(
            f"Faltan columnas en el archivo crudo: {columnas_faltantes}"
        )

    df = df[COLUMNAS_CRUDO].copy()

    print(f"\nRegistros cargados: {len(df):,} | Columnas: {len(df.columns)}")

    # 3. Limpieza de espacios invisibles al inicio y al final del texto
    columnas_texto = df.select_dtypes(include=["object", "string"]).columns
    espacios_limpiados = 0

    for columna in columnas_texto:
        original = df[columna]
        limpio = original.str.strip()
        espacios_limpiados += int(
            ((original != limpio) & original.notna()).sum()
        )
        df[columna] = limpio

    print(f"\nCeldas con espacios externos limpiados: {espacios_limpiados}")

    # 4. Correccion de filas con la duracion en la columna rating
    duracion_en_rating = (
        df["duration"].isna()
        & df["rating"].astype("string").str.match(PATRON_DURACION, na=False)
    )

    correcciones = df.loc[duracion_en_rating, ["show_id", "title", "rating"]].copy()
    correcciones = correcciones.rename(columns={"rating": "valor_movido"})
    correcciones["columna_destino"] = "duration"

    df.loc[duracion_en_rating, "duration"] = df.loc[
        duracion_en_rating, "rating"
    ]
    df.loc[duracion_en_rating, "rating"] = pd.NA

    print(f"\nFilas corregidas (duracion estaba en rating): {len(correcciones)}")

    for _, fila in correcciones.iterrows():
        print(f"  {fila['show_id']} | {fila['title']} | {fila['valor_movido']}")

    correcciones.to_csv(
        RESULTADOS_AUDITORIA / "correcciones_aplicadas.csv",
        index=False
    )

    # 5. Normalizacion de la fecha de incorporacion
    fechas_texto = df["date_added"].astype("string").str.strip()

    fechas = pd.to_datetime(
        fechas_texto,
        format="%B %d, %Y",
        errors="coerce"
    )

    fechas_iso = fechas.dt.strftime("%Y-%m-%d")
    fechas_iso = fechas_iso.where(fechas.notna(), fechas_texto)

    convertidas = int(fechas.notna().sum())
    sin_convertir = int((fechas.isna() & fechas_texto.notna()).sum())

    df["date_added"] = fechas_iso

    print(f"\nFechas convertidas a formato ISO: {convertidas:,}")
    print(f"Fechas no interpretables: {sin_convertir}")

    # 6. Validaciones de dominio
    tipos_invalidos = int((~df["type"].isin(TIPOS_VALIDOS)).sum())

    anio_numerico = pd.to_numeric(df["release_year"], errors="coerce")
    anios_invalidos = int(anio_numerico.isna().sum())

    duracion_texto = df["duration"].astype("string").str.strip()
    duraciones_invalidas = int(
        (~duracion_texto.str.match(PATRON_DURACION, na=False)).sum()
    )

    ids_duplicados = int(df["show_id"].duplicated().sum())

    print("\nVALIDACIONES DE DOMINIO")
    print(f"  Tipos fuera de {TIPOS_VALIDOS}: {tipos_invalidos}")
    print(f"  Anios no numericos: {anios_invalidos}")
    print(f"  Duraciones con formato inesperado: {duraciones_invalidas}")
    print(f"  show_id duplicados: {ids_duplicados}")

    resumen = pd.DataFrame([
        {"control": "columnas_por_fila", "resultado": len(filas_malas),
         "detalle": "Filas con campos desplazados en el CSV crudo"},
        {"control": "duracion_en_rating", "resultado": len(correcciones),
         "detalle": "Duracion movida a la columna duration"},
        {"control": "espacios_limpiados", "resultado": espacios_limpiados,
         "detalle": "Celdas de texto con espacios externos"},
        {"control": "fechas_convertidas", "resultado": convertidas,
         "detalle": "date_added en formato ISO"},
        {"control": "fechas_no_interpretables", "resultado": sin_convertir,
         "detalle": "Se conserva el texto original"},
        {"control": "tipos_invalidos", "resultado": tipos_invalidos,
         "detalle": f"Valores fuera de {TIPOS_VALIDOS}"},
        {"control": "anios_invalidos", "resultado": anios_invalidos,
         "detalle": "release_year no numerico"},
        {"control": "duraciones_invalidas", "resultado": duraciones_invalidas,
         "detalle": "duration sin el patron esperado"},
        {"control": "show_id_duplicados", "resultado": ids_duplicados,
         "detalle": "Identificadores repetidos"}
    ])

    resumen.to_csv(
        RESULTADOS_AUDITORIA / "validacion_datos.csv",
        index=False
    )

    # 7. Escritura del dataset procesado (UTF-8 sin BOM)
    ARCHIVO_PROCESADO.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        ARCHIVO_PROCESADO,
        index=False,
        encoding="utf-8"
    )

    print("\nDataset procesado guardado en:")
    print(ARCHIVO_PROCESADO)
    print("Codificacion: UTF-8 sin BOM")

    print("\n" + "=" * 60)
    print("PREPARACION DE DATOS FINALIZADA CORRECTAMENTE")
    print("=" * 60)


if __name__ == "__main__":
    main()
