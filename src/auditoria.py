"""Auditoria del dataset procesado.

Revisa dimensiones, tipos, ausencias, duplicados, categorias,
estadisticas y valores fuera de rango. No modifica los datos.
"""

import pandas as pd

from config import (
    ARCHIVO_PROCESADO,
    LIMITES_DOMINIO,
    RESULTADOS_AUDITORIA,
    leer_csv,
)


RESULTADOS_AUDITORIA.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("AUDITORIA DEL DATASET NETFLIX")
    print("=" * 60)

    df = leer_csv(ARCHIVO_PROCESADO)

    # 1. Dimensiones
    print("\n1. DIMENSIONES")
    print("Registros:", df.shape[0])
    print("Columnas:", df.shape[1])

    # 2. Tipos de datos
    print("\n2. TIPOS DE DATOS")
    tipos = pd.DataFrame({
        "columna": df.columns,
        "tipo": df.dtypes.astype(str).values
    })
    print(tipos.to_string(index=False))
    tipos.to_csv(RESULTADOS_AUDITORIA / "tipos_datos.csv", index=False)

    # 3. Valores ausentes
    print("\n3. VALORES AUSENTES")
    ausentes = pd.DataFrame({
        "columna": df.columns,
        "cantidad": df.isna().sum().values,
        "porcentaje": (df.isna().mean().values * 100).round(2)
    })
    ausentes = ausentes[ausentes["cantidad"] > 0]
    print(ausentes.to_string(index=False))
    ausentes.to_csv(
        RESULTADOS_AUDITORIA / "valores_ausentes.csv", index=False
    )

    # 4. Duplicados
    print("\n4. DUPLICADOS")
    duplicados = df[df.duplicated(keep=False)]
    duplicados_show_id = int(df["show_id"].duplicated().sum())

    print("Filas completamente duplicadas:", len(duplicados))
    print("Identificadores show_id duplicados:", duplicados_show_id)

    duplicados.to_csv(
        RESULTADOS_AUDITORIA / "duplicados.csv", index=False
    )

    # 5. Distribucion de la variable type
    print("\n5. DISTRIBUCION DE CATEGORIAS")
    distribucion = df["type"].value_counts().to_frame("cantidad")
    distribucion["porcentaje"] = (
        df["type"].value_counts(normalize=True) * 100
    ).round(2)

    print(distribucion)
    distribucion.to_csv(
        RESULTADOS_AUDITORIA / "distribucion_categorias.csv"
    )

    # 6. Completitud del campo director
    print("\n6. COMPLETITUD DEL CAMPO DIRECTOR")
    df["has_director"] = df["director"].notna().astype(int)

    tabla_director = pd.crosstab(
        df["has_director"], df["type"], margins=True
    )
    print(tabla_director)
    tabla_director.to_csv(
        RESULTADOS_AUDITORIA / "director_por_tipo.csv"
    )

    sin_director = int((df["has_director"] == 0).sum())
    tv_sin_director = int(
        ((df["has_director"] == 0) & (df["type"] == "TV Show")).sum()
    )

    print(
        f"Titulos sin director: {sin_director:,} "
        f"({sin_director / len(df) * 100:.2f} %). "
        f"De ellos, {tv_sin_director / sin_director * 100:.2f} % son series."
    )

    # 7. Variables derivadas
    df["num_genres"] = df["listed_in"].str.count(",") + 1

    peliculas = df[df["type"] == "Movie"].copy()
    peliculas["duration_minutes"] = pd.to_numeric(
        peliculas["duration"].str.extract(r"(\d+)")[0],
        errors="coerce"
    )

    print("\n7. VARIABLES PARA AGRUPAMIENTO")
    print("Peliculas:", len(peliculas))
    print("Duraciones no convertidas:", peliculas["duration_minutes"].isna().sum())
    print("Valores ausentes en num_genres:", df["num_genres"].isna().sum())

    # 8. Estadisticas descriptivas
    print("\n8. ESTADISTICAS DESCRIPTIVAS")

    variables = {
        "release_year": df["release_year"],
        "num_genres": df["num_genres"],
        "duration_minutes": peliculas["duration_minutes"]
    }

    resumen = []

    for nombre, serie in variables.items():
        serie = serie.dropna()

        resumen.append({
            "variable": nombre,
            "cantidad": len(serie),
            "media": round(serie.mean(), 2),
            "mediana": round(serie.median(), 2),
            "minimo": serie.min(),
            "maximo": serie.max(),
            "Q1": serie.quantile(0.25),
            "Q3": serie.quantile(0.75)
        })

    resumen = pd.DataFrame(resumen)
    print(resumen.to_string(index=False))
    resumen.to_csv(
        RESULTADOS_AUDITORIA / "estadisticas_descriptivas.csv", index=False
    )

    # 9. Valores fuera de los limites de dominio
    print("\n9. VALORES FUERA DE LOS LIMITES DE DOMINIO")

    referencias = {
        "release_year": df,
        "duration_minutes": peliculas
    }

    resultados_dominio = []
    fuera_dominio = []

    for variable, (minimo, maximo) in LIMITES_DOMINIO.items():
        datos = referencias[variable]
        serie = datos[variable]

        mascara = (serie < minimo) | (serie > maximo)
        cantidad = int(mascara.sum())

        resultados_dominio.append({
            "variable": variable,
            "limite_inferior": minimo,
            "limite_superior": maximo,
            "fuera_de_rango": cantidad
        })

        print(
            f"{variable}: {cantidad} valores fuera de "
            f"[{minimo}, {maximo}]"
        )

        if cantidad:
            identificadores = datos.loc[
                mascara, ["show_id", "title"]
            ].copy()
            identificadores["variable"] = variable
            identificadores["valor"] = serie[mascara].values
            fuera_dominio.append(identificadores)

    pd.DataFrame(resultados_dominio).to_csv(
        RESULTADOS_AUDITORIA / "valores_fuera_dominio.csv", index=False
    )

    if fuera_dominio:
        pd.concat(fuera_dominio, ignore_index=True).to_csv(
            RESULTADOS_AUDITORIA / "posibles_atipicos.csv", index=False
        )
    else:
        pd.DataFrame(
            columns=["show_id", "title", "variable", "valor"]
        ).to_csv(
            RESULTADOS_AUDITORIA / "posibles_atipicos.csv", index=False
        )

    # 10. Referencia IQR solo para la variable continua
    print("\n10. REFERENCIA IQR (SOLO DURACION)")
    print(
        "El IQR se informa unicamente para la duracion. "
        "No se aplica a release_year ni a num_genres: "
        "sus valores validos no son errores."
    )

    duracion = peliculas["duration_minutes"].dropna()
    q1 = duracion.quantile(0.25)
    q3 = duracion.quantile(0.75)
    iqr = q3 - q1
    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    cantidad_iqr = int(
        ((duracion < limite_inferior) | (duracion > limite_superior)).sum()
    )

    print(
        f"Duracion: {cantidad_iqr} valores fuera del rango IQR "
        f"({limite_inferior:.2f} a {limite_superior:.2f} minutos)"
    )

    pd.DataFrame([{
        "variable": "duration_minutes",
        "limite_inferior": round(limite_inferior, 2),
        "limite_superior": round(limite_superior, 2),
        "posibles_atipicos": cantidad_iqr
    }]).to_csv(
        RESULTADOS_AUDITORIA / "analisis_iqr.csv", index=False
    )

    print("\nNo se eliminaron registros del dataset.")
    print("\nArchivos de auditoria guardados en:")
    print(RESULTADOS_AUDITORIA)

    print("\nAUDITORIA FINALIZADA CORRECTAMENTE")


if __name__ == "__main__":
    main()
