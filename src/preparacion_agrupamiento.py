"""Prepara las peliculas para agrupamiento: variables y escalamiento.

Selecciona solo peliculas, crea las variables numericas, valida nulos e
infinitos, guarda los datos originales y la version escalada.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler

from config import (
    ARCHIVO_PELICULAS,
    ARCHIVO_PELICULAS_ESCALADAS,
    ARCHIVO_PROCESADO,
    FEATURES_AGRUPAMIENTO,
    RESULTADOS_AGRUPAMIENTO,
    leer_csv,
)


COLUMNAS_IDENTIFICACION = ["show_id", "title"]


def main():
    print("=" * 60)
    print("PREPARACION DE DATOS PARA AGRUPAMIENTO")
    print("=" * 60)

    RESULTADOS_AGRUPAMIENTO.mkdir(parents=True, exist_ok=True)

    df = leer_csv(ARCHIVO_PROCESADO)

    print("\nDataset cargado:", df.shape)

    # 1. Peliculas
    peliculas = df[df["type"] == "Movie"].copy()
    print("Peliculas seleccionadas:", len(peliculas))

    # 2. Variables numericas
    peliculas["duration_minutes"] = pd.to_numeric(
        peliculas["duration"].astype("string").str.extract(r"(\d+)")[0],
        errors="coerce"
    )

    peliculas["num_genres"] = (
        peliculas["listed_in"].astype("string").str.count(",") + 1
    )

    datos = peliculas[
        COLUMNAS_IDENTIFICACION + FEATURES_AGRUPAMIENTO
    ].copy()

    # 3. Validaciones
    print("\nValores ausentes en variables seleccionadas:")
    print(datos[FEATURES_AGRUPAMIENTO].isna().sum())

    if datos[FEATURES_AGRUPAMIENTO].isna().any().any():
        raise ValueError(
            "Existen valores ausentes. Revisar los datos antes de continuar."
        )

    if not np.isfinite(
        datos[FEATURES_AGRUPAMIENTO].to_numpy(dtype=float)
    ).all():
        raise ValueError("Se encontraron valores no numericos o infinitos.")

    # 4. Guardar variables originales
    ARCHIVO_PELICULAS.parent.mkdir(parents=True, exist_ok=True)
    datos.to_csv(ARCHIVO_PELICULAS, index=False)

    print("\nVariables originales guardadas:")
    print(ARCHIVO_PELICULAS)

    # 5. Escalar
    scaler = StandardScaler()
    matriz = scaler.fit_transform(datos[FEATURES_AGRUPAMIENTO])

    datos_escalados = pd.DataFrame(matriz, columns=FEATURES_AGRUPAMIENTO)
    datos_escalados.insert(0, "title", datos["title"].values)
    datos_escalados.insert(0, "show_id", datos["show_id"].values)

    datos_escalados.to_csv(ARCHIVO_PELICULAS_ESCALADAS, index=False)

    print("\nVariables escaladas guardadas:")
    print(ARCHIVO_PELICULAS_ESCALADAS)

    # 6. Resumen del escalamiento
    resumen = pd.DataFrame({
        "variable": FEATURES_AGRUPAMIENTO,
        "media_original": scaler.mean_,
        "desviacion_original": scaler.scale_,
        "media_escalada": datos_escalados[FEATURES_AGRUPAMIENTO].mean().values,
        "desviacion_escalada": (
            datos_escalados[FEATURES_AGRUPAMIENTO].std(ddof=0).values
        )
    }).round(4)

    print("\nRESUMEN DEL ESCALAMIENTO")
    print(resumen.to_string(index=False))

    resumen.to_csv(
        RESULTADOS_AGRUPAMIENTO / "resumen_escalamiento.csv", index=False
    )

    # 7. Graficos de distribucion
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, variable in zip(axes, FEATURES_AGRUPAMIENTO):
        ax.hist(datos[variable], bins=20, edgecolor="black")
        ax.set_title(variable)
        ax.set_xlabel("Valor")
        ax.set_ylabel("Cantidad")

    fig.suptitle("Distribución de variables originales")
    plt.tight_layout()
    fig.savefig(
        RESULTADOS_AGRUPAMIENTO / "distribucion_variables.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, variable in zip(axes, FEATURES_AGRUPAMIENTO):
        ax.hist(
            datos_escalados[variable], bins=20, edgecolor="black"
        )
        ax.set_title(variable)
        ax.set_xlabel("Valor escalado")
        ax.set_ylabel("Cantidad")

    fig.suptitle("Distribución de variables escaladas")
    plt.tight_layout()
    fig.savefig(
        RESULTADOS_AGRUPAMIENTO / "distribucion_escalada.png",
        dpi=150,
        bbox_inches="tight"
    )
    plt.close(fig)

    print("\n" + "=" * 60)
    print("PREPARACION FINALIZADA CORRECTAMENTE")
    print("=" * 60)
    print("Peliculas utilizadas:", len(datos))
    print("Variables utilizadas:", FEATURES_AGRUPAMIENTO)
    print("Resultados y graficos:", RESULTADOS_AGRUPAMIENTO)
    print("\nNo se eliminaron peliculas ni valores atipicos.")


if __name__ == "__main__":
    main()
